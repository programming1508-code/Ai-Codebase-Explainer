"""
codebase_chat.py
────────────────
RAG pipeline over a local / remote code repository.

Changes vs previous version
────────────────────────────
• ChromaDB replaces FAISS (persistent embeddings, no re-compute on reload)
• Chat history is now threaded through the pipeline:
  - conversation_id is stored in State
  - explain_code prepends prior turns so the model is context-aware
  - run_query saves user + assistant turns via chat_store
"""

from __future__ import annotations

import os
import hashlib
import tempfile
import subprocess

from pathlib import Path
from typing import TypedDict, List, Optional, Literal

from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel, Field

from langsmith import traceable, get_current_run_tree, Client
from langsmith.run_helpers import tracing_context

import chromadb
from chromadb.config import Settings

from langgraph.graph import StateGraph, START, END

from langchain_ollama import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_core.documents import Document
import ollama

from chat_store import (
    init_db,
    create_conversation,
    list_conversations,
    get_conversation,
    rename_conversation,
    delete_conversation,
    add_message,
    get_messages,
    get_history_for_llm,
)

init_db()

FORMAT_INSTRUCTIONS = """
You MUST format ALL responses using VALID markdown.

MANDATORY RULES:
- Every major section MUST use markdown headings (`#`, `##`, `###`)
- Lists MUST use markdown bullet points (`-`)
- File names MUST use inline code formatting
- Function names MUST use inline code formatting
- Class names MUST use inline code formatting
- Variables MUST use inline code formatting
- Important snippets MUST use fenced code blocks

DO NOT write plain text documents.

GOOD EXAMPLE:

# Overview

Short summary.

## Key Components

- `Database`
- `SessionLocal`
- `get_session()`

## Important Files

- `app/database/connection.py`
- `app/database/models.py`

BAD EXAMPLE:
Overview:
Some paragraph...

Key Components:
Another paragraph...

Additional rules:
- Keep explanations concise
- Avoid long prose
- Prefer bullet points
- Keep paragraphs short
- Avoid tutorial-style explanations
- Avoid repeating code already visible
- Focus on architecture and purpose

Answer like a senior engineer reviewing a codebase.
"""

# ─── LangSmith ───────────────────────────────────────────────────────────────
ls_client = Client()

# ─── Pydantic schemas ────────────────────────────────────────────────────────
class CodeComponent(BaseModel):
    file: str
    code_snippet: str
    role: str

class CodeAnalysis(BaseModel):
    query: str
    mode: Literal["flow", "location", "general"]
    overview: str
    components: List[CodeComponent] = Field(default_factory=list)
    interaction: Optional[str] = None
    answer: str

class QueryClassification(BaseModel):
    mode: Literal["flow", "location", "general"]
    reason: str

# ─── State ───────────────────────────────────────────────────────────────────
class State(TypedDict):
    repo_path: str
    query: str
    conversation_id: Optional[str]
    chat_history: List[dict]        # [{"role": "user"|"assistant", "content": "..."}]
    files: List[str]
    retrieved_chunks: List[Document]
    mode: str
    answer: str
    ready: bool
    trace_url: Optional[str]

# ─── Models ──────────────────────────────────────────────────────────────────
llm = ChatOllama(
    model="qwen2.5-coder:7b",
    temperature=0,
    num_gpu=999,
    num_ctx=8192,
    num_thread=4,
)

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

_chroma_client: Optional[chromadb.PersistentClient] = None
_collection: Optional[chromadb.Collection] = None

# ─── ChromaDB helpers ────────────────────────────────────────────────────────
def get_cache_dir(repo_path: str) -> str:
    h = hashlib.md5(repo_path.encode()).hexdigest()[:8]
    return os.path.join(os.path.expanduser("~"), ".cache", "chroma_db", h)

def get_collection_name(repo_path: str) -> str:
    return f"repo-{hashlib.md5(repo_path.encode()).hexdigest()[:16]}"

def _get_or_open_collection(repo_path: str) -> chromadb.Collection:
    global _chroma_client, _collection
    persist_dir = get_cache_dir(repo_path)
    coll_name   = get_collection_name(repo_path)
    if _chroma_client is not None:
        try:
            if (
                os.path.abspath(_chroma_client._settings.persist_directory)
                == os.path.abspath(persist_dir)
                and _collection is not None
                and _collection.name == coll_name
            ):
                return _collection
        except AttributeError:
            pass
    os.makedirs(persist_dir, exist_ok=True)
    _chroma_client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    _collection = _chroma_client.get_or_create_collection(
        name=coll_name,
        metadata={"hnsw:space": "cosine"},
    )
    return _collection

# ─── Clone repo ──────────────────────────────────────────────────────────────
@traceable(run_type="tool", name="clone_repo")
def clone_repo(repo_url: str) -> str:
    temp_dir = tempfile.mkdtemp()
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, temp_dir],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Git clone failed:\n{e.stderr.decode()}")
    return temp_dir

# ─── Ingest repo ─────────────────────────────────────────────────────────────
IGNORED_DIRS  = {
    "node_modules", ".git", "dist", "build", "__pycache__",
    "tests", "test", "examples", "docs", "partners", "cookbook",
    "templates", "scripts", "migrations", "langchain_classic",
    "libs/langchain", "libs/community", "libs/partners",
}
IGNORED_FILES = {"package-lock.json", ".min.js"}
ALLOWED_EXTS  = (".py", ".js", ".ts", ".tsx")

@traceable(run_type="chain", name="ingest_repo")
def ingest_repo(state: State):
    repo_path = state["repo_path"]
    if repo_path.startswith("http") or repo_path.startswith("git@"):
        repo_path = clone_repo(repo_path)
    files = []
    for root, _, filenames in os.walk(repo_path):
        if any(x in root for x in IGNORED_DIRS):
            continue
        for f in filenames:
            fp = os.path.join(root, f)
            if any(x in fp for x in IGNORED_FILES):
                continue
            if f.endswith(ALLOWED_EXTS):
                files.append(fp)
    print(f"Found {len(files)} files")
    return {"files": files, "repo_path": repo_path}

# ─── Classifier ──────────────────────────────────────────────────────────────
CLASSIFIER_SYSTEM = """
You are a code query classifier.
Read the user's question and reply with EXACTLY one word — nothing else.
- Reply "flow"     if asking HOW something works or execution order
- Reply "location" if asking WHERE something is defined or what file/class
- Reply "general"  if asking for overview, summary or explanation
Reply with ONE word only: flow, location, or general
"""

@traceable(run_type="llm", name="classify_query")
def classify_query(state: State):
    response   = llm.invoke([
        SystemMessage(content=CLASSIFIER_SYSTEM),
        HumanMessage(content=state["query"]),
    ])
    raw        = response.content.strip().lower()
    first_word = raw.split()[0] if raw else "general"
    if first_word in ("flow", "location", "general"):
        mode = first_word
    elif "flow" in raw:
        mode = "flow"
    elif "location" in raw or "where" in raw or "find" in raw:
        mode = "location"
    else:
        mode = "general"
    print(f"Query mode: {mode}")
    return {"mode": mode}

# ─── Splitter ────────────────────────────────────────────────────────────────
def get_splitter(file_path: str):
    if file_path.endswith(".py"):
        return RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON, chunk_size=800, chunk_overlap=150)
    if file_path.endswith((".js", ".ts", ".tsx")):
        return RecursiveCharacterTextSplitter.from_language(
            language=Language.JS, chunk_size=700, chunk_overlap=120)
    return RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)

# ─── Index code ──────────────────────────────────────────────────────────────
@traceable(run_type="embedding", name="index_code")
def index_code(state: State):
    """
    Embed and store chunks in ChromaDB.
    Skips entirely when the collection is already populated (persistent cache).
    To force a full re-index, delete: ~/.cache/chroma_db/<hash>/
    """
    collection = _get_or_open_collection(state["repo_path"])
    if collection.count() > 0:
        print(f"Collection already has {collection.count()} chunks — skipping.")
        return {}
    print("Building ChromaDB index …")
    ids, texts, metadatas = [], [], []
    for file in state.get("files", []):
        try:
            content  = Path(file).read_text(errors="ignore")
            splitter = get_splitter(file)
            for i, chunk in enumerate(splitter.create_documents([content])):
                doc_id = hashlib.md5(
                    f"{file}::{i}::{chunk.page_content[:64]}".encode()
                ).hexdigest()
                ids.append(doc_id)
                texts.append(chunk.page_content)
                metadatas.append({"file": file})
        except Exception as e:
            print(f"Error reading {file}: {e}")
    if not ids:
        raise ValueError("No documents found.")
    BATCH = 256
    for start in range(0, len(ids), BATCH):
        end = start + BATCH
        collection.add(
            ids        = ids[start:end],
            embeddings = embeddings.embed_documents(texts[start:end]),
            documents  = texts[start:end],
            metadatas  = metadatas[start:end],
        )
        print(f"  Stored {min(end, len(ids))}/{len(ids)} chunks")
    print(f"Index saved → {get_cache_dir(state['repo_path'])}")
    return {}

# ─── Retrieve chunks ─────────────────────────────────────────────────────────
@traceable(run_type="retriever", name="retrieve_chunks")
def retrieve_chunks(state: State):
    collection = _get_or_open_collection(state["repo_path"])
    if collection.count() == 0:
        raise ValueError("No index found. Please load repo first.")
    results = collection.query(
        query_embeddings = [embeddings.embed_query(state["query"])],
        n_results        = 12,
        include          = ["documents", "metadatas", "distances"],
    )
    docs = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(results["documents"][0], results["metadatas"][0])
    ]
    return {"retrieved_chunks": docs}

# ─── Explain code (history-aware) ────────────────────────────────────────────
BASE_PROMPT = """
You are a senior software engineer analyzing a real codebase.

STRICT RULES:
- ONLY use the provided code snippets
- If the answer is not explicitly present, say "NOT FOUND IN CONTEXT"
- DO NOT hallucinate classes/functions
- Every claim must reference a file path
- You are part of an ongoing conversation; use prior turns for context
"""

STOPWORDS = {"how", "does", "what", "is", "the", "a", "an", "where"}

def filter_chunks(chunks: List[Document], query: str) -> List[Document]:
    keywords = [k for k in query.lower().split()
                if k not in STOPWORDS and len(k) > 3]
    priority, rest = [], []
    for doc in chunks:
        fp   = doc.metadata.get("file", "").lower()
        text = doc.page_content.lower()
        if any(x in fp for x in ["tests", "test", "example", "docs", "fake"]):
            continue
        if any(h in fp for h in keywords):
            priority.append(doc)
        elif any(k in text for k in keywords):
            rest.append(doc)
    final = priority + rest
    return (final if final else chunks[:15])[:15]

@traceable(run_type="llm", name="explain_code")
def explain_code(state: State):
    docs    = filter_chunks(state["retrieved_chunks"], state["query"])
    mode    = state.get("mode", "general")
    history = state.get("chat_history", [])

    context = "\n\n".join(
        f"FILE: {d.metadata['file']}\nCODE:\n{d.page_content[:2000]}"
        for d in docs
    )
    instruction = {
        "flow"    : "\nExplain execution flow step-by-step.\n",
        "location": "\nLocate definitions and file paths.\n",
    }.get(mode, "\nProvide structured overview.\n")

    # system → past turns → current question with retrieved code
    messages = [
        SystemMessage(
            content=
            BASE_PROMPT
            + "\n\n"
            + FORMAT_INSTRUCTIONS
            + "\n\n"
            + instruction
        )
    ]
    for turn in history:
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        messages.append(cls(content=turn["content"]))
    messages.append(HumanMessage(content=f"""
===== CODE =====
{context}
===== END =====

Only explain information relevant to the user's question.

Question:
{state['query']}
"""))

    response = llm.invoke(messages)
    sources = []

    for d in docs[:5]:

        sources.append({
            "file": d.metadata.get("file", "unknown"),
            "preview": d.page_content[:500],
        })

    return {
        "answer": response.content,
        "sources": sources,
    }


def explain_code_stream_tokens(state):

    docs = filter_chunks(
        state["retrieved_chunks"],
        state["query"],
    )

    mode = state.get("mode", "general")
    history = state.get("chat_history", [])

    context = "\n\n".join(
        f"FILE: {d.metadata['file']}\nCODE:\n{d.page_content[:1200]}"
        for d in docs
    )

    instruction = {
        "flow": "\nExplain execution flow step-by-step.\n",
        "location": "\nLocate definitions and file paths.\n",
    }.get(mode, "\nProvide structured overview.\n")

    system_prompt = (
        BASE_PROMPT
        + "\n\n"
        + FORMAT_INSTRUCTIONS
        + "\n\n"
        + instruction
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ]

    for turn in history:
        messages.append({
            "role": turn["role"],
            "content": turn["content"],
        })

    messages.append({
        "role": "user",
        "content": f"""
===== CODE =====
{context}
===== END =====

Question:
{state['query']}
"""
    })

    stream = ollama.chat(
        model="qwen2.5-coder:7b",
        messages=messages,
        stream=True,
    )

    full_answer = ""

    for chunk in stream:

        token = chunk["message"]["content"]

        full_answer += token

        yield {
            "token": token,
            "full_answer": full_answer,
        }

# ─── Routing ─────────────────────────────────────────────────────────────────
def route(state: State):
    return "classify_query" if state.get("ready") else "ingest_repo"

# ─── Load repo ───────────────────────────────────────────────────────────────
@traceable(name="load_repo", run_type="chain", tags=["repo"])
def load_repo_only(repo_path: str, parent_run_tree=None):
    """Index the repo (skips if cached) and create a new conversation."""
    with tracing_context(parent=parent_run_tree):
        state         = ingest_repo({"repo_path": repo_path})
        resolved_path = state.get("repo_path", repo_path)
        index_code({**state, "repo_path": resolved_path})
        conversation = create_conversation(
            repo_path = resolved_path,
            title     = os.path.basename(resolved_path.rstrip("/")) or "repo",
        )
        run_tree = get_current_run_tree()
        return {
            "success"     : True,
            "repo_path"   : resolved_path,
            "conversation": conversation,
            "trace_url"   : run_tree.get_url() if run_tree else None,
        }

# ─── Query pipeline ──────────────────────────────────────────────────────────
@traceable(name="query_codebase", run_type="chain", tags=["rag"])
def run_query(
    repo_path      : str,
    query          : str,
    conversation_id: str,
    parent_run_tree = None,
):
    """
    Run one RAG turn inside a specific conversation.
    Loads full message history, injects it into the LLM, then persists both turns.
    """
    with tracing_context(parent=parent_run_tree):
        history = get_history_for_llm(conversation_id)

        inputs = {
            "repo_path"      : repo_path,
            "query"          : query,
            "ready"          : True,
            "conversation_id": conversation_id,
            "chat_history"   : history,
        }

        answer      = ""
        final_state = {}

        for step in app.stream(inputs, stream_mode="updates"):
            if not step:
                continue
            node        = next(iter(step))
            node_output = step.get(node)
            if isinstance(node_output, dict):
                final_state.update(node_output)
                if "answer" in node_output:
                    answer = node_output["answer"]

        # Persist both turns to SQLite
        add_message(conversation_id, "user",      query,  mode=None)
        add_message(conversation_id, "assistant",  answer, mode=final_state.get("mode"))

        run_tree = get_current_run_tree()
        return {
            "answer"   : answer,
            "mode"     : final_state.get("mode", "general"),
            "trace_url": run_tree.get_url() if run_tree else None,
        }

# ─── Public convenience wrappers ─────────────────────────────────────────────
def new_conversation(repo_path: str, title: str = "New chat") -> dict:
    """Start a fresh chat for an already-indexed repo (no re-indexing)."""
    return create_conversation(repo_path=repo_path, title=title)

def get_all_conversations() -> list[dict]:
    return list_conversations()

def get_conversation_messages(conversation_id: str) -> list[dict]:
    return get_messages(conversation_id)

def rename_chat(conversation_id: str, title: str) -> None:
    rename_conversation(conversation_id, title)

def delete_chat(conversation_id: str) -> None:
    delete_conversation(conversation_id)


# ─── Stream wrappers for each node ──────────────────────────────────────────
def classify_query_stream(state):
    return {
        "__node__": "classify_query",
        **classify_query(state),
    }

def retrieve_chunks_stream(state):
    return {
        "__node__": "retrieve_chunks",
        **retrieve_chunks(state),
    }

def explain_code_stream(state):
    return {
        "__node__": "explain_code",
        **explain_code(state),
    }


# ─── Build graph ─────────────────────────────────────────────────────────────
g = StateGraph(State)

g.add_node("ingest_repo",     ingest_repo)
g.add_node("index_code",      index_code)
g.add_node("mark_ready",      lambda state: {"ready": True})
g.add_node("classify_query",  classify_query_stream)
g.add_node("retrieve_chunks", retrieve_chunks_stream)
g.add_node("explain_code",    explain_code_stream)

g.add_conditional_edges(START, route, {
    "ingest_repo"   : "ingest_repo",
    "classify_query": "classify_query",
})
g.add_edge("ingest_repo",     "index_code")
g.add_edge("index_code",      "mark_ready")
g.add_edge("mark_ready",      "classify_query")
g.add_edge("classify_query",  "retrieve_chunks")
g.add_edge("retrieve_chunks", "explain_code")
g.add_edge("explain_code",    END)

app = g.compile()