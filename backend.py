from __future__ import annotations

import os
import hashlib
import tempfile
from typing import TypedDict, List, Optional, Literal
from pathlib import Path
import subprocess

from pydantic import BaseModel, Field
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, START, END

from langchain_ollama import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_core.documents import Document


# -----------------------------
# 1) Pydantic Schemas
# (borrowed from blog writer — cleaner than raw dicts)
# -----------------------------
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
    answer: str  # full raw markdown answer from LLM


class QueryClassification(BaseModel):
    mode: Literal["flow", "location", "general"]
    reason: str


# -----------------------------
# 2) State
# -----------------------------
class State(TypedDict):
    repo_path: str
    query: str

    files: List[str]
    retrieved_chunks: List[Document]

    mode: str
    answer: str

    ready: bool

# -----------------------------
# 3) Models (LOCAL)
# -----------------------------
llm = ChatOllama(
    model="qwen2.5-coder:7b",
    temperature=0,
    num_gpu=999,      # forces all layers to GPU
    num_ctx=8192,     # keep this reasonable for 6GB VRAM
    num_thread=4,     # limit CPU threads so GPU does the work
)

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en",
    model_kwargs={"device": "cpu"},  # ← add this
    encode_kwargs={"normalize_embeddings": True}
)


_vectorstore = None

# Per-repo FAISS cache directory
def get_cache_dir(repo_path: str) -> str:
    repo_hash = hashlib.md5(repo_path.encode()).hexdigest()[:8]
    return os.path.join(os.path.expanduser("~"), ".cache", "faiss_db", repo_hash)


# -----------------------------
# 4) Clone Repo
# -----------------------------
def clone_repo(repo_url: str) -> str:
    temp_dir = tempfile.mkdtemp()
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, temp_dir],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Git clone failed:\n{e.stderr.decode()}")
    return temp_dir


# -----------------------------
# 5) Ingest Repo
# -----------------------------

def ingest_repo(state: State):
    repo_path = state["repo_path"]

    if repo_path.startswith("http") or repo_path.startswith("git@"):
        repo_path = clone_repo(repo_path)

    files = []
    for root, _, filenames in os.walk(repo_path):
        if any(x in root for x in [
            "node_modules", ".git", "dist", "build", "__pycache__",
            "tests", "test", "examples", "docs", "partners",
            "cookbook", "templates", "scripts", "migrations",
            "langchain_classic", "libs/langchain",
            "libs/community", "libs/partners",
        ]):
            continue

        for f in filenames:
            file_path = os.path.join(root, f)
            if any(x in file_path for x in ["package-lock.json", ".min.js"]):
                continue
            if f.endswith((".py", ".js", ".ts", ".tsx")):
                files.append(file_path)

    print(f"Found {len(files)} files")
    return {
        "files": files,
        "repo_path": repo_path
    }


# -----------------------------
# 6) Query Classifier
# (upgraded: uses structured output like blog writer's RouterDecision)
# -----------------------------
# CLASSIFIER_SYSTEM = """You are a code query classifier.
# Classify the user's question into exactly one of these modes:
# - flow: asking HOW something works, execution order, step-by-step process
# - location: asking WHERE something is defined, what file/class/function
# - general: asking for an overview, summary, or explanation of a concept

# Reply with JSON matching: {"mode": "flow"|"location"|"general", "reason": "<one sentence>"}
# """

# def classify_query(state: State):
#     # Use structured output like blog writer's router node
#     try:
#         classifier = llm.with_structured_output(QueryClassification)
#         result = classifier.invoke([
#             SystemMessage(content=CLASSIFIER_SYSTEM),
#             HumanMessage(content=state["query"])
#         ])
#         mode = result.mode
#     except Exception:
#         # Fallback to simple text parsing if structured output fails
#         response = llm.invoke([
#             SystemMessage(content="Classify this code question into one of: flow, location, general. Reply with ONE word only."),
#             HumanMessage(content=state["query"])
#         ])
#         mode = response.content.strip().lower()
#         if mode not in ("flow", "location", "general"):
#             mode = "general"

#     print(f"Query mode: {mode}")
#     return {"mode": mode}

CLASSIFIER_SYSTEM = """You are a code query classifier.
Read the user's question and reply with EXACTLY one word — nothing else.

Rules:
- Reply "flow" if asking HOW something works or execution order
- Reply "location" if asking WHERE something is defined or what file/class
- Reply "general" if asking for overview, summary or explanation

Reply with ONE word only: Flow, Location, or General"""

def classify_query(state: State):
    response = llm.invoke([
        SystemMessage(content=CLASSIFIER_SYSTEM),
        HumanMessage(content=state["query"])
    ])

    raw = response.content.strip().lower()
    print(f"CLASSIFIER RAW: '{raw}'")

    # extract first word in case model adds extra text
    first_word = raw.split()[0] if raw else "general"

    if first_word in ("Flow", "Location", "General"):
        mode = first_word
    elif "Flow" in raw:
        mode = "Flow"
    elif "Location" in raw or "Where" in raw or "Find" in raw:
        mode = "Location"
    else:
        mode = "General"

    print(f"Query mode: {mode}")
    return {"mode": mode}


# -----------------------------
# 7) Index Code with FAISS Cache
# (per-repo caching — reuses index across runs)
# -----------------------------
def get_splitter(file_path: str):
    if file_path.endswith(".py"):
        return RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=800,
            chunk_overlap=150
        )
    elif file_path.endswith((".js", ".ts", ".tsx")):
        return RecursiveCharacterTextSplitter.from_language(
            language=Language.JS,
            chunk_size=700,
            chunk_overlap=120
        )
    else:
        return RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100
        )


def index_code(state: State):
    global _vectorstore

    FAISS_DIR = get_cache_dir(state["repo_path"])
    MANIFEST = os.path.join(FAISS_DIR, "repo_path.txt")

    # Load from cache only if it belongs to THIS repo
    if os.path.exists(FAISS_DIR) and os.path.exists(MANIFEST):
        cached_path = open(MANIFEST).read().strip()
        if cached_path == state["repo_path"]:
            print("Loading vectorstore from cache...")
            _vectorstore = FAISS.load_local(
                FAISS_DIR,
                embeddings,
                allow_dangerous_deserialization=True
            )
            print("Vectorstore loaded from cache!")
            return {}
        else:
            print("Stale cache detected, rebuilding...")
            import shutil
            shutil.rmtree(FAISS_DIR)  # delete stale cache

    # Build from scratch
    documents = []
    for file in state["files"]:
        try:
            content = Path(file).read_text(errors="ignore")
            splitter = get_splitter(file)
            docs = splitter.create_documents([content])
            for d in docs:
                documents.append(
                    Document(
                        page_content=d.page_content,
                        metadata={"file": file}
                    )
                )
        except Exception as e:
            print(f"Error reading {file}: {e}")

    print(f"Total documents: {len(documents)}")

    if not documents:
        raise ValueError("No documents found.")

    _vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    # Save cache + manifest
    os.makedirs(FAISS_DIR, exist_ok=True)
    _vectorstore.save_local(FAISS_DIR)

    # ← write manifest so we know which repo this cache belongs to
    with open(MANIFEST, "w") as f:
        f.write(state["repo_path"])

    print(f"Vectorstore saved to cache: {FAISS_DIR}")
    return {}


# -----------------------------
# 8) Retrieve Chunks
# -----------------------------
def retrieve_chunks(state: State):
    global _vectorstore

    if _vectorstore is None:
        FAISS_DIR = get_cache_dir(state["repo_path"])
        MANIFEST = os.path.join(FAISS_DIR, "repo_path.txt")

        if os.path.exists(FAISS_DIR) and os.path.exists(MANIFEST):
            cached_path = open(MANIFEST).read().strip()
            if cached_path == state["repo_path"]:  # ← only load if same repo
                print("Reloading FAISS from disk...")
                _vectorstore = FAISS.load_local(
                    FAISS_DIR,
                    embeddings,
                    allow_dangerous_deserialization=True
                )
            else:
                raise ValueError("Stale cache. Please reload the repo.")
        else:
            raise ValueError("No index found. Please load repo first.")

    retriever = _vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 12, "fetch_k": 40}
    )

    docs = retriever.invoke(state["query"])

    print("FILES COUNT:", len(state.get("files", [])))
    return {"retrieved_chunks": docs}


# -----------------------------
# 9) Explain Code
# -----------------------------
BASE_PROMPT = """You are a senior software engineer analyzing a real codebase.

STRICT RULES:
- ONLY use the provided code snippets
- If the answer is not explicitly present, say: "NOT FOUND IN CONTEXT"
- DO NOT use prior knowledge of the codebase
- DO NOT hallucinate classes/functions
- Every claim must reference a file path
- DO NOT infer relationships not explicitly shown
- If flow is unclear, say: NOT FOUND IN CONTEXT
- DO NOT use test files unless explicitly asked
"""

def filter_chunks(chunks, query):
    STOPWORDS = {"how", "does", "what", "is", "the", "a", "an", "where"}
    keywords = [
        k for k in query.lower().split()
        if k not in STOPWORDS and len(k) > 3
    ]

    priority = []
    filtered = []

    for doc in chunks:
        file_path = doc.metadata.get("file", "").lower()
        text = doc.page_content.lower()

        if any(x in file_path for x in ["tests", "test", "example", "docs", "fake"]):
            continue

        if any(hint in file_path for hint in keywords):
            priority.append(doc)
            continue

        if any(k in text for k in keywords):
            filtered.append(doc)

    final_docs = priority + filtered
    if not final_docs:
        final_docs = chunks[:15]

    return final_docs[:15]


def explain_code(state: State):
    docs = filter_chunks(state["retrieved_chunks"], state["query"])
    mode = state.get("mode", "general")

    print(f"DEBUG: docs count = {len(docs)}")  # ← add
    print(f"DEBUG: mode = {mode}") 

    context = "\n\n".join(
        f"FILE: {d.metadata['file']}\nCODE:\n{d.page_content[:4000]}"
        for d in docs
    )

    print(f"DEBUG: context length = {len(context)}")

    if mode == "flow":
        instruction = """
Explain step-by-step execution flow in Markdown.

FORMAT:
## Flow: <title>

### Step 1 — <what happens>
**File:** `<path>`
```python
<exact snippet>
```
**Explanation:** <what this step does>

### Step 2 — ...
(repeat for each step)

> If a step is not found in the code: write **NOT FOUND IN CONTEXT**
"""

    elif mode == "location":
        instruction = """
Locate where things are defined. Output in Markdown.

FORMAT:
## Locations

### `<ClassName or function_name>`
**File:** `<exact file path>`
**Type:** `class` | `function` | `module`
```python
<exact snippet>
```
**Role:** <what it is and does>

(repeat for each item)

> If not found: write **NOT FOUND IN CONTEXT**
"""

    else:
        instruction = """
Provide a structured overview in Markdown.

FORMAT:
## Overview
<1-2 sentence summary>

## Component 1: `<name>`
**File:** `<path>`
```python
<snippet>
```
**Role:** <what this part does>

## Component 2: ...
(repeat)

## Interaction
<how components connect — ONLY if visible in code>
If unclear: **NOT FOUND IN CONTEXT**
"""

    print("DEBUG: sending to LLM...")

    response = llm.invoke([
        SystemMessage(content=BASE_PROMPT + instruction),
        HumanMessage(content=f"""
IMPORTANT: Only use the code snippets below.
If not 100% certain, write NOT FOUND IN CONTEXT. Do NOT guess.

===== CODE SNIPPETS =====
{context}
===== END =====

Question: {state['query']}
        """)
    ])

    print(f"DEBUG: response = {response.content[:200]}") 

    # except Exception as e:
    #     print(f"ERROR in explain_code: {e}")          # ← add
    #     return {"answer": f"Error: {str(e)}"}

    return {"answer": response.content}
# def explain_code(state: State):
#     return {"answer": "TEST SUCCESS"}

# -----------------------------
# 10) Save Output to Markdown
# (borrowed from blog writer's generate_and_place_images save logic)
# -----------------------------

def route(state: State):
    if state.get("ready"):
        return "classify_query"   # ← skip ingest, go straight to query
    return "ingest_repo"

def load_repo_only(repo_path: str):
    """Only ingest and index, no LLM calls"""
    state = ingest_repo({"repo_path": repo_path})
    index_code({**state, "repo_path": state.get("repo_path", repo_path)})
    return True

# -----------------------------
# 11) Build Graph
# -----------------------------
g = StateGraph(State)

# -----------------------------
# Nodes
# -----------------------------
g.add_node("ingest_repo", ingest_repo)
g.add_node("index_code", index_code)
g.add_node("mark_ready", lambda state: {"ready": True})
g.add_node("classify_query", classify_query)
g.add_node("retrieve_chunks", retrieve_chunks)
g.add_node("explain_code", explain_code)

# -----------------------------
# Conditional START
# -----------------------------
g.add_conditional_edges(
    START,
    route,
    {
        "ingest_repo": "ingest_repo",
        "classify_query": "classify_query"
    }
)

# -----------------------------
# Flow
# -----------------------------
g.add_edge("ingest_repo", "index_code")
g.add_edge("index_code", "mark_ready")
g.add_edge("mark_ready", "classify_query")

g.add_edge("classify_query", "retrieve_chunks")
g.add_edge("retrieve_chunks", "explain_code")
g.add_edge("explain_code", END)

app = g.compile()



