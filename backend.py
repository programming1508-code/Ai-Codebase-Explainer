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


# -----------------------------
# 3) Models (LOCAL)
# -----------------------------
llm = ChatOllama(
    model="deepseek-coder:6.7b",
    temperature=0
)

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en"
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
    return {"files": files}


# -----------------------------
# 6) Query Classifier
# (upgraded: uses structured output like blog writer's RouterDecision)
# -----------------------------
CLASSIFIER_SYSTEM = """You are a code query classifier.
Classify the user's question into exactly one of these modes:
- flow: asking HOW something works, execution order, step-by-step process
- location: asking WHERE something is defined, what file/class/function
- general: asking for an overview, summary, or explanation of a concept

Reply with JSON matching: {"mode": "flow"|"location"|"general", "reason": "<one sentence>"}
"""

def classify_query(state: State):
    # Use structured output like blog writer's router node
    try:
        classifier = llm.with_structured_output(QueryClassification)
        result = classifier.invoke([
            SystemMessage(content=CLASSIFIER_SYSTEM),
            HumanMessage(content=state["query"])
        ])
        mode = result.mode
    except Exception:
        # Fallback to simple text parsing if structured output fails
        response = llm.invoke([
            SystemMessage(content="Classify this code question into one of: flow, location, general. Reply with ONE word only."),
            HumanMessage(content=state["query"])
        ])
        mode = response.content.strip().lower()
        if mode not in ("flow", "location", "general"):
            mode = "general"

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

    # Load from cache if exists (saves 3-5 minutes on repeat runs)
    if os.path.exists(FAISS_DIR):
        print("Loading vectorstore from cache...")
        _vectorstore = FAISS.load_local(
            FAISS_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )
        print("Vectorstore loaded from cache!")
        return {}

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

    # Save to cache for future runs
    os.makedirs(FAISS_DIR, exist_ok=True)
    _vectorstore.save_local(FAISS_DIR)
    print(f"Vectorstore saved to cache: {FAISS_DIR}")
    print("Vectorstore ready")

    return {}


# -----------------------------
# 8) Retrieve Chunks
# -----------------------------
def retrieve_chunks(state: State):
    retriever = _vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 12, "fetch_k": 40}
    )
    docs = retriever.invoke(state["query"])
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

    context = "\n\n".join(
        f"FILE: {d.metadata['file']}\nCODE:\n{d.page_content[:2000]}"
        for d in docs
    )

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

    return {"answer": response.content}


# -----------------------------
# 10) Save Output to Markdown
# (borrowed from blog writer's generate_and_place_images save logic)
# -----------------------------
def save_output(state: State) -> dict:
    query = state["query"]
    answer = state["answer"]
    mode = state.get("mode", "general")

    # Clean filename from query
    slug = "_".join(query.lower().split()[:6])
    slug = "".join(c if c.isalnum() or c == "_" else "" for c in slug)
    filename = f"output_{slug}.md"

    content = f"""# Codebase Analysis

**Query:** {query}
**Mode:** {mode}

---

{answer}
"""

    Path(filename).write_text(content, encoding="utf-8")
    print(f"\nAnswer saved to: {filename}")

    return {}


# -----------------------------
# 11) Build Graph
# -----------------------------
g = StateGraph(State)

g.add_node("ingest_repo", ingest_repo)
g.add_node("index_code", index_code)
g.add_node("classify_query", classify_query)
g.add_node("retrieve_chunks", retrieve_chunks)
g.add_node("explain_code", explain_code)
g.add_node("save_output", save_output)          # new node

g.add_edge(START, "ingest_repo")
g.add_edge("ingest_repo", "index_code")
g.add_edge("index_code", "classify_query")
g.add_edge("classify_query", "retrieve_chunks")
g.add_edge("retrieve_chunks", "explain_code")
g.add_edge("explain_code", "save_output")       # new edge
g.add_edge("save_output", END)

app = g.compile()


