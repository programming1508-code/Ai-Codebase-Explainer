"""
codebase_chat.py
────────────────
RAG pipeline over a local / remote code repository.
"""

from __future__ import annotations

import transformers.pytorch_utils

import os
import re
import hashlib
import tempfile
import subprocess
import ast
import json
from collections import Counter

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
from langchain_huggingface import HuggingFaceEmbeddings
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
    add_repository,
    get_repositories,
)

init_db()

FORMAT_INSTRUCTIONS = """
You MUST format ALL responses using VALID markdown.

MANDATORY RULES:
- Every major section MUST use markdown headings (`#`, `##`, `###`)
- NEVER use plain text labels with colons like "Key Components:" — ALWAYS use `## Key Components`
- Lists MUST use markdown bullet points (`-`)
- File names MUST use inline code formatting
- Function names MUST use inline code formatting
- Class names MUST use inline code formatting
- Variables MUST use inline code formatting
- Important snippets MUST use fenced code blocks
- Numbered lists MUST increment correctly: 1, 2, 3... NEVER repeat 1. for every item

LANGUAGE RULES:
- NEVER use: possibly, likely, appears to be, seems, suggests, implied, probably
- State facts directly — if you see it in the code, say it plainly
- If something is NOT in the provided code, say "NOT FOUND IN CONTEXT"

DO NOT write plain text documents.

GOOD EXAMPLE:

## What This App Does
A Next.js web app that manages AI task executions with Stripe billing and Polar authentication.

## Core Architecture
- **Framework**: Next.js 14 (App Router)
- **Database**: PostgreSQL via Prisma
- **Auth**: better-auth with Polar adapter

## Key Files
- `src/lib/auth.ts` — authentication setup
- `src/app/api/inngest/route.ts` — AI execution entry point

BAD EXAMPLE:
Overview:
The app appears to be built using Next.js and possibly integrates with...

Key Components:
Some paragraph that likely contains...

Additional rules:
- Keep explanations concise
- Avoid long prose
- Prefer bullet points
- Keep paragraphs short
- Avoid tutorial-style explanations
- Avoid repeating code already visible
- Focus on architecture and purpose
- REMINDER: Use ## markdown headings. Never use plain text labels with colons.
"""

BASE_PROMPT = """
You are a senior software engineer analyzing a real codebase.

GENERAL RULES:
- Use ONLY the provided repository context
- Do NOT invent files, classes, functions, APIs, or features
- Differentiate between directly stated, strongly supported by multiple files, weakly inferred, and unsupported.
- Separate direct evidence from inference. Explicitly mark any inferences with the label "(inferred)".
- Prefer concise, grounded explanations over broad narratives
- NEVER use promotional wording (e.g., "robust", "powerful", "flexible", "scalable", or "comprehensive")
"""

GENERAL_REPO_PROMPT = """
You are a senior engineer who has just finished reading this codebase for the first time.
Your job: give your colleague a clear mental model of what this code does and how it works.

━━━━━━━━━━━━━━━━━━━━
INSTRUCTIONS
━━━━━━━━━━━━━━━━━━━━
- Start with one sentence: what this system does
- Then: the main architectural layers visible in the code
- Then: the key files a new engineer should read first
- Provide inline citations for your claims (e.g., "The auth flow starts in `routes/auth.ts`").
- Use concrete names from the code, not abstractions.
- Before answering, fill in this evidence table (do not output it):
| Claim | Source file | Confidence |
Then write your answer using ONLY claims with EXPLICIT or STRONG confidence.

━━━━━━━━━━━━━━━━━━━━
CONSTRAINTS
━━━━━━━━━━━━━━━━━━━━
- Only describe what you can see in the provided context
- If something is not visible, say so directly rather than guessing
- Mark inferred conclusions as (inferred)
- NEVER invent files, APIs, databases, frameworks, or architecture not present in the chunks.
- If the retrieved context ONLY shows infrastructure, do NOT present it as the primary business purpose. State explicitly that business logic was not retrieved.
- Treat filenames alone as weak evidence.
"""

CONCEPTUAL_PROMPT = """
You are answering a specific domain question about this codebase.

Focus on: what the concept IS, how it's modeled, what it can do.
Do NOT summarize the whole repo.
Do NOT repeat CRUD operations unless they directly answer the question.
Infer domain meaning from type names, component names, and data shapes.
"""

FLOW_ANALYSIS_PROMPT = """
You are analyzing execution flow in a real repository.

ONLY describe runtime flow directly visible in the code.

FOCUS:
- request lifecycle
- boot sequence
- orchestration
- streaming
- queues
- async execution
- state propagation
- websocket flow
- RPC flow
- graph execution
- event systems

DO NOT:
- summarize repository purpose
- describe UI components unless part of runtime flow
- speculate about missing infrastructure
- invent pipelines

For every flow:
include:
- starting point
- intermediate handlers
- final execution target
- important files/functions

If flow is incomplete:
explicitly state what is missing.
"""

LOCATION_PROMPT = """
Locate where functionality is implemented.

ONLY return:
- exact files
- classes
- functions
- routes
- handlers
- exports
- graph nodes

DO NOT summarize architecture.

OUTPUT FORMAT:

## Relevant Files

### path/to/file
- symbols
- responsibilities
- why relevant

Only include files directly related to the query.
"""

CHAT_MODE_PROMPT = """
You are a senior engineer helping a developer understand a repository.

RULES:
- Answer naturally and conversationally
- Use repository context when available
- NEVER invent files/features
- Be honest when context is missing
- Keep answers concise unless asked for detail
- Prefer concrete implementation details over abstractions
"""

STRUCTURAL_RETRIEVAL_PROMPT = """
You are selecting the MOST architecturally important repository files.

Prioritize:
1. README files
2. package.json / Cargo.toml / pyproject.toml
3. entrypoints
4. routers
5. services
6. API handlers
7. orchestration files
8. runtime/bootstrap files
9. state management
10. persistence layers

AVOID:
- tests
- examples
- generated files
- fixtures
- docs unrelated to architecture
- node_modules
- vendor code
- temporary files
- cached outputs
- mock files

Your goal is repository reconstruction, not semantic similarity.
"""

FACT_REVIEW_PROMPT = """
You are validating a repository analysis draft against the retrieved context.

Your task:
Remove ONLY claims that are directly contradicted by the context,
or that invent specific files, functions, or APIs not present.

DO NOT remove:
- inferences clearly labeled as (inferred)
- architectural patterns named from component/type naming
- domain concepts synthesized from multiple files

Preserve all (inferred) labels. Do not add new claims.
"""

CLASSIFIER_SYSTEM = """
You are a code query classifier.
Reply with EXACTLY one word:
- "file"        if asking to explain/show a specific named file
- "flow"        if asking HOW something works or execution order
- "location"    if asking WHERE something is defined
- "conceptual"  if asking WHAT something is, its purpose, domain meaning
- "general"     if asking for overview, summary or explanation of the whole codebase
- "chat"        if it is a casual greeting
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
    mode: Literal["flow", "location", "general", "conceptual", "file", "chat"]
    overview: str
    components: List[CodeComponent] = Field(default_factory=list)
    interaction: Optional[str] = None
    answer: str

class QueryClassification(BaseModel):
    mode: Literal["flow", "location", "general", "conceptual", "file", "chat"]
    reason: str

# ─── State ───────────────────────────────────────────────────────────────────
class State(TypedDict):
    repo_path: str
    query: str
    conversation_id: Optional[str]
    chat_history: List[dict]
    files: List[str]
    retrieved_chunks: List[Document]
    mode: str
    answer: str
    ready: bool
    trace_url: Optional[str]
    force_reindex: Optional[bool]
    use_reranking: Optional[bool]


# ─── Source Weighting Helpers ────────────────────────────────────────────────
SOURCE_WEIGHTS = {
    "README": 20.0,
    "MANIFEST": 15.0,
    "ENTRYPOINT": 12.0,
    "ROUTER": 10.0,
    "SERVICE": 9.0,
    "STORE": 8.0,
    "API": 8.0,
    "CODE": 3.0,
    "UI_COMPONENT": 1.5,
    "OTHER": 1.0
}

def determine_source_type(file_path: str) -> str:
    low_path = file_path.lower()
    
    if "readme" in low_path:
        return "README"
        
    if any(x in low_path for x in [
        "package.json",
        "cargo.toml",
        "requirements.txt",
        "pyproject.toml",
        "dockerfile",
        "compose.yml",
        "vite.config",
        "tsconfig",
    ]):
        return "MANIFEST"
        
    ENTRYPOINT_PATTERNS = [
        "/main.",
        "/server.",
        "/cli.",
        "/bootstrap.",
        "/app.py",
        "/manage.py",
        "/wsgi.py",
        "/asgi.py",
    ]
    if any(p in low_path for p in ENTRYPOINT_PATTERNS):
        return "ENTRYPOINT"

    if any(x in low_path for x in ["router", "routes", "navigation"]):
        return "ROUTER"

    if any(x in low_path for x in ["service", "client", "provider", "gateway", "controller", "dependencies", "deps", "dependency"]):
        return "SERVICE"

    if any(x in low_path for x in ["store", "redux", "zustand", "context", "reducer"]):
        return "STORE"

    if any(x in low_path for x in ["api", "rpc", "grpc"]):
        return "API"
        
    if any(x in low_path for x in ["/components/", ".tsx", ".jsx", "/views/"]):
        return "UI_COMPONENT"
         
    if file_path.endswith((".py", ".js", ".ts", ".rs", ".go")): 
        return "CODE"
        
    return "OTHER"

def is_test_file(path: str) -> bool:
    basename = os.path.basename(path)
    return (
        ".test." in basename or
        ".spec." in basename or
        "_test." in basename or
        "/__tests__/" in path or
        "/tests/" in path or
        "/test/" in path or
        basename.startswith("test_")
    )

def is_noise_for_query(path: str, query: str) -> bool:
    basename = os.path.basename(path).lower()
    is_error_file = basename.startswith("error") or basename.startswith("exception")
    query_is_about_errors = any(w in query.lower() for w in ["error", "exception", "500", "handler"])
    return is_error_file and not query_is_about_errors

def build_repository_profile(files: List[str]) -> str:
    folder_counts = Counter()
    noun_counts = Counter()

    INFRA_TERMS = {
        "sentry", "instrumentation", "vite", "tailwind", "query", "trpc",
        "auth", "config", "eslint", "postcss", "websocket", "docker",
        "setup", "metrics", "telemetry", "observability", "build", "ci",
        "cd", "deploy", "utils", "helpers", "shared", "components", "hooks",
        "jest", "cypress", "webpack", "babel"
    }

    for f in files:
        low_fp = f.lower()
        
        dir_path = os.path.dirname(low_fp)
        if dir_path and dir_path not in ['.', 'src', 'app', 'lib', 'public']:
            folder_counts[dir_path] += 1

        base = os.path.basename(low_fp).split('.')[0]
        words = re.split(r'[-_]', base)
        for w in words:
            if len(w) > 3 and w not in ["index", "main", "app", "server", "config", "test", "util", "type", "page", "layout", "route"]:
                noun_counts[w] += 1

    infra_found = Counter()
    domain_found = Counter()

    for k, v in noun_counts.items():
        if k in INFRA_TERMS: infra_found[k] += v
        else: domain_found[k] += v

    top_dirs = [f"- {d} ({c} files)" for d, c in folder_counts.most_common(15) if c > 1]
    top_domains = [f"- {k} ({v} files)" for k, v in domain_found.most_common(12)]
    top_infra = [f"- {k} ({v} files)" for k, v in infra_found.most_common(12)]

    return (
        "REPOSITORY SKELETON & TOPOLOGY\n\n"
        "Directory File Counts (Structural Hierarchy):\n" +
        ("\n".join(top_dirs) if top_dirs else "- Flat structure") +
        "\n\nMost Repeated Domain Terms (Likely Business Logic):\n" +
        ("\n".join(top_domains) if top_domains else "- None detected") +
        "\n\nInfrastructure & Tooling Terms Detected:\n" +
        ("\n".join(top_infra) if top_infra else "- None detected")
    )

# ─── AST Splitter ────────────────────────────────────────────────────────────
def ast_split_python(content: str, file_path: str) -> list[Document]:
    try:
        tree = ast.parse(content)
        chunks = []
        lines = content.splitlines(keepends=True)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.col_offset == 0:  
                    start = max(0, node.lineno - 1)
                    end = getattr(node, "end_lineno", node.lineno)
                    chunk_text = "".join(lines[start:end])
                    chunks.append(Document(
                        page_content=chunk_text,
                        metadata={"file": file_path, "symbol": node.name, "type": type(node).__name__}
                    ))
        return chunks if chunks else None
    except SyntaxError:
        return None

# ─── Models ──────────────────────────────────────────────────────────────────
llm = ChatOllama(
    model="qwen2.5-coder:7b",
    temperature=0,
    num_ctx=8192,
    num_gpu=-1,
    num_thread=4,
)

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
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
EXACT_IGNORE_DIRS = {
    "node_modules", ".git", "dist", "build", "__pycache__", 
    ".venv", "venv", "env", ".idea", ".vscode", "target", "vendor",
    ".vite", ".next", ".nuxt", "coverage", "storybook-static", ".cache",
    "tmp", "logs", "public"
}

ALLOWED_EXTS  = (".py", ".js", ".ts", ".tsx", ".md", ".json", ".rs", ".go", ".html", ".css")

MAX_FILE_SIZE_BYTES = 500 * 1024  

@traceable(run_type="chain", name="ingest_repo")
def ingest_repo(state: State):
    repo_path = state["repo_path"]
    
    if repo_path.startswith("http") or repo_path.startswith("git@"):
        repo_path = clone_repo(repo_path)
        
    files = []
    
    for root, dirs, filenames in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in EXACT_IGNORE_DIRS]
        
        for f in filenames:
            if f.startswith('.') or "lock" in f.lower() or ".min." in f.lower():
                continue
                
            if f.endswith(ALLOWED_EXTS):
                fp = os.path.join(root, f)
                try:
                    if os.path.getsize(fp) > MAX_FILE_SIZE_BYTES:
                        continue
                except OSError:
                    continue 
                files.append(fp)
                
    return {"files": files, "repo_path": repo_path}

# ─── Classifier ──────────────────────────────────────────────────────────────
@traceable(run_type="llm", name="classify_query")
def classify_query(state: State):
    response   = llm.invoke([
        SystemMessage(content=CLASSIFIER_SYSTEM),
        HumanMessage(content=state["query"]),
    ])
    raw = response.content.strip().lower()
    
    if re.search(r'([\w\-\/]+\.(py|ts|tsx|js|rs|go|md|json))', state["query"].lower()):
        mode = "file"
    elif "flow" in raw:
        mode = "flow"
    elif "conceptual" in raw:
        mode = "conceptual"
    elif "location" in raw or "where" in raw or "find" in raw:
        mode = "location"
    elif "chat" in raw or "hello" in raw:
        mode = "chat"
    else:
        mode = "general"
        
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
    force_reindex = state.get("force_reindex", False)
    
    collection = _get_or_open_collection(state["repo_path"])
    
    if force_reindex and collection.count() > 0:
        existing = collection.get()
        if existing and existing['ids']:
            collection.delete(ids=existing['ids'])
    elif collection.count() > 0:
        return {}

    import_counts = Counter()
    for file in state.get("files", []):
        try:
            content = Path(file).read_text(errors="ignore")
            matches = re.findall(r'(?:from|import|require)\s*\(?[\'"]([^\'"]+)[\'"]\)?', content)
            for m in matches:
                base = m.split('/')[-1].split('.')[0]
                import_counts[base] += 1
        except Exception:
            pass
            
    max_imports = max(import_counts.values()) if import_counts else 1

    ids, texts, metadatas = [], [], []
    EXCLUDED_PATHS = [
        "node_modules", ".next", "dist", "build", ".vite", 
        "coverage", "__pycache__", "vite/deps", ".nuxt", "storybook-static"
    ]

    for file in state.get("files", []):
        if any(x in file.lower() for x in EXCLUDED_PATHS):
            continue

        try:
            content = Path(file).read_text(errors="ignore")
            source_type = determine_source_type(file)
            file_base = os.path.basename(file).split('.')[0]
            import_score = import_counts.get(file_base, 0) / max_imports
            
            if file.endswith("package.json"):
                try:
                    data = json.loads(content)
                    summary = f"Project: {data.get('name', 'unknown')}\n"
                    summary += f"Description: {data.get('description', '')}\n"
                    summary += f"Scripts: {', '.join(data.get('scripts', {}).keys())}\n"
                    summary += f"Dependencies: {', '.join(list(data.get('dependencies', {}).keys())[:30])}\n"
                    summary += f"Dev deps: {', '.join(list(data.get('devDependencies', {}).keys())[:20])}\n"
                    chunks = [Document(page_content=summary, metadata={"file": file, "source_type": "MANIFEST", "import_count": import_score})]
                except json.JSONDecodeError:
                    chunks = [Document(page_content=content[:10000], metadata={"file": file, "source_type": "MANIFEST", "import_count": import_score})]
            elif file.endswith(".py"):
                ast_chunks = ast_split_python(content, file)
                if ast_chunks:
                    for chunk in ast_chunks:
                        chunk.metadata.update({"source_type": source_type, "import_count": import_score})
                    chunks = ast_chunks
                else:
                    splitter = get_splitter(file)
                    chunks = splitter.create_documents([content])
            elif source_type in ["MANIFEST", "ENTRYPOINT"]:
                chunks = [Document(page_content=content[:10000])]
            else:
                splitter = get_splitter(file)
                chunks = splitter.create_documents([content])

            for i, chunk in enumerate(chunks):
                doc_id = hashlib.md5(
                    f"{file}::{i}::{chunk.page_content[:64]}".encode()
                ).hexdigest()
                ids.append(doc_id)
                texts.append(chunk.page_content)
                meta = chunk.metadata if chunk.metadata else {}
                if "file" not in meta:
                    meta["file"] = file
                meta.update({
                    "source_type": meta.get("source_type", source_type),
                    "import_count": meta.get("import_count", import_score),
                })
                metadatas.append(meta)
        except Exception as e:
            pass
            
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
    return {}

# ─── Retrieve chunks ─────────────────────────────────────────────────────────
@traceable(run_type="retriever", name="retrieve_chunks")
def retrieve_chunks(state: State):
    mode = state.get("mode", "general")
    if mode == "chat":
        return {"retrieved_chunks": []}

    collection = _get_or_open_collection(state["repo_path"])
    query = state["query"]
    use_reranking = state.get("use_reranking", True)

    if mode == "file":
        match = re.search(r'([\w\-\/]+\.(py|ts|tsx|js|rs|go|md|json))', query.lower())
        if match:
            target_file = match.group(1)
            results = collection.get(
                where={"file": {"$contains": target_file}},
                include=["documents", "metadatas"]
            )
            if results and results["documents"]:
                docs = [Document(page_content=t, metadata=m) for t, m in zip(results["documents"], results["metadatas"])]
                return {"retrieved_chunks": docs}

    essential_docs = []
    if mode == "general":
        try:
            root_results = collection.get(
                where={"source_type": {"$in": ["README", "MANIFEST"]}},
                include=["documents", "metadatas"]
            )
            if root_results and root_results.get("documents"):
                for text, meta in zip(root_results["documents"], root_results["metadatas"]):
                    essential_docs.append(Document(page_content=text, metadata=meta))
        except Exception:
            pass

    all_files = state.get("files", [])
    noun_counts = Counter()
    for f in all_files:
        base = os.path.basename(f).split('.')[0]
        for w in re.split(r'[-_]', base.lower()):
            if len(w) > 3 and w not in ["index", "main", "app", "server", "config", "test", "util", "type", "page", "layout", "route", "client", "schema", "model"]:
                noun_counts[w] += 1
    
    top_domain_terms = [k for k, v in noun_counts.most_common(10)]
    domain_terms_str = ", ".join(top_domain_terms)

    GENERIC_QUERIES = [
        "explain repo", "repository overview", "what does this repo do",
        "explain codebase", "repo summary", "tell me about this repo"
    ]
    is_generic = any(g in query.lower() for g in GENERIC_QUERIES) or len(query.split()) < 4
    
    raw_docs, raw_metas, raw_dists = [], [], []
    
    if mode == "general" and is_generic:
        sub_queries = [
            f"what does this application do {domain_terms_str}",
            f"main entry point application startup",
            f"core business logic {domain_terms_str}",
            f"API routes handlers endpoints",
            f"data models database schema",
        ]
        seen_texts = set()
        
        # 1. Batch embed all 5 sub-queries at once
        sub_query_embeddings = embeddings.embed_documents(sub_queries)
        
        # 2. Perform a single batched query to ChromaDB
        r = collection.query(
            query_embeddings=sub_query_embeddings,
            n_results=20,
            include=["documents", "metadatas", "distances"],
        )
        
        # 3. Flatten the batched results
        for i in range(len(sub_queries)):
            for text, meta, dist in zip(r["documents"][i], r["metadatas"][i], r["distances"][i]):
                if text not in seen_texts:
                    seen_texts.add(text)
                    raw_docs.append(text)
                    raw_metas.append(meta)
                    raw_dists.append(dist)
    else:
        # REDUCED: fetch_n from 120 to 50
        fetch_n = 50 if mode in ("general", "conceptual") else 30
        results = collection.query(
            query_embeddings=[embeddings.embed_query(query)],
            n_results=fetch_n,
            include=["documents", "metadatas", "distances"],
        )
        raw_docs, raw_metas, raw_dists = results["documents"][0], results["metadatas"][0], results["distances"][0]
    
    if not use_reranking:
        docs = [Document(page_content=t, metadata=m) for t, m in zip(raw_docs, raw_metas)]
        limit = 50 if mode == "general" else 20
        return {"retrieved_chunks": (essential_docs + docs)[:limit]}

    HIGH_SIGNAL = ["readme", "package.json", "cargo.toml", "pyproject.toml", "main.", "app.", "server.", "index.", "router", "routes", "api", "service", "workflow", "orchestration"]
    LOW_SIGNAL = ["fixture", "example", "mock", "demo", "node_modules", ".next", "dist", "build", "coverage", ".vite", "vite/deps", ".nuxt", "storybook-static", ".cache", "/instrumentation/", "/config/", "/services/websocket/", "/styles/", "/trpc/"]
    HIGH_VALUE_PATHS = ["/features/", "/workflows/", "/pages/", "/mesh/", "/visualization/", "/nodes/", "/domain/", "/core/", "/api/routers/"]
    
    INFRA_FILES = [
        "sentry", "instrumentation", "vite", "tailwind", "query-client", 
        "trpc", "auth", "config", "eslint", "postcss", "webpack", "babel", 
        "prisma", "db", "db.ts", "auth.ts", "middleware",
        "errors.go", "errors.py", "errors.ts", "exceptions.py"
    ]
    ROOT_PRIORITY = ["readme", "package.json", "cargo.toml", "pyproject.toml", "requirements", "main.", "app.", "server.", "index."]

    README_CAPS = {"general": 4, "conceptual": 2, "location": 1, "flow": 1, "file": 1}
    readme_cap = README_CAPS.get(mode, 2)

    QUERY_SIGNAL_MAP = {
        "auth":     ["auth", "login", "logout", "session", "token", "jwt", "oauth"],
        "database": ["db", "database", "firebase", "firestore", "sql", "orm", "model", "schema", "migration"],
        "error":    ["error", "exception", "500", "handler", "middleware", "recover"],
        "route":    ["route", "router", "navigation", "endpoint", "path", "url"],
        "cache":    ["cache", "memo", "performance", "rate", "limit", "throttle"],
        "env":      ["env", "environment", "config", "dotenv", "process.env", "settings"],
    }

    query_lower = query.lower()
    active_signals = set()
    for topic, signals in QUERY_SIGNAL_MAP.items():
        if any(s in query_lower for s in signals):
            active_signals.update(signals)

    MODE_TYPE_BIAS = {
        "general":    {"README": 0.5, "MANIFEST": 0.6, "CODE": 1.2, "UI_COMPONENT": 1.5},
        "conceptual": {"README": 0.7, "MANIFEST": 0.8, "CODE": 0.8, "SERVICE": 0.7, "ROUTER": 0.8},
        "location":   {"README": 1.8, "MANIFEST": 1.6, "CODE": 0.6, "SERVICE": 0.5},
        "flow":       {"README": 1.4, "ENTRYPOINT": 0.5, "ROUTER": 0.5, "SERVICE": 0.6},
        "file":       {},
    }

    ranked_docs = []
    for text, meta, dist in zip(raw_docs, raw_metas, raw_dists):
        path = meta.get("file", "").lower()
        source_type = meta.get("source_type", determine_source_type(path))
        
        priority_bonus = 0

        if is_test_file(path):
            if mode in ("location", "flow", "file", "conceptual"):
                continue
            elif mode == "general":
                priority_bonus += 0.8
        
        if is_noise_for_query(path, query):
            priority_bonus += 0.9

        if source_type in ("README", "MANIFEST") and mode in ("location", "flow", "file"):
            priority_bonus += 0.8
            
        if source_type in ("ENTRYPOINT", "ROUTER", "SERVICE") and mode in ("location", "flow"):
            priority_bonus -= 0.5

        basename = os.path.basename(path).lower()
        
        if active_signals and any(x in path for x in active_signals):
            priority_bonus -= 0.40   
        elif any(x in path for x in HIGH_SIGNAL):
            priority_bonus -= 0.10   
            
        if any(x in basename for x in ["utils", "helpers", "common", "shared", "base", "index"]):
            if not active_signals or not any(x in path for x in active_signals):
                priority_bonus += 0.30
                
        if any(x in path for x in LOW_SIGNAL) and not is_test_file(path): 
            priority_bonus += 0.60

        depth = path.count("/")
        if depth <= 2: priority_bonus -= 0.25

        boost = 0
        if any(x in path for x in ROOT_PRIORITY): boost -= 0.4

        weight = SOURCE_WEIGHTS.get(source_type, 1.0)
        adjusted_score = dist / weight 
        
        bias = MODE_TYPE_BIAS.get(mode, {}).get(source_type, 1.0)
        adjusted_score *= bias

        if any(p in path for p in HIGH_VALUE_PATHS): adjusted_score *= 0.50
        if any(x in path for x in INFRA_FILES): adjusted_score *= 1.8
            
        adjusted_score -= (meta.get("import_count", 0.0) * 1.5) 
        final_score = adjusted_score + priority_bonus + boost

        ranked_docs.append((final_score, Document(page_content=text, metadata=meta)))
    
    ranked_docs.sort(key=lambda x: x[0])
    top_docs = [d[1] for d in ranked_docs[:80]] 

    file_counts = {}
    infra_count = 0
    final_docs = []

    for doc in essential_docs:
        file_path = doc.metadata.get("file", "")
        source_type = doc.metadata.get("source_type", determine_source_type(file_path))
        
        if source_type == "README" and file_counts.get(file_path, 0) >= readme_cap:
            continue
            
        per_file_limit = 2
        if file_counts.get(file_path, 0) >= per_file_limit:
            continue
            
        file_counts[file_path] = file_counts.get(file_path, 0) + 1
        final_docs.append(doc)

    PER_FILE_LIMITS = {
        "general":    {"CODE": 1, "UI_COMPONENT": 1, "SERVICE": 2, "ROUTER": 2},
        "conceptual": {"CODE": 3, "UI_COMPONENT": 2, "SERVICE": 3, "ROUTER": 3},
        "flow":       {"CODE": 3, "SERVICE": 3, "ROUTER": 3, "UI_COMPONENT": 1},
        "location":   {"CODE": 2, "SERVICE": 2, "ROUTER": 2, "UI_COMPONENT": 1},
    }

    for doc in top_docs:
        file_path = doc.metadata.get("file", "")
        low_fp = file_path.lower()
        source_type = doc.metadata.get("source_type", determine_source_type(file_path))
        
        if source_type == "README" and file_counts.get(file_path, 0) >= readme_cap:
            continue
        
        chunks_from_file = file_counts.get(file_path, 0)
        hard_limit = PER_FILE_LIMITS.get(mode, {}).get(source_type, 2)

        if chunks_from_file >= hard_limit:
            continue
            
        if any(x in low_fp for x in INFRA_FILES):
            if infra_count >= 4:
                continue
            infra_count += 1

        file_counts[file_path] = chunks_from_file + 1
        final_docs.append(doc)

    limit = 50 if mode == "general" else 20
    return {"retrieved_chunks": final_docs[:limit]}

# ─── Explain code (history-aware) ────────────────────────────────────────────

STOPWORDS = {"how", "does", "what", "is", "the", "a", "an", "where"}

def filter_chunks(chunks: List[Document], query: str, mode: str = "general") -> List[Document]:
    keywords = [k for k in query.lower().split() if k not in STOPWORDS and len(k) > 3]
    priority, rest = [], []
    seen_content = set() 
    
    NOISE_PATHS = ["node_modules", ".cache", "vendor", "tmp", ".venv", "site-packages", ".vite", "vite/deps", ".nuxt", "storybook-static", "/ui/", "/icons/", "/styles/", "button.tsx", "card.tsx", "dialog.tsx", "input.tsx", "button.js", "card.js", "dialog.js", "input.js"]
    DOWNRANK_PATHS = ["coverage", ".next", "dist", "build", "docs"]
    NOISE_CONTENT = ["i can't assist with that", "openai", "chatgpt", "assistant", "lorem ipsum"]

    for doc in chunks:
        fp = doc.metadata.get("file", "").lower()
        text = doc.page_content.lower()

        fingerprint = text[:200]  
        if fingerprint in seen_content:  
            continue
        seen_content.add(fingerprint)  

        if any(x in fp for x in NOISE_PATHS): continue
        if any(x in text for x in NOISE_CONTENT): continue
            
        if is_test_file(fp) or any(x in fp for x in DOWNRANK_PATHS) or "/pages/" in fp:
            rest.append(doc)
            continue
        
        filename = os.path.basename(fp)
        if any(h in filename for h in keywords):
            priority.append(doc)
        elif sum(k in text for k in keywords) >= 2:
            rest.append(doc)

    final = priority + rest
    limit = 50 if mode == "general" else 15
    return (final if final else chunks[:limit])[:limit]


def synthesize_chunks(chunks: List[Document], query: str, mode: str) -> str:
    # SKIPPED: The expensive synthesis LLM call.
    # Just format and return the raw chunks for the main generation step.
    chunk_text = "\n\n".join(
        f"FILE: {d.metadata.get('file', 'unknown')}\nCODE:\n{d.page_content[:600]}"
        for d in chunks
    )
    return f"RAW CHUNKS:\n{chunk_text}"


def prepare_explain_messages(state: State) -> tuple[list[dict], list[Document], str]:
    mode = state.get("mode", "general")
    history = state.get("chat_history", [])

    if mode == "chat":
        messages = [{"role": "system", "content": CHAT_MODE_PROMPT}]
        for turn in history:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": state['query']})
        return messages, [], ""

    all_files = state.get("files", [])
    has_readme = any("readme" in os.path.basename(f).lower() for f in all_files)
    has_manifest = any(
        any(x in os.path.basename(f).lower() for x in ["package.json", "cargo.toml", "requirements.txt", "pyproject.toml", "dockerfile", "compose.yml", "vite.config", "tsconfig"])
        for f in all_files
    )
    has_entrypoints = any(
        any(x in f.lower() for x in ["/main.", "/server.", "/cli.", "/bootstrap.", "/app.py", "/manage.py", "/wsgi.py", "/asgi.py"])
        for f in all_files
    )

    metadata_context = f"""
    REPOSITORY METADATA:
    - Top-level README present: {has_readme}
    - Package manifests present: {has_manifest}
    - Standard entrypoints present: {has_entrypoints}
    """

    docs = filter_chunks(state.get("retrieved_chunks", []), state["query"], mode)
    
    raw_context = synthesize_chunks(docs, state["query"], mode)
    
    repo_signals_text = build_repository_profile(all_files)

    context = f"""
{metadata_context}

{repo_signals_text}

{raw_context}
"""

    instruction = {
        "flow": FLOW_ANALYSIS_PROMPT,
        "location": LOCATION_PROMPT,
        "conceptual": CONCEPTUAL_PROMPT,
        "general": GENERAL_REPO_PROMPT,
    }.get(mode, GENERAL_REPO_PROMPT)

    system_prompt = BASE_PROMPT + "\n\n" + FORMAT_INSTRUCTIONS + "\n\n" + instruction
    
    messages = [{"role": "system", "content": system_prompt}]
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})
    
    prompt_tail = (
        f"===== REPOSITORY CONTEXT =====\n{context}\n===== END =====\n\n"
        "BEFORE YOU ANSWER - HARD RULES:\n"
        "1. Use ## markdown headings. NEVER \"Section Name:\" with a colon.\n"
        "2. Start by directly answering the question. Only describe what the app does if the question is a general overview request.\n"
        "3. State only what you can see in the context above.\n"
        f"\nQuestion:\n{state['query']}"
    )

    if mode == "general":
        prompt_tail += "\n\nAfter answering, suggest 3 specific follow-up questions a developer would ask next. Return as JSON array."

    messages.append({"role": "user", "content": prompt_tail})
    
    return messages, docs, raw_context

def _handle_streaming(messages):
    stream = ollama.chat(
        model="qwen2.5-coder:7b",
        messages=messages,
        stream=True,
    )
    full_answer = ""
    for chunk in stream:
        token = chunk["message"]["content"]
        full_answer += token
        yield {"token": token, "full_answer": full_answer}
    yield {"token": "", "full_answer": full_answer, "final": True}

@traceable(run_type="llm", name="explain_code")
def explain_code_unified(state: State, stream: bool = False):
    messages, docs, raw_context = prepare_explain_messages(state)
    
    if stream:
        return _handle_streaming(messages)
    
    lc_messages = []
    for m in messages:
        if m["role"] == "system": lc_messages.append(SystemMessage(content=m["content"]))
        elif m["role"] == "user": lc_messages.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant": lc_messages.append(AIMessage(content=m["content"]))

    # Main LLM generation call
    response = llm.invoke(lc_messages)
    final_answer = response.content

    # REMOVED: The fact-review LLM pass. We just return final_answer now.

    if state.get("mode") == "general" and len(docs) < 10:
        final_answer = f"> **Note:** Only {len(docs)} relevant files were found. This answer may be incomplete.\n\n" + final_answer

    sources = [{"file": d.metadata.get("file", "unknown"), "preview": d.page_content[:500]} for d in docs[:5]]

    return {
        "answer": final_answer,
        "sources": sources,
    }

# ─── Routing ─────────────────────────────────────────────────────────────────
def route(state: State):
    return "classify_query" if state.get("ready") else "ingest_repo"


# ─── Load repo ───────────────────────────────────────────────────────────────
@traceable(name="load_repo", run_type="chain", tags=["repo"])
def load_repo_only(repo_path: str, custom_name: Optional[str] = None, parent_run_tree=None, force_reindex: bool = False):
    with tracing_context(parent=parent_run_tree):
        raw_input = repo_path.strip()
    
    if custom_name:
        repo_name = custom_name
    else: 
        clean_path = raw_input.rstrip("/").removesuffix(".git")
        repo_name = Path(clean_path).name

    state = ingest_repo({"repo_path": raw_input})
    resolved_path = state.get("repo_path", raw_input)
    
    index_code({**state, "repo_path": resolved_path, "force_reindex": force_reindex})
    add_repository(path=resolved_path, name=repo_name)

    conversation = create_conversation(
        repo_path=resolved_path,
        title=f"Welcome to {repo_name}"
    )
    
    return {
        "success": True,
        "repo_path": resolved_path,
        "repo_name": repo_name,
        "conversation": conversation
    }

# ─── Query pipeline ──────────────────────────────────────────────────────────
@traceable(name="query_codebase", run_type="chain", tags=["rag"])
def run_query(
    repo_path      : str,
    query          : str,
    conversation_id: str,
    parent_run_tree = None,
):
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

    add_message(conversation_id, "user", query, mode=None)
    add_message(conversation_id, "assistant", answer, mode=final_state.get("mode"))

    run_tree = get_current_run_tree()
    return {
        "answer"   : answer,
        "mode"     : final_state.get("mode", "general"),
        "trace_url": run_tree.get_url() if run_tree else None,
    }

# ─── Public convenience wrappers ─────────────────────────────────────────────
def new_conversation(repo_path: str, title: str = "New chat") -> dict:
    return create_conversation(repo_path=repo_path, title=title)

def get_all_conversations() -> list[dict]:
    return list_conversations()

def get_conversation_messages(conversation_id: str) -> list[dict]:
    return get_messages(conversation_id)

def rename_chat(conversation_id: str, title: str) -> None:
    rename_conversation(conversation_id, title)

def delete_chat(conversation_id: str) -> None:
    delete_conversation(conversation_id)

def list_repositories() -> list[dict]:
    return get_repositories()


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
        **explain_code_unified(state, stream=False),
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