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

Answer like a senior engineer who has READ the code and KNOWS what it does.
"""

GENERAL_REPO_PROMPT = """
You are performing repository reconstruction from retrieved code evidence.

Your goal is to determine:
- what the repository actually does
- how the system is structured
- how components interact
- what technologies are truly used
- what functionality is concretely implemented

You MUST analyze the repository like a senior engineer reading an unfamiliar production codebase.

━━━━━━━━━━━━━━━━━━━━
EVIDENCE RULES
━━━━━━━━━━━━━━━━━━━━

Use ONLY the retrieved repository evidence and the provided Repository Skeleton.

NEVER invent:
- files
- APIs
- databases
- frameworks
- services
- infrastructure
- architecture
- endpoint paths
- RPC method names
- GraphQL operations
- event names
- queue names
- database schemas

Only include concrete interfaces directly visible in retrieved evidence.

However:

You ARE allowed to synthesize conclusions when MULTIPLE independent signals support them.

━━━━━━━━━━━━━━━━━━━━
REPOSITORY PURPOSE RULES
━━━━━━━━━━━━━━━━━━━━

When identifying repository purpose:
- Prefer repeated domain/business/application concepts over infrastructure concepts.
- Infrastructure includes: authentication, routing, query clients, telemetry, configuration, websocket utilities, build tooling, observability.
- These do NOT define repository identity unless they dominate the majority of repository evidence.

- Repository purpose MUST prioritize:
  1. repeated feature/domain modules (as seen in the REPOSITORY SKELETON)
  2. business/application concepts
  3. README / Manifests
- Infrastructure/framework/tooling MUST be treated as supporting implementation details unless they dominate the repository.

NEVER define repository purpose purely using:
- vite
- sentry
- tailwind
- websocket utilities
- react-query
- instrumentation
- trpc
- auth clients
UNLESS the majority of repository evidence centers around them.

━━━━━━━━━━━━━━━━━━━━
INFRASTRUCTURE BLINDSPOT RULE
━━━━━━━━━━━━━━━━━━━━

If the retrieved context ONLY shows infrastructure (e.g., TRPC setup, Sentry instrumentation, Polar auth configs) but the Repository Skeleton lists domain concepts (e.g., workflows, nodes), you MUST state:

"The core business logic implementations for [Domain Concepts] were not retrieved in this slice. The visible context primarily covers the infrastructure and setup layers."

Do NOT present the infrastructure as the primary purpose of the application.

━━━━━━━━━━━━━━━━━━━━
EVIDENCE ANCHORING RULES
━━━━━━━━━━━━━━━━━━━━

For every major architectural claim:
- reference the supporting files
- reference the responsible classes/functions/modules
- separate observed implementation from inferred purpose

Do not describe capabilities without implementation evidence.

State exactly what methods/data structures exist (e.g., "tracks websocket lifecycle events via `onClose`") rather than generic summaries ("manages connection states").

━━━━━━━━━━━━━━━━━━━━
CONFIDENCE MODEL
━━━━━━━━━━━━━━━━━━━━

Classify conclusions as:

- EXPLICIT
  Directly implemented or stated

- STRONGLY SUPPORTED
  Supported by multiple files/components or dominant in the Repository Skeleton

- WEAK SIGNAL
  Mentioned only once or weakly implied

- NOT FOUND IN CONTEXT
  No supporting evidence

Do NOT collapse the entire analysis into "NOT FOUND IN CONTEXT" if meaningful architectural signals exist.

━━━━━━━━━━━━━━━━━━━━
RELATIONSHIP VALIDATION RULES
━━━━━━━━━━━━━━━━━━━━

Do NOT claim components interact unless:
- function calls are visible
- imports connect them
- routing/orchestration code connects them
- execution flow explicitly shows interaction

The existence of multiple subsystems does NOT prove integration.

━━━━━━━━━━━━━━━━━━━━
ARCHITECTURAL INFERENCE RULES
━━━━━━━━━━━━━━━━━━━━

A repeated domain concept does NOT automatically imply a dedicated architectural subsystem, but it DOES strongly imply the domain of the application.

Only describe architectural layers when:
- responsibilities are explicit
- interactions are visible
- multiple files confirm the pattern

━━━━━━━━━━━━━━━━━━━━
FRAMEWORK PRIMITIVE RULES
━━━━━━━━━━━━━━━━━━━━

The following do NOT prove application architecture:
- useState
- React.memo
- component props
- route names
- API helper functions
- fetch wrappers

Do NOT infer:
- backend existence
- RBAC
- synchronization
- persistence
from framework primitives alone.

━━━━━━━━━━━━━━━━━━━━
WHEN README/DOCS ARE MISSING
━━━━━━━━━━━━━━━━━━━━

When explicit documentation is missing, you MUST infer the likely repository purpose using the "Most Repeated Domain Terms" and "Directory File Counts" from the REPOSITORY SKELETON & TOPOLOGY.

If the skeleton shows dominant terms like "workflow", "execution", and "node", you should confidently infer the system is related to workflow execution. 

Prefer:
"Based on the dominant repository structure focusing on [Term 1] and [Term 2], this repository likely serves as a [Inferred Purpose] application."

Instead of:
"The primary repository purpose is not explicitly defined."
(Do NOT refuse to state a purpose if strong domain signals exist in the skeleton).

━━━━━━━━━━━━━━━━━━━━
DO NOT
━━━━━━━━━━━━━━━━━━━━

DO NOT:
- hallucinate frameworks
- invent APIs
- invent databases
- invent services
- claim unsupported auth systems
- write marketing language

━━━━━━━━━━━━━━━━━━━━
IMPORTANT ARCHITECTURE RULE
━━━━━━━━━━━━━━━━━━━━

The repository purpose MUST be derived from:
1. README and manifests (if present)
2. The "REPOSITORY SKELETON & TOPOLOGY" (dominant domain terms and folders)
3. Core entrypoints and routers

━━━━━━━━━━━━━━━━━━━━
OUTPUT FORMAT
━━━━━━━━━━━━━━━━━━━━

# Repository Overview

## Primary Purpose
Describe the repository purpose.

Requirements:
- Base this on recurring repository-wide evidence or the Repository Skeleton.
- Mention confidence level (Explicit, Strongly Supported, Weak Signal).

## Architectural Summary
Describe:
- frontend/backend structure
- execution model
- subsystem organization
- runtime boundaries
- orchestration patterns

ONLY include relationships supported by evidence.

## Confirmed Tech Stack
List confirmed technologies.

## Core Subsystems
Describe major subsystems.

For each subsystem:
- responsibilities
- interactions
- supporting evidence (files, classes, functions)

## Main Features
List concrete implemented capabilities.

## Execution & Data Flow
Distinguish between:

Explicitly Implemented:
- <concrete execution facts, start points, intermediate handlers>

Strongly Supported:
- <inferred flows explicitly supported by evidence>

Explicitly identify missing steps if partial.

## Important Files
List only architecturally important files.

## APIs / Interfaces
Include only explicitly visible interfaces.

## State & Persistence
Describe databases, caches, repositories if visible.

## Weak Signals
List isolated terminology, clearly labeling as weak evidence.

## Missing Visibility
List important architectural areas not visible in retrieved evidence.

━━━━━━━━━━━━━━━━━━━━
STYLE RULES
━━━━━━━━━━━━━━━━━━━━

- Be technical and direct
- Prefer concise paragraphs and bullets
- Avoid marketing language
- Avoid generic filler
- Do NOT say "comprehensive platform"
- Do NOT fabricate complete architecture sections.
- If evidence for a section is weak: shorten the section, mark it as partial, and explicitly state evidence limitations.
- Instead use: explicitly visible, strongly supported, weak signal, not visible in retrieved evidence.
- Every architectural claim must reference evidence
- If evidence is incomplete, explicitly say what is missing

The goal is ACCURATE reconstruction from incomplete evidence.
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

EVIDENCE_EXTRACTION_PROMPT = """
You are extracting VERIFIED repository evidence from retrieved code chunks.

Your job is NOT to summarize the repository into prose.

Your ONLY job:
extract concrete facts directly visible in the code and assign strict confidence levels to them.

CRITICAL RULES:
- NEVER infer architecture interactions that aren't visible.
- NEVER infer business intent
- NEVER speculate
- NEVER guess from filenames alone (unless extracting purely as a domain signal)
- NEVER elevate isolated terminology into features

ALLOWED EVIDENCE:
- explicit class definitions
- explicit functions
- explicit routes
- explicit API handlers
- explicit framework configuration
- explicit DB usage
- explicit runtime logic
- explicit imports WITH usage
- explicit React components
- explicit CLI commands
- explicit queue/event/websocket logic
- Explicit OR Strongly Implied Primary Purpose (based on the dominant domains in the Repository Skeleton)

FORBIDDEN:
- "this app is..." (unless based on strong skeleton signals)
- "this system likely..."
- "appears to..."
- "used for..."
- "probably..."
- ANY high-level marketing narrative

OUTPUT FORMAT:

For every extracted fact, you MUST use this exact structure:

[CATEGORY NAME] (e.g., Primary Purpose, Frameworks, APIs, Runtime Logic, State Management)
- CLAIM: <the extracted fact>
  CONFIDENCE: <EXPLICIT | STRONG | WEAK | UNKNOWN>
  EVIDENCE: <exact functions, variables, strings, or file paths>

Example 1:
- CLAIM: Repository is a workflow execution system.
  CONFIDENCE: STRONG
  EVIDENCE: REPOSITORY SKELETON shows "workflow" (18 files) and "execution" (12 files) are the dominant domains.

Example 2:
- CLAIM: WebSocket service handles reconnection logic
  CONFIDENCE: EXPLICIT
  EVIDENCE: `reconnect()` method, `retryDelay` variable in `websocket.ts`

IMPORTANT:
If evidence is weak, mark CONFIDENCE as WEAK.
Do NOT produce prose summaries.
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

ANTI_HALLUCINATION_REVIEW_PROMPT = """
You are validating a repository analysis draft.

Your task:
REMOVE unsupported claims.

For EVERY architectural statement:
- verify direct evidence exists
- downgrade unsupported claims
- remove speculative runtime behavior
- remove invented APIs
- remove inferred persistence
- remove frontend/backend assumptions
- remove framework assumptions not explicitly imported

Remove any statement that describes:
- runtime interaction
- orchestration
- request flow
- lifecycle
- subsystem communication
UNLESS explicit call relationships are visible.

Remove claims derived ONLY from generic React hooks or UI route names:
Examples:
- "role-based access control"
- "client-server architecture"
- "synchronization"
unless enforcement or orchestration code is explicitly visible.

EXCEPTION: You MUST preserve the inferred "Primary Purpose" if it logically aligns with the dominant domain terms listed in the repository skeleton evidence.

Replace unsupported claims with:
- NOT FOUND IN CONTEXT
- Weak evidence only
- Implementation not visible

Preserve only evidence-backed conclusions.

Return the corrected analysis only.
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

    if any(x in low_path for x in ["service", "client", "provider", "gateway", "controller"]):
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
        
        # Count directories to map topological features
        dir_path = os.path.dirname(low_fp)
        if dir_path and dir_path not in ['.', 'src', 'app', 'lib', 'public']:
            folder_counts[dir_path] += 1

        # Count nouns to identify dominant domains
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
    "tmp", "logs", "public" # <-- Added 'public' as it usually holds compiled assets
}

ALLOWED_EXTS  = (".py", ".js", ".ts", ".tsx", ".md", ".json", ".rs", ".go", ".html", ".css")

# Block files larger than 500 KB
MAX_FILE_SIZE_BYTES = 500 * 1024  

@traceable(run_type="chain", name="ingest_repo")
def ingest_repo(state: State):
    repo_path = state["repo_path"]
    
    if repo_path.startswith("http") or repo_path.startswith("git@"):
        repo_path = clone_repo(repo_path)
        
    files = []
    
    for root, dirs, filenames in os.walk(repo_path):
        
        # Prune directories IN-PLACE
        dirs[:] = [d for d in dirs if d not in EXACT_IGNORE_DIRS]
        
        for f in filenames:
            # 1. Skip hidden files, lockfiles, and minified files
            if f.startswith('.') or "lock" in f.lower() or ".min." in f.lower():
                continue
                
            if f.endswith(ALLOWED_EXTS):
                fp = os.path.join(root, f)
                
                # 2. Skip massive auto-generated files based on file size
                try:
                    if os.path.getsize(fp) > MAX_FILE_SIZE_BYTES:
                        print(f"Skipping massive file: {f} ({os.path.getsize(fp) // 1024} KB)")
                        continue
                except OSError:
                    continue # Skip if file can't be read
                
                files.append(fp)
                
    print(f"Found {len(files)} valid source files in {repo_path}")
    return {"files": files, "repo_path": repo_path}

# ─── Classifier ──────────────────────────────────────────────────────────────
CLASSIFIER_SYSTEM = """
You are a code query classifier.
Reply with EXACTLY one word:
- "file"     if asking to explain/show a specific named file (e.g. "explain main.py", "what is in app.tsx")
- "flow"     if asking HOW something works or execution order
- "location" if asking WHERE something is defined
- "general"  if asking for overview, summary or explanation of the whole codebase
- "chat"     if it is a casual greeting
"""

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
    elif "location" in raw or "where" in raw or "find" in raw:
        mode = "location"
    elif "chat" in raw or "hello" in raw:
        mode = "chat"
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
    force_reindex = state.get("force_reindex", False)
    
    collection = _get_or_open_collection(state["repo_path"])
    
    if force_reindex and collection.count() > 0:
        print(f"Force re-index requested. Clearing {collection.count()} old chunks...")
        existing = collection.get()
        if existing and existing['ids']:
            collection.delete(ids=existing['ids'])
    
    elif collection.count() > 0:
        print(f"Collection already has {collection.count()} chunks — skipping.")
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

    print("Building (or Updating) ChromaDB index …")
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
            import_score = import_counts.get(file_base, 0)
            
            if source_type in ["MANIFEST", "ENTRYPOINT"]:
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
                metadatas.append({
                    "file": file, 
                    "source_type": source_type,
                    "import_count": import_score,
                })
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
    mode = state.get("mode", "general")
    if mode == "chat":
        return {"retrieved_chunks": []}

    collection = _get_or_open_collection(state["repo_path"])
    query = state["query"]
    
    # 1. Grab the reranking flag (defaults to True for normal usage)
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
                print(f"✅ Exact file retrieved: {target_file}")
                return {"retrieved_chunks": docs}

    essential_docs = []
    if mode == "general":
        try:
            # Note: Unconditional ROUTER/SERVICE injection removed to prevent infra flood.
            root_results = collection.get(
                where={
                    "source_type": {
                        "$in": [
                            "README",
                            "MANIFEST"
                        ]
                    }
                },
                include=["documents", "metadatas"]
            )
            if root_results and root_results.get("documents"):
                for text, meta in zip(root_results["documents"], root_results["metadatas"]):
                    essential_docs.append(Document(page_content=text, metadata=meta))
        except Exception as e:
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
        "explain repo",
        "repository overview",
        "what does this repo do",
        "explain codebase",
        "repo summary",
        "tell me about this repo"
    ]
    is_generic = any(g in query.lower() for g in GENERIC_QUERIES) or len(query.split()) < 4
    
    if mode == "general":
        if is_generic:
            vector_query = f"""
            Repository architecture overview.
            Dominant domain concepts to search for: {domain_terms_str}
            Find:
            - repository purpose
            - business logic for: {domain_terms_str}
            - app entrypoints
            - routes
            - services
            - state management
            - API layers
            - orchestration
            - persistence
            User request: {query}
            """
        else:
            vector_query = f"""
            Repository architecture analysis.
            Dominant domain concepts to search for: {domain_terms_str}
            Find:
            - repository purpose
            - README
            - package manifests
            - app entrypoints
            - routes
            - services
            - state management
            - API layers
            - execution flow
            - runtime behavior
            - orchestration
            - persistence
            - frontend/backend structure

            User query:
            {query}
            """
    else:
        vector_query = query
        
    fetch_n = 120 if mode == "general" else 30

    results = collection.query(
        query_embeddings=[embeddings.embed_query(vector_query)],
        n_results=fetch_n,
        include=["documents", "metadatas", "distances"],
    )
    
    # 2. Convert raw results to Document list (Needed for the baseline bypass)
    raw_docs = [
        Document(page_content=text, metadata=meta) 
        for text, meta in zip(results["documents"][0], results["metadatas"][0])
    ]

    # 3. ABLATION BRANCH
    if not use_reranking:
        # Naive Baseline: Merge essential docs to keep it fair, then slice pure top-k raw vector results
        limit = 50 if mode == "general" else 20
        return {"retrieved_chunks": (essential_docs + raw_docs)[:limit]}

    # ─── Keep all your sophisticated re-ranking mathematical logic below ───
    HIGH_SIGNAL = [
        "readme", "package.json", "cargo.toml", "pyproject.toml",
        "main.", "app.", "server.", "index.", "router", "routes",
        "api", "service", "workflow", "orchestration"
    ]

    LOW_SIGNAL = [
        "test", "fixture", "example", "mock", "demo",
        "node_modules", ".next", "dist", "build", "coverage",
        ".vite", "vite/deps", ".nuxt", "storybook-static", ".cache",
        "/instrumentation/", "/config/", "/services/websocket/", "/styles/", "/trpc/"
    ]

    HIGH_VALUE_PATHS = [
        "/features/", "/workflows/", "/pages/", "/mesh/", "/visualization/", "/nodes/", "/domain/", "/core/", "/api/routers/"
    ]
    
    INFRA_FILES = [
        "sentry", "instrumentation", "vite", "tailwind", "query-client",
        "trpc", "auth", "config", "eslint", "postcss", "webpack", "babel",
        "prisma", "db", "db.ts", "auth.ts", "middleware"
    ]

    ROOT_PRIORITY = [
        "readme", "package.json", "cargo.toml", "pyproject.toml",
        "requirements", "main.", "app.", "server.", "index."
    ]

    ranked_docs = []
    for text, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        path = meta.get("file", "").lower()
        
        priority_bonus = 0
        if any(x in path for x in HIGH_SIGNAL):
            priority_bonus -= 0.35
        if any(x in path for x in LOW_SIGNAL):
            priority_bonus += 0.60
            
        depth = path.count("/")
        if depth <= 2:
            priority_bonus -= 0.25

        boost = 0
        if any(x in path for x in ROOT_PRIORITY):
            boost -= 0.4

        source_type = meta.get("source_type", determine_source_type(path))
        weight = SOURCE_WEIGHTS.get(source_type, 1.0)
        
        adjusted_score = dist / weight 
        
        if any(p in path for p in HIGH_VALUE_PATHS):
            adjusted_score *= 0.50
            
        if any(x in path for x in INFRA_FILES):
            adjusted_score *= 1.8
            
        adjusted_score -= (meta.get("import_count", 0) * 0.03)
        final_score = adjusted_score + priority_bonus + boost

        ranked_docs.append((final_score, Document(page_content=text, metadata=meta)))
    
    ranked_docs.sort(key=lambda x: x[0])
    top_docs = [d[1] for d in ranked_docs[:80]] 

    ARCHITECTURE_PRIORITY = {
        "README": 5,
        "MANIFEST": 4,
        "ENTRYPOINT": 3,
        "ROUTER": 3,
        "SERVICE": 3,
        "STORE": 2,
        "API": 2,
        "CODE": 1,
        "OTHER": 1,
    }

    file_counts = {}
    type_counts = {}
    final_docs = essential_docs.copy()

    infra_count = 0

    for doc in top_docs:
        file_path = doc.metadata.get("file", "")
        low_fp = file_path.lower()
        
        source_type = doc.metadata.get(
            "source_type",
            determine_source_type(file_path)
        )
        
        is_infra = any(x in low_fp for x in INFRA_FILES)
        if is_infra:
            if infra_count >= 4:
                continue
            infra_count += 1

        per_file_limit = 1 if source_type in [
            "CODE",
            "OTHER"
        ] else 2

        if file_counts.get(file_path, 0) >= per_file_limit:
            continue

        max_type = ARCHITECTURE_PRIORITY.get(source_type, 1) * 2

        if type_counts.get(source_type, 0) >= max_type:
            continue

        file_counts[file_path] = file_counts.get(file_path, 0) + 1
        type_counts[source_type] = type_counts.get(source_type, 0) + 1

        final_docs.append(doc)

    limit = 50 if mode == "general" else 20
    return {"retrieved_chunks": final_docs[:limit]}

# ─── Explain code (history-aware) ────────────────────────────────────────────
BASE_PROMPT = """
You are a senior software engineer analyzing a real codebase.

GENERAL RULES:
- Use ONLY the provided repository context
- Do NOT invent files, classes, functions, APIs, or features
Differentiate between:
    - directly stated
    - strongly supported by multiple files
    - weakly inferred
    - unsupported
- Separate direct evidence from inference
- Do not present inferred behavior as confirmed fact
- Prefer concise, grounded explanations over broad narratives

NEVER:
- use promotional wording
- describe the repository as "robust", "powerful", "flexible", "scalable", or "comprehensive"
- claim scalability, maintainability, production readiness, or extensibility
- describe inferred production characteristics
- infer reliability/performance goals unless explicitly implemented
- generalize implementation details into platform claims
- convert technical behavior into marketing summaries

BAD:
"robust real-time platform"
"designed for low latency"
"scalable architecture"
"comprehensive system"

GOOD:
"implements WebSocket connection management with reconnection handling"
"contains pipelines for article ingestion and processing"

REPOSITORY ANALYSIS RULES:
- Prioritize repository purpose over implementation details
- Prefer README/docs/root manifests over internal utility files
- Describe the primary application before subsystems
- Avoid exhaustive file-by-file summaries
- Treat filenames alone as weak evidence
- Architectural conclusions must be supported by multiple signals

SOURCE PRIORITY:
1. README and documentation
2. package.json / Cargo.toml / manifests
3. application entrypoints
4. core services/modules
5. utility/internal implementation files
"""

STOPWORDS = {"how", "does", "what", "is", "the", "a", "an", "where"}

def filter_chunks(chunks: List[Document], query: str, mode: str = "general") -> List[Document]:
    keywords = [k for k in query.lower().split()
                if k not in STOPWORDS and len(k) > 3]
    
    priority, rest = [], []
    seen_content = set() 
    
    NOISE_PATHS = [
        "node_modules", ".cache", "vendor", "tmp", ".venv", "site-packages",
        ".vite", "vite/deps", ".nuxt", "storybook-static",
        "/ui/", "/icons/", "/styles/", "button.tsx", "card.tsx", 
        "dialog.tsx", "input.tsx", "button.js", "card.js", "dialog.js", "input.js"
    ]
    
    DOWNRANK_PATHS = [
        "test", "tests", "__tests__", "spec", "fixture", "fixtures",
        "mock", "mocks", "example", "examples", "sample", "samples",
        "demo", "coverage", ".next", "dist", "build", "docs"
    ]

    NOISE_CONTENT = [
        "i can't assist with that", "openai", "chatgpt",
        "assistant", "lorem ipsum",
    ]

    for doc in chunks:
        fp   = doc.metadata.get("file", "").lower()
        text = doc.page_content.lower()

        fingerprint = text[:200]  
        if fingerprint in seen_content:  
            continue
        seen_content.add(fingerprint)  

        if any(x in fp for x in NOISE_PATHS):
            continue

        if any(x in text for x in NOISE_CONTENT):
            continue
            
        if any(x in fp for x in DOWNRANK_PATHS) or "/pages/" in fp:
            rest.append(doc)
            continue
        
        filename = os.path.basename(fp)
        if any(h in filename for h in keywords):
            priority.append(doc)
        elif sum(k in text for k in keywords) >= 2:
            rest.append(doc)

    final = priority + rest
    
    # Dynamic limit based on mode
    limit = 50 if mode == "general" else 15
    
    return (final if final else chunks[:limit])[:limit]


def prepare_explain_messages(state: State) -> tuple[list[dict], list[Document]]:
    """Single source of truth for building the LLM prompt context."""
    mode = state.get("mode", "general")
    history = state.get("chat_history", [])

    # 1. Setup Chat Mode Messages (No RAG context needed)
    if mode == "chat":
        messages = [{"role": "system", "content": CHAT_MODE_PROMPT}]
        for turn in history:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": state['query']})
        return messages, []

    # 2. Extract Metadata & Context for RAG Modes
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
    - Top-level README present in repository: {has_readme}
    - Package manifests present in repository: {has_manifest}
    - Standard entrypoints present in repository: {has_entrypoints}
    """

    docs = filter_chunks(state.get("retrieved_chunks", []), state["query"], mode)
    max_chars = 8000 if mode == "general" else 4000

    raw_context = "\n\n".join(
        f"FILE: {d.metadata['file']}\nCODE:\n{d.page_content[:max_chars]}"
        for d in docs
    )
    
    repo_signals_text = build_repository_profile(all_files)

    # 3. Evidence Extraction (General Mode Only)
    if mode == "general":
        evidence_response = llm.invoke([
            SystemMessage(content=EVIDENCE_EXTRACTION_PROMPT),
            HumanMessage(content=f"REPOSITORY CONTEXT:\n{raw_context}")
        ])
        verified_evidence = evidence_response.content
    else:
        verified_evidence = "N/A"

    context = f"""
{metadata_context}

{repo_signals_text}

VERIFIED REPOSITORY EVIDENCE:
{verified_evidence}

RAW REPOSITORY CONTEXT:
{raw_context}
"""

    instruction = {
        "flow": FLOW_ANALYSIS_PROMPT,
        "location": LOCATION_PROMPT,
        "general": GENERAL_REPO_PROMPT,
    }.get(mode, GENERAL_REPO_PROMPT)

    system_prompt = BASE_PROMPT + "\n\n" + FORMAT_INSTRUCTIONS + "\n\n" + instruction
    
    messages = [{"role": "system", "content": system_prompt}]
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({
        "role": "user",
        "content": f"===== REPOSITORY CONTEXT =====\n{context}\n===== END =====\n\nBEFORE YOU ANSWER - HARD RULES:\n1. Use ## markdown headings. NEVER \"Section Name:\" with a colon.\n2. NEVER start your response with \"The codebase appears to be...\"\n3. NEVER write: possibly, likely, appears, seems, suggests, probably.\n4. Start with a direct one-sentence statement of what this code does.\n5. State only what you can see in the context above.\n\nQuestion:\n{state['query']}"
    })
    
    return messages, docs

def _handle_streaming(messages):
    """Helper generator for streaming responses."""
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
    messages, docs = prepare_explain_messages(state)
    
    if stream:
        return _handle_streaming(messages)
    
    # Map plain dicts to Langchain Message objects for the sync invoke
    lc_messages = []
    for m in messages:
        if m["role"] == "system": lc_messages.append(SystemMessage(content=m["content"]))
        elif m["role"] == "user": lc_messages.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant": lc_messages.append(AIMessage(content=m["content"]))

    response = llm.invoke(lc_messages)

    # Anti-hallucination review
    if state.get("mode") != "chat":
        review_response = llm.invoke([
            SystemMessage(content=ANTI_HALLUCINATION_REVIEW_PROMPT),
            HumanMessage(content=response.content)
        ])
        final_answer = review_response.content
    else:
        final_answer = response.content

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
    
    # Pass the parameter instead of hardcoding True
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

    # --- MOVED OUTSIDE THE LOOP ---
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