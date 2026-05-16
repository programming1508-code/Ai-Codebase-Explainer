# evaluate_ablation.py
import json
from backend import retrieve_chunks, ingest_repo, index_code

# Put the actual paths to 3 local repos on your machine here
REPOS = {
    "frontend": "/home/happy/Projects/react-mui-pro-starter/",
    "backend":  "/home/happy/Projects/FastAPI-app/",
    "cli":      "/home/happy/Projects/cli/",
}

# The 10 questions you are testing
QUERIES = [
    ("general",  "What is the primary architecture of this application?"),
    ("location", "Where is the database connection established?"),
    ("flow",     "What happens when a user authenticates?"),
    
    # 4. Error Handling & Edge Cases (Tests if RAG can find specific catch blocks/middleware)
    ("location", "How are global exceptions or HTTP 500 errors handled and logged?"),
    
    # 5. Configuration & Environment (Tests retrieval of constants/config schemas)
    ("general",  "What environment variables are required to run this application, and where are they loaded?"),
    
    # 6. Data Models & Schemas (Tests semantic mapping of data structures)
    ("location", "Where are the data models, schemas, or types defined for the primary user/entity object?"),
    
    # 7. Core Business Logic (Tests deep semantic retrieval of unique domain rules)
    ("flow",     "What is the business logic or validation rule for processing a transaction or main feature request?"),
    
    # 8. Dependencies & Integrations (Tests keyword matching for external libraries)
    ("general",  "What external APIs or third-party services does this codebase integrate with, and where?"),
    
    # 9. Performance & Optimization (Tests specific utility or middleware discovery)
    ("location", "Where is caching, rate-limiting, or performance optimization implemented?"),
    
    # 10. CLI/Routing Entrypoints (Tests if it can pinpoint the exact routing/command setup)
    ("flow",     "How are API routes or command-line arguments registered and mapped to their respective handlers?")
]

def run_single(repo_path, query, mode, use_reranking, file_list):
    print(f"\n[{'RERANKED' if use_reranking else 'BASELINE'}] {query[:50]}...")
    
    # We build the state with the actual file list now
    state = {
        "repo_path": repo_path,
        "query": query,
        "mode": mode,
        "files": file_list, # <--- We pass the real files here now
        "chat_history": [],
        "use_reranking": use_reranking,
        "retrieved_chunks": [],
    }
    
    try:
        result = retrieve_chunks(state)
        chunks = result.get("retrieved_chunks", [])
        
        if not chunks:
            print("  [!] No chunks retrieved. Is the repository empty or paths incorrect?")
            return
            
        # Print the top 5 files it found
        for i, doc in enumerate(chunks[:5], 1):
            print(f"  {i}. {doc.metadata.get('file', 'unknown')}")
            
    except Exception as e:
        print(f"  Error running query: {e}")

if __name__ == "__main__":
    for repo_name, repo_path in REPOS.items():
        print(f"\n{'='*50}\nPREPARING REPO: {repo_name.upper()}\n{'='*50}")
        
        try:
            # 1. Force the repo to be ingested and indexed first
            print(f"Scanning and indexing {repo_path} (this might take a moment)...")
            ingest_state = ingest_repo({"repo_path": repo_path})
            file_list = ingest_state.get("files", [])
            
            # Index the code (force_reindex=False means it skips if already done)
            index_code({**ingest_state, "force_reindex": False})
            print(f"Ready! Found {len(file_list)} files.")
            
        except Exception as e:
            print(f"Failed to load repo {repo_path}: {e}")
            continue

        # 2. Run the actual evaluation
        print(f"\n{'='*50}\nEVALUATING REPO: {repo_name.upper()}\n{'='*50}")
        for mode, query in QUERIES:
            run_single(repo_path, query, mode, use_reranking=False, file_list=file_list)
            run_single(repo_path, query, mode, use_reranking=True, file_list=file_list)
            print("-" * 40)