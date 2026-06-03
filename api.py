"""
api.py
──────
FastAPI server for the codebase-chat app.
"""

from __future__ import annotations

import asyncio
import json
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# <-- ADDED: Imported llm from backend
from codebase_chat import (
    app as graph_app,
    get_windowed_history,
    generate_session_summary,
    add_message,
    load_repo_only,
    run_query,
    new_conversation,
    get_all_conversations,
    get_conversation,
    get_conversation_messages,
    rename_chat,
    delete_chat,
    prepare_explain_messages,
    list_repositories,
)
from chat_store import update_conversation_model, save_session_summary
from model_manager import get_llm, list_models, DEFAULT_MODEL_ID

# <-- ADDED: LangChain message types
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage 

app = FastAPI(title="Codebase Chat API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}


# ─── Request / Response models ────────────────────────────────────────────────

class LoadRepoRequest(BaseModel):
    repo_path: str
    custom_name: Optional[str] = None

class NewConversationRequest(BaseModel):
    repo_path: str
    title: Optional[str] = "New chat"

class RenameRequest(BaseModel):
    title: str

class QueryRequest(BaseModel):
    query: str
    model_id: Optional[str] = None   # e.g. "groq/llama-3.1-70b-versatile"


# ─── Standard endpoints ───────────────────────────────────────────────────────

@app.post("/repo/load")
def load_repo(body: LoadRepoRequest):
    try:
        return load_repo_only(body.repo_path, custom_name=body.custom_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/repos")
def list_repos():
    return list_repositories()

@app.get("/models")
def get_models():
    """Return all supported models with their availability status."""
    return list_models()


@app.get("/conversations")
def list_convs():
    return get_all_conversations()


@app.post("/conversations")
def create_conv(body: NewConversationRequest):
    try:
        return new_conversation(repo_path=body.repo_path, title=body.title)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/conversations/{conversation_id}")
def get_conv(conversation_id: str):
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@app.get("/conversations/{conversation_id}/messages")
def get_msgs(conversation_id: str):
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return get_conversation_messages(conversation_id)


@app.patch("/conversations/{conversation_id}")
def rename_conv(conversation_id: str, body: RenameRequest):
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    rename_chat(conversation_id, body.title)
    return {"ok": True}


@app.delete("/conversations/{conversation_id}")
def delete_conv(conversation_id: str):
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    # Use the stored last_model_id — works automatically now
    model_id = conv.get("last_model_id")
    summary = generate_session_summary(
        conversation_id=conversation_id,
        repo_path=conv["repo_path"],
        model_id=model_id,
    )
    if summary:
        save_session_summary(conv["repo_path"], conversation_id, summary)

    delete_chat(conversation_id)
    return {"ok": True}


@app.post("/conversations/{conversation_id}/query")
def query_conv(conversation_id: str, body: QueryRequest):
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    try:
        return run_query(
            repo_path=conv["repo_path"],
            query=body.query,
            conversation_id=conversation_id,
            model_id=body.model_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Streaming endpoint ───────────────────────────────────────────────────────

@app.post("/conversations/{conversation_id}/query/stream")
async def stream_query_conv(conversation_id: str, body: QueryRequest):
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    async def event_generator():
        try:
            history = get_windowed_history(conversation_id, model_id=body.model_id)

            inputs = {
                "repo_path"      : conv["repo_path"],
                "query"          : body.query,
                "ready"          : True,
                "conversation_id": conversation_id,
                "chat_history"   : history,
                "model_id"       : body.model_id,
            }

            current_state: dict = {}

            # ── 1. classify_query ──────────────────────────────────────────
            yield f"data: {json.dumps({'type': 'node_start', 'node': 'classify_query'})}\n\n"
            await asyncio.sleep(0)

            loop   = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: graph_app.nodes["classify_query"].invoke({**inputs}),
            )
            current_state.update(result)

            yield f"data: {json.dumps({'type': 'node_done', 'node': 'classify_query'})}\n\n"

            # ── 2. retrieve_chunks ─────────────────────────────────────────
            yield f"data: {json.dumps({'type': 'node_start', 'node': 'retrieve_chunks'})}\n\n"

            merged = {**inputs, **current_state}
            result = await loop.run_in_executor(
                None,
                lambda: graph_app.nodes["retrieve_chunks"].invoke(merged),
            )
            current_state.update(result)

            yield f"data: {json.dumps({'type': 'node_done', 'node': 'retrieve_chunks'})}\n\n"

            if "retrieved_chunks" in result:
                sources = [
                    {"file": doc.metadata.get("file")}
                    for doc in result["retrieved_chunks"][:5]
                ]
                yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

            # ── 3. explain_code — true async token streaming ───────────────
            yield f"data: {json.dumps({'type': 'node_start', 'node': 'explain_code'})}\n\n"

            state_for_explain = {**inputs, **current_state}
            
            # Run the prompt preparation in a background thread so it doesn't block FastAPI
            messages, _, _ = await loop.run_in_executor(
                None, 
                lambda: prepare_explain_messages(state_for_explain)
            )

            # <-- CHANGED: Convert raw dictionaries into LangChain Message objects
            lc_messages = []
            for m in messages:
                if m["role"] == "system": 
                    lc_messages.append(SystemMessage(content=m["content"]))
                elif m["role"] == "user": 
                    lc_messages.append(HumanMessage(content=m["content"]))
                elif m["role"] == "assistant": 
                    lc_messages.append(AIMessage(content=m["content"]))

            full_answer = ""

            # Stream using the per-request LLM (supports Ollama, Groq, Gemini)
            _llm = get_llm(body.model_id)

            # Gemini 2.5 Flash has a thinking phase that can delay the first token
            # significantly. We wrap iteration in a per-chunk timeout so a genuine
            # network/API hang surfaces as an error rather than a silent freeze.
            provider = (body.model_id or "").split("/")[0]
            FIRST_TOKEN_TIMEOUT = 60 if provider == "gemini" else 30  # seconds

            astream_iter = _llm.astream(lc_messages).__aiter__()
            first_token = True
            while True:
                try:
                    timeout = FIRST_TOKEN_TIMEOUT if first_token else 30
                    chunk = await asyncio.wait_for(astream_iter.__anext__(), timeout=timeout)
                    first_token = False
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    label = "first token" if first_token else "next token"
                    raise RuntimeError(
                        f"Gemini timed out waiting for {label} after {timeout}s. "
                        "This usually means the API is rate-limited or the request is too large. "
                        "Try again in a few seconds."
                    )
                token = chunk.content
                if token:
                    full_answer += token
                    yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
                    await asyncio.sleep(0)

            yield f"data: {json.dumps({'type': 'node_done', 'node': 'explain_code'})}\n\n"

            # ── 4. Persist ─────────────────────────────────────────────────
            add_message(conversation_id, "user", body.query)
            add_message(
                conversation_id, "assistant", full_answer,
                mode=current_state.get("mode"),
            )
            # Always persist the resolved model so delete-time summary uses the right provider
            resolved_model_id = body.model_id or DEFAULT_MODEL_ID
            update_conversation_model(conversation_id, resolved_model_id)

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
        


    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )

# ─── Auto-title generation ────────────────────────────────────────────────────

class AutoTitleRequest(BaseModel):
    query: str
    model_id: Optional[str] = None

@app.post("/conversations/{conversation_id}/generate-title")
async def generate_title(conversation_id: str, body: AutoTitleRequest):
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    _llm = get_llm(body.model_id)

    messages = [
        SystemMessage(content=(
            "You are a chat title generator. "
            "Given a user's first message, respond with ONLY a concise title (3–6 words). "
            "Rules: No punctuation at end. No quotes. Title case. "
            "Never start with 'Chat about' or 'Question about'. "
            "Examples: 'how does auth middleware work?' → 'Express Auth Middleware Flow'"
        )),
        HumanMessage(content=f'Generate a title for: "{body.query}"'),
    ]

    try:
        response = await asyncio.get_event_loop().run_in_executor(
            None, lambda: _llm.invoke(messages)
        )
        title = response.content.strip().strip('"')
        rename_chat(conversation_id, title)
        return {"title": title}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))