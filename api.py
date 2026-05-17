"""
api.py
──────
FastAPI server for the codebase-chat app.
"""

from __future__ import annotations

import asyncio
import json
from typing import Optional, AsyncIterator
from urllib import response

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend import (
    app as graph_app,
    add_message,
    get_history_for_llm,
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

app = FastAPI(title="Codebase Chat API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL   = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5-coder:7b"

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


# ─── Async Ollama token stream ────────────────────────────────────────────────

async def ollama_stream_tokens(messages: list[dict]) -> AsyncIterator[str]:
    payload = {
        "model"    : OLLAMA_MODEL,
        "messages" : messages,
        "stream"   : True,
        "options"  : {
            "num_ctx" : 8192,   
            "num_predict": 2048,
            "num_gpu" : -1,     
            "num_thread": 4,
            "temperature": 0,
        },
    }

    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", OLLAMA_URL, json=payload) as response:
            response.raise_for_status()
            buffer = ""
            async for chunk in response.aiter_text():
                buffer += chunk
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if data.get("done"):
                        return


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
            history = get_history_for_llm(conversation_id)

            inputs = {
                "repo_path"      : conv["repo_path"],
                "query"          : body.query,
                "ready"          : True,
                "conversation_id": conversation_id,
                "chat_history"   : history,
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

            full_answer = ""

            async for token in ollama_stream_tokens(messages):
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

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )