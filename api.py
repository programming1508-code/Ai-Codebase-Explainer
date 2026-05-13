"""
api.py
──────
FastAPI server for the codebase-chat app.

Root cause of block-streaming:
  The `ollama` Python library's stream=True is a synchronous blocking generator.
  Even when wrapped in run_in_executor + asyncio.Queue, uvicorn batches all the
  SSE chunks that arrive in the same event-loop "tick" into one TCP write.
  Because the thread feeds tokens faster than the event loop can schedule flushes,
  you still get blocks.

Real fix:
  Call Ollama's HTTP API directly with `httpx.AsyncClient` and
  `response.aiter_lines()`. Each `async for line` is a genuine coroutine
  suspension — the event loop runs between every single line, and uvicorn
  flushes the socket buffer after each `yield` in the SSE generator.
  No threads, no queues, no batching.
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
    filter_chunks,
    BASE_PROMPT,
    FORMAT_INSTRUCTIONS,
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

class NewConversationRequest(BaseModel):
    repo_path: str
    title: Optional[str] = "New chat"

class RenameRequest(BaseModel):
    title: str

class QueryRequest(BaseModel):
    query: str


# ─── Async Ollama token stream ────────────────────────────────────────────────

async def ollama_stream_tokens(messages: list[dict]) -> AsyncIterator[str]:
    """
    Streams tokens from Ollama's /api/chat endpoint using httpx async HTTP.

    Each `async for line` suspends the coroutine at the network boundary —
    the event loop is genuinely free between tokens, so uvicorn flushes the
    SSE response buffer after every single `yield` in the caller.

    This is fundamentally different from the sync `ollama` library which
    blocks the thread (and therefore the event loop) on every .next() call.
    """
    payload = {
        "model"    : OLLAMA_MODEL,
        "messages" : messages,
        "stream"   : True,
        "options"  : {
            "num_gpu" : 999,
            "num_ctx" : 8192,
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


# ─── Build LLM messages for explain_code ─────────────────────────────────────

def build_explain_messages(state: dict) -> list[dict]:
    from langchain_core.documents import Document

    docs    = filter_chunks(state["retrieved_chunks"], state["query"])
    mode    = state.get("mode", "general")
    history = state.get("chat_history", [])

    context = "\n\n".join(
        f"FILE: {d.metadata['file']}\nCODE:\n{d.page_content[:1200]}"
        for d in docs
    )
    instruction = {
        "flow"    : "\nExplain execution flow step-by-step.\n",
        "location": "\nLocate definitions and file paths.\n",
    }.get(mode, "\nProvide structured overview.\n")

    system_prompt = BASE_PROMPT + "\n\n" + FORMAT_INSTRUCTIONS + "\n\n" + instruction

    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({
        "role": "user",
        "content": (
            f"===== CODE =====\n{context}\n===== END =====\n\n"
            f"Question:\n{state['query']}"
        ),
    })
    return messages, docs


# ─── Standard endpoints ───────────────────────────────────────────────────────

@app.post("/repo/load")
def load_repo(body: LoadRepoRequest):
    try:
        return load_repo_only(body.repo_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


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
            #
            # WHY THIS WORKS:
            #   httpx.AsyncClient.stream() + response.aiter_lines() suspends
            #   at the actual network read boundary. Each `async for line` is
            #   a real await — the event loop runs freely between tokens and
            #   uvicorn flushes the TCP buffer after each SSE yield below.
            #
            # WHY THE OLD WAY FAILED:
            #   The sync ollama library blocks the OS thread on recv(). Even
            #   with run_in_executor + asyncio.Queue, the thread pushes tokens
            #   into the queue faster than the event loop schedules the next
            #   flush cycle, so uvicorn batches multiple tokens into one write.
            #
            yield f"data: {json.dumps({'type': 'node_start', 'node': 'explain_code'})}\n\n"

            state_for_explain = {**inputs, **current_state}
            messages, _ = build_explain_messages(state_for_explain)

            full_answer = ""

            async for token in ollama_stream_tokens(messages):
                full_answer += token
                # Each iteration is a genuine network await — uvicorn flushes here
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