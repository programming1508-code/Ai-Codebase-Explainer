"""
model_manager.py
────────────────
Unified model switcher for codebase-chat.

Supported providers (all free):
  - ollama  : local models via Ollama (default)
  - groq    : Groq cloud free tier (Llama 3.1 70B, Mixtral, Gemma2)
  - gemini  : Google Gemini free tier (Gemini 2.0 Flash)

Usage:
    from model_manager import get_llm, AVAILABLE_MODELS

    llm = get_llm("groq/llama-3.1-70b-versatile")
    llm = get_llm("gemini/gemini-2.0-flash")
    llm = get_llm("ollama/qwen2.5-coder:7b")   # default
"""

from __future__ import annotations

import os
from typing import Any

# ─── Available models catalogue ──────────────────────────────────────────────

AVAILABLE_MODELS: list[dict] = [
    # ── Ollama (local, always free) ──────────────────────────────────────────
    {
        "id"         : "ollama/qwen2.5-coder:7b",
        "label"      : "Qwen 2.5 Coder 7B",
        "provider"   : "ollama",
        "model"      : "qwen2.5-coder:7b",
        "description": "Default local code model. Fast, no API key needed.",
        "free"       : True,
        "requires_key": None,
    },
    {
        "id"         : "ollama/deepseek-coder:6.7b",
        "label"      : "DeepSeek Coder 6.7B",
        "provider"   : "ollama",
        "model"      : "deepseek-coder:6.7b",
        "description": "Strong code model. Run: ollama pull deepseek-coder:6.7b",
        "free"       : True,
        "requires_key": None,
    },
    {
        "id"         : "ollama/llama3.1:8b",
        "label"      : "Llama 3.1 8B",
        "provider"   : "ollama",
        "model"      : "llama3.1:8b",
        "description": "Meta's latest model. Run: ollama pull llama3.1:8b",
        "free"       : True,
        "requires_key": None,
    },
    {
        "id"         : "ollama/llama3:latest",
        "label"      : "Llama 3 8B",
        "provider"   : "ollama",
        "model"      : "llama3:latest",
        "description": "Meta's latest model. Run: ollama pull llama3:latest",
        "free"       : True,
        "requires_key": None,
    },

    # ── Groq (cloud, free tier — no credit card required) ───────────────────
    {
        "id"         : "groq/llama-3.3-70b-versatile",
        "label"      : "Llama 3.3 70B (Groq)",
        "provider"   : "groq",
        "model"      : "llama-3.3-70b-versatile",
        "description": "Best overall quality. 128k context. Very fast via Groq.",
        "free"       : True,
        "requires_key": "GROQ_API_KEY",
    },
    {
        "id"         : "groq/llama-3.1-8b-instant",
        "label"      : "Llama 3.1 8B Instant (Groq)",
        "provider"   : "groq",
        "model"      : "llama-3.1-8b-instant",
        "description": "Ultra-fast, highest free tier limits (14,400 req/day). 128k context.",
        "free"       : True,
        "requires_key": "GROQ_API_KEY",
    },
    {
        "id"         : "groq/meta-llama/llama-4-scout-17b-16e-instruct",
        "label"      : "Llama 4 Scout 17B (Groq)",
        "provider"   : "groq",
        "model"      : "meta-llama/llama-4-scout-17b-16e-instruct",
        "description": "Latest Llama 4. Strong reasoning. 128k context.",
        "free"       : True,
        "requires_key": "GROQ_API_KEY",
    },

    # ── Gemini (cloud, free tier) ─────────────────────────────────────────────────
    {
        "id"         : "gemini/gemini-2.5-flash",
        "label"      : "Gemini 2.5 Flash",
        "provider"   : "gemini",
        "model"      : "gemini-2.5-flash",
        "description": "Best Gemini free model. 1M context, thinking support.",
        "free"       : True,
        "requires_key": "GOOGLE_API_KEY",
    },
    {
        "id"         : "gemini/gemini-2.5-flash-lite",
        "label"      : "Gemini 2.5 Flash Lite",
        "provider"   : "gemini",
        "model"      : "gemini-2.5-flash-lite",
        "description": "Fast and cheap. Good for quick queries on large codebases.",
        "free"       : True,
        "requires_key": "GOOGLE_API_KEY",
    },
]

# ─── Model ID lookup ─────────────────────────────────────────────────────────

_MODEL_MAP: dict[str, dict] = {m["id"]: m for m in AVAILABLE_MODELS}

DEFAULT_MODEL_ID = "ollama/qwen2.5-coder:7b"


# ─── Factory ─────────────────────────────────────────────────────────────────

def get_llm(model_id: str | None = None) -> Any:
    """
    Return a LangChain-compatible LLM for the given model_id.
    Falls back to the default Ollama model if model_id is None or unrecognised.
    """
    mid = model_id or DEFAULT_MODEL_ID

    if mid not in _MODEL_MAP:
        # Unknown ID — warn and fall back
        print(f"[model_manager] Unknown model '{mid}', falling back to default.")
        mid = DEFAULT_MODEL_ID

    cfg = _MODEL_MAP[mid]
    provider = cfg["provider"]

    if provider == "ollama":
        return _build_ollama(cfg)
    elif provider == "groq":
        return _build_groq(cfg)
    elif provider == "gemini":
        return _build_gemini(cfg)
    else:
        raise ValueError(f"Unknown provider: {provider}")


def _build_ollama(cfg: dict) -> Any:
    from langchain_ollama import ChatOllama
    return ChatOllama(
        model=cfg["model"],
        temperature=0,
        num_ctx=8192,
        num_gpu=-1,
        num_thread=4,
    )


def _build_groq(cfg: dict) -> Any:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Get a free key at https://console.groq.com"
        )
    from langchain_groq import ChatGroq
    return ChatGroq(
        model=cfg["model"],
        temperature=0,
        groq_api_key=api_key,
    )

import time
import asyncio
import threading
from langchain_core.messages import BaseMessage
from typing import Any, Iterator, AsyncIterator

class RateLimiter:
    def __init__(self, rpm: int):
        self.min_interval = 60.0 / rpm
        self.last_called = 0.0
        self._lock = threading.Lock()

    def wait(self):
        """Blocking wait — only call from synchronous (non-async) contexts."""
        with self._lock:
            now = time.time()
            wait_time = self.min_interval - (now - self.last_called)
            if wait_time > 0:
                time.sleep(wait_time)
            self.last_called = time.time()

    def record_call(self) -> float:
        """
        Non-blocking: records a call and returns how many seconds the caller
        should await before making the actual request. Safe to call from async
        context while holding no coroutine-blocking locks.
        """
        with self._lock:
            now = time.time()
            wait_time = self.min_interval - (now - self.last_called)
            wait_time = max(wait_time, 0.0)
            self.last_called = now + wait_time
            return wait_time

_gemini_limiter = RateLimiter(rpm=14)   # Gemini Flash free tier is 15 RPM; stay just under


class RateLimitedGemini:
    """Thin wrapper around ChatGoogleGenerativeAI that enforces RPM limiting."""

    def __init__(self, llm: Any):
        self._llm = llm

    def invoke(self, messages, **kwargs):
        _gemini_limiter.wait()
        return self._llm.invoke(messages, **kwargs)

    def stream(self, messages, **kwargs) -> Iterator:
        _gemini_limiter.wait()
        return self._llm.stream(messages, **kwargs)

    async def astream(self, messages, **kwargs) -> AsyncIterator:
        # record_call() is non-blocking (only acquires a threading.Lock briefly)
        # then we yield control to the event loop for the rate-limit delay.
        wait_time = _gemini_limiter.record_call()
        if wait_time > 0:
            await asyncio.sleep(wait_time)
        async for chunk in self._llm.astream(messages, **kwargs):
            yield chunk

def _build_gemini(cfg: dict) -> Any:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is not set. Get a free key at https://aistudio.google.com"
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(
        model=cfg["model"],
        temperature=0,
        google_api_key=api_key,
    )

    return RateLimitedGemini(llm)   # <-- wrapped, not patched


def _is_ollama_running() -> bool:
    """Quick check if the Ollama server is reachable."""
    import urllib.request
    try:
        urllib.request.urlopen("http://localhost:11434", timeout=2)
        return True
    except Exception:
        return False

def list_models() -> list[dict]:
    """Return catalogue with availability status based on env vars and Ollama connectivity."""
    ollama_up = _is_ollama_running()
    result = []
    for m in AVAILABLE_MODELS:
        entry = dict(m)
        key = m.get("requires_key")
        if m["provider"] == "ollama":
            entry["available"] = ollama_up
        else:
            entry["available"] = (key is None) or bool(os.getenv(key))
        result.append(entry)
    return result