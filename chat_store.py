"""
chat_store.py
─────────────
Persistent chat history using SQLite.

Schema
------
conversations  (id, title, repo_path, created_at, updated_at)
messages       (id, conversation_id, role, content, mode, created_at)

All timestamps are ISO-8601 UTC strings.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Optional

DB_PATH = "chats.db"          # sits next to your app; override via env if needed


# ── helpers ───────────────────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")   # safe concurrent reads
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ── initialise ────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create tables if they don't exist. Safe to call on every startup."""
    with _connect() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id          TEXT PRIMARY KEY,
                title       TEXT NOT NULL,
                repo_path   TEXT NOT NULL,
                last_model_id TEXT,
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id                  TEXT PRIMARY KEY,
                conversation_id     TEXT NOT NULL
                    REFERENCES conversations(id) ON DELETE CASCADE,
                role                TEXT NOT NULL,   -- 'user' | 'assistant'
                content             TEXT NOT NULL,
                mode                TEXT,            -- 'flow' | 'location' | 'general'
                is_done             INTEGER DEFAULT 1,
                created_at          TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conv
                ON messages(conversation_id, created_at);
        """)

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS repositories (
                id TEXT PRIMARY KEY,
                name TEXT,
                path TEXT UNIQUE,
                indexed_at TEXT
            )
            """
        )
        init_summaries_table(conn)
        conn.commit()


# ── conversations ─────────────────────────────────────────────────────────────

def create_conversation(repo_path: str, title: str = "New chat") -> dict:
    now  = _now()
    cid  = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            "INSERT INTO conversations VALUES (?, ?, ?, ?, ?, ?)",
            (cid, title, repo_path, None, now, now),
        )
    return {"id": cid, "title": title, "repo_path": repo_path,
            "last_model_id": None, "created_at": now, "updated_at": now}


def list_conversations() -> list[dict]:
    """Return all conversations newest-first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_conversation(conversation_id: str) -> Optional[dict]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
    return dict(row) if row else None


def rename_conversation(conversation_id: str, title: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE conversations SET title=?, updated_at=? WHERE id=?",
            (title, _now(), conversation_id),
        )

def update_conversation_model(conversation_id: str, model_id: str) -> None:
    """Track the last model used in this conversation."""
    with _connect() as conn:
        conn.execute(
            "UPDATE conversations SET last_model_id=?, updated_at=? WHERE id=?",
            (model_id, _now(), conversation_id),
        )

def delete_conversation(conversation_id: str) -> None:
    """Delete conversation and all its messages (CASCADE handles messages)."""
    with _connect() as conn:
        conn.execute(
            "DELETE FROM conversations WHERE id=?", (conversation_id,)
        )


def _touch_conversation(conversation_id: str, conn: sqlite3.Connection) -> None:
    conn.execute(
        "UPDATE conversations SET updated_at=? WHERE id=?",
        (_now(), conversation_id),
    )

def add_repository(path: str, name: str) -> dict:
    repo_id = str(uuid.uuid4())
    now = _now()
    
    with _connect() as conn:
        # 'REPLACE' ensures that if the 'path' (which is UNIQUE) exists,
        # it updates the 'name' column with our new pretty name.
        conn.execute(
            """
            INSERT OR REPLACE INTO repositories (id, name, path, indexed_at) 
            VALUES (
                COALESCE((SELECT id FROM repositories WHERE path = ?), ?), 
                ?, ?, ?
            )
            """,
            (path, repo_id, name, path, now)
        )
        conn.commit()
        
        # Fetch the record (whether just inserted or already existed)
        cursor = conn.execute("SELECT * FROM repositories WHERE path = ?", (path,))
        row = cursor.fetchone()
        
    return dict(row) if row else None


def get_repositories() -> list[dict]:
    with _connect() as conn:
        cursor = conn.execute("SELECT * FROM repositories ORDER BY indexed_at DESC")
        return [dict(row) for row in cursor.fetchall()]

# ── messages ──────────────────────────────────────────────────────────────────

def add_message(
    conversation_id: str,
    role: str,
    content: str,
    mode: Optional[str] = None,
    is_done: bool = True,
) -> dict:
    """Append a message and bump the conversation's updated_at."""
    now = _now()
    mid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            "INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?)",
            (mid, conversation_id, role, content, mode, 1 if is_done else 0, now),
        )
        _touch_conversation(conversation_id, conn)
    return {"id": mid, "conversation_id": conversation_id, "role": role,
            "content": content, "mode": mode, "is_done": is_done, "created_at": now}


def get_messages(conversation_id: str) -> list[dict]:
    """Return all messages in a conversation, oldest first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at ASC",
            (conversation_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_history_for_llm(conversation_id: str) -> list[dict]:
    """
    Return messages formatted for the LLM context window:
        [{"role": "user"|"assistant", "content": "..."}]
    """
    return [
        {"role": m["role"], "content": m["content"]}
        for m in get_messages(conversation_id)
    ]

def init_summaries_table(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS session_summaries (
            id              TEXT PRIMARY KEY,
            repo_path       TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            summary         TEXT NOT NULL,
            created_at      TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_summaries_repo
            ON session_summaries(repo_path, created_at);
    """)

def save_session_summary(repo_path: str, conversation_id: str, summary: str) -> None:
    now = _now()
    sid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            "INSERT INTO session_summaries VALUES (?, ?, ?, ?, ?)",
            (sid, repo_path, conversation_id, summary, now),
        )

def get_repo_summaries(repo_path: str, limit: int = 3) -> list[str]:
    """Retrieve the most recent session summaries for a repo."""
    with _connect() as conn:
        rows = conn.execute(
            """SELECT summary FROM session_summaries
               WHERE repo_path = ?
               ORDER BY created_at DESC LIMIT ?""",
            (repo_path, limit),
        ).fetchall()
    return [r["summary"] for r in rows]