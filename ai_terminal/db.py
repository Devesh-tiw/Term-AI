"""
Term-AI SQL persistence layer (SQLite, zero-config, WAL mode).

Stores EVERYTHING across restarts:
  * sessions        – chat threads (auto-titled)
  * messages        – every user/assistant message, forever
  * memories        – long-term memory about the user (ChatGPT-style)
  * reminders       – alarms that fire inside the app
  * notes           – quick notes
  * todos           – to-do list

Database file: ~/.term-ai/term_ai.db
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .config import db_file

SCHEMA_VERSION = 1

_SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS sessions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    title        TEXT    NOT NULL DEFAULT 'New chat',
    model        TEXT,
    summary      TEXT    NOT NULL DEFAULT '',
    created_at   TEXT    NOT NULL,
    updated_at   TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role         TEXT    NOT NULL,           -- user | assistant | system | tool
    content      TEXT    NOT NULL,
    model        TEXT,
    tokens_est   INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS idx_messages_role    ON messages(role);

CREATE TABLE IF NOT EXISTS memories (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    content        TEXT NOT NULL UNIQUE COLLATE NOCASE,
    category       TEXT NOT NULL DEFAULT 'fact',
    importance     REAL NOT NULL DEFAULT 0.5,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    recall_count   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS reminders (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    message     TEXT NOT NULL,
    remind_at   TEXT NOT NULL,                 -- ISO with timezone
    repeat_in   REAL,                          -- minutes, NULL = one-shot
    done        INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders(done, remind_at);

CREATE TABLE IF NOT EXISTS notes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL,
    content     TEXT NOT NULL DEFAULT '',
    tags        TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS todos (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    description TEXT NOT NULL,
    priority    INTEGER NOT NULL DEFAULT 2,    -- 1 high, 2 normal, 3 low
    done        INTEGER NOT NULL DEFAULT 0,
    due_at      TEXT,
    created_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_dt(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class Database:
    """Thin, thread-safe-ish SQLite wrapper. One connection per call —
    SQLite is fast enough for a single-user chat app and this avoids
    cross-thread issues with Textual workers."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else db_file()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            conn.execute(
                f"PRAGMA user_version={SCHEMA_VERSION}"
            )

    # ================================================================ sessions
    def create_session(self, title: str = "New chat", model: str | None = None) -> int:
        now = _now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO sessions (title, model, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (title, model, now, now),
            )
            return int(cur.lastrowid)

    def get_session(self, session_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id=?", (session_id,)
            ).fetchone()
            return dict(row) if row else None

    def last_session_id(self) -> int | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM sessions ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
            return int(row["id"]) if row else None

    def list_sessions(self, limit: int = 25) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT s.*, COUNT(m.id) AS msg_count
                   FROM sessions s LEFT JOIN messages m ON m.session_id = s.id
                   GROUP BY s.id ORDER BY s.updated_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def set_session_title(self, session_id: int, title: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET title=?, updated_at=? WHERE id=?",
                (title, _now(), session_id),
            )

    def set_session_summary(self, session_id: int, summary: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET summary=?, updated_at=? WHERE id=?",
                (summary, _now(), session_id),
            )

    def touch_session(self, session_id: int, model: str | None = None) -> None:
        with self._connect() as conn:
            if model:
                conn.execute(
                    "UPDATE sessions SET updated_at=?, model=? WHERE id=?",
                    (_now(), model, session_id),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET updated_at=? WHERE id=?",
                    (_now(), session_id),
                )

    def delete_session(self, session_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))

    def delete_all_history(self) -> int:
        """Wipe ALL chats (sessions + messages). Returns sessions removed.
        Memories, notes, to-dos and reminders are NOT touched."""
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM sessions")
            return int(n)

    def clear_reminders(self) -> int:
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM reminders").fetchone()[0]
            conn.execute("DELETE FROM reminders")
            return int(n)

    def clear_notes(self) -> int:
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
            conn.execute("DELETE FROM notes")
            return int(n)

    def clear_todos(self) -> int:
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM todos").fetchone()[0]
            conn.execute("DELETE FROM todos")
            return int(n)

    # ================================================================ messages
    def add_message(
        self,
        session_id: int,
        role: str,
        content: str,
        model: str | None = None,
        tokens_est: int = 0,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO messages (session_id, role, content, model, tokens_est, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, role, content, model, tokens_est, _now()),
            )
            conn.execute(
                "UPDATE sessions SET updated_at=? WHERE id=?",
                (_now(), session_id),
            )
            return int(cur.lastrowid)

    def get_messages(self, session_id: int, limit: int = 500) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM (SELECT * FROM messages WHERE session_id=? "
                "ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
                (session_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def count_messages(self, session_id: int) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM messages WHERE session_id=?",
                (session_id,),
            ).fetchone()
            return int(row["c"])

    def search_messages(self, query: str, limit: int = 30) -> list[dict]:
        like = f"%{query}%"
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT m.*, s.title AS session_title
                   FROM messages m JOIN sessions s ON s.id = m.session_id
                   WHERE m.content LIKE ?
                   ORDER BY m.id DESC LIMIT ?""",
                (like, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # ================================================================ memories
    def add_memory(self, content: str, category: str = "fact",
                   importance: float = 0.5) -> int:
        content = " ".join(content.split())
        now = _now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, content FROM memories", ()
            ).fetchall()
            for row in existing:
                if SequenceMatcher(None, content.lower(),
                                   row["content"].lower()).ratio() >= 0.86:
                    conn.execute(
                        "UPDATE memories SET content=?, category=?, importance=?, "
                        "updated_at=? WHERE id=?",
                        (content, category, max(importance, 0.5), now, row["id"]),
                    )
                    return int(row["id"])
            cur = conn.execute(
                "INSERT INTO memories (content, category, importance, created_at, "
                "updated_at) VALUES (?, ?, ?, ?, ?)",
                (content, category, importance, now, now),
            )
            return int(cur.lastrowid)

    def list_memories(self, limit: int = 300) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories ORDER BY importance DESC, updated_at DESC "
                "LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_memory(self, memory_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id=?", (memory_id,))
            return cur.rowcount > 0

    def clear_memories(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories")
            return cur.rowcount

    def touch_memory(self, memory_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE memories SET recall_count = recall_count + 1, "
                "updated_at=? WHERE id=?",
                (_now(), memory_id),
            )

    # ================================================================ reminders
    def add_reminder(self, message: str, remind_at: datetime,
                     repeat_in_minutes: float | None = None) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO reminders (message, remind_at, repeat_in, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    message,
                    remind_at.astimezone(timezone.utc).isoformat(timespec="seconds"),
                    repeat_in_minutes,
                    _now(),
                ),
            )
            return int(cur.lastrowid)

    def _reminder_rows(self, conn: sqlite3.Connection) -> list[dict]:
        rows = conn.execute(
            "SELECT * FROM reminders WHERE done=0 ORDER BY remind_at ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def due_reminders(self, now: datetime | None = None) -> list[dict]:
        now = now or datetime.now(timezone.utc)
        with self._connect() as conn:
            due = [
                r for r in self._reminder_rows(conn)
                if _parse_dt(r["remind_at"]) <= now
            ]
        return due

    def pending_reminders(self) -> list[dict]:
        with self._connect() as conn:
            return self._reminder_rows(conn)

    def complete_reminder(self, reminder_id: int,
                          repeat_next: datetime | None = None) -> None:
        with self._connect() as conn:
            if repeat_next is not None:
                conn.execute(
                    "UPDATE reminders SET remind_at=? WHERE id=?",
                    (
                        repeat_next.astimezone(timezone.utc)
                        .isoformat(timespec="seconds"),
                        reminder_id,
                    ),
                )
            else:
                conn.execute(
                    "UPDATE reminders SET done=1 WHERE id=?", (reminder_id,)
                )

    def delete_reminder(self, reminder_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM reminders WHERE id=?", (reminder_id,))
            return cur.rowcount > 0

    # ================================================================ notes
    def add_note(self, title: str, content: str = "", tags: str = "") -> int:
        now = _now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO notes (title, content, tags, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (title, content, tags, now, now),
            )
            return int(cur.lastrowid)

    def list_notes(self, query: str | None = None, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            if query:
                like = f"%{query}%"
                rows = conn.execute(
                    "SELECT * FROM notes WHERE title LIKE ? OR content LIKE ? OR "
                    "tags LIKE ? ORDER BY updated_at DESC LIMIT ?",
                    (like, like, like, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM notes ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def delete_note(self, note_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM notes WHERE id=?", (note_id,))
            return cur.rowcount > 0

    # ================================================================ todos
    def add_todo(self, description: str, priority: int = 2,
                 due_at: datetime | None = None) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO todos (description, priority, due_at, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    description,
                    priority,
                    due_at.astimezone(timezone.utc).isoformat(timespec="seconds")
                    if due_at else None,
                    _now(),
                ),
            )
            return int(cur.lastrowid)

    def list_todos(self, include_done: bool = False) -> list[dict]:
        with self._connect() as conn:
            if include_done:
                rows = conn.execute(
                    "SELECT * FROM todos ORDER BY done ASC, priority ASC, id ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM todos WHERE done=0 ORDER BY priority ASC, id ASC"
                ).fetchall()
            return [dict(r) for r in rows]

    def complete_todo(self, todo_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE todos SET done=1 WHERE id=?", (todo_id,)
            )
            return cur.rowcount > 0

    def delete_todo(self, todo_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM todos WHERE id=?", (todo_id,))
            return cur.rowcount > 0

    # ================================================================ stats
    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            def one(sql: str) -> int:
                return int(conn.execute(sql).fetchone()[0])
            return {
                "sessions": one("SELECT COUNT(*) FROM sessions"),
                "messages": one("SELECT COUNT(*) FROM messages"),
                "memories": one("SELECT COUNT(*) FROM memories"),
                "reminders_pending": one(
                    "SELECT COUNT(*) FROM reminders WHERE done=0"),
                "notes": one("SELECT COUNT(*) FROM notes"),
                "todos_open": one("SELECT COUNT(*) FROM todos WHERE done=0"),
                "db_size_kb": round(self.path.stat().st_size / 1024, 1)
                if self.path.exists() else 0,
            }


def estimate_tokens(text: str) -> int:
    """Cheap deterministic token estimate (~4 chars per token)."""
    return max(1, len(text) // 4)
