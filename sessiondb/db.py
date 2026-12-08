"""SQLite schema and core write/read logic for sessiondb.

The whole point of sessiondb is that everything agents do lands in SQLite,
so any question can be answered later with SQL. Sessions, tool calls,
prompts, and diffs are recorded with full-text search over prompt content.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import DEFAULT_DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    agent TEXT NOT NULL,               -- e.g. 'vibe', 'claude-code', 'cursor'
    session_key TEXT,                  -- agent's own session id, if any
    started_at TEXT NOT NULL,          -- ISO 8601 UTC
    ended_at TEXT,                     -- NULL while open
    meta TEXT                          -- JSON blob
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    ts TEXT NOT NULL,                  -- ISO 8601 UTC
    kind TEXT NOT NULL,                -- 'prompt' | 'tool_call' | 'tool_result' | 'diff' | 'note'
    agent TEXT,                        -- optional override of session agent
    summary TEXT,                      -- one-line human summary
    content TEXT,                      -- full payload (text/JSON)
    path TEXT,                         -- file path, for file-related events
    meta TEXT                          -- JSON blob
);

CREATE TABLE IF NOT EXISTS diffs (
    id INTEGER PRIMARY KEY,
    event_id INTEGER NOT NULL REFERENCES events(id),
    file_path TEXT NOT NULL,
    patch TEXT NOT NULL                -- unified diff
);

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    summary, content, content='events', content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
    INSERT INTO events_fts(rowid, summary, content) VALUES (new.id, new.summary, new.content);
END;

CREATE TRIGGER IF NOT EXISTS events_ad AFTER DELETE ON events BEGIN
    INSERT INTO events_fts(events_fts, rowid, summary, content)
    VALUES ('delete', old.id, old.summary, old.content);
END;

CREATE TRIGGER IF NOT EXISTS events_au AFTER UPDATE ON events BEGIN
    INSERT INTO events_fts(events_fts, rowid, summary, content)
    VALUES ('delete', old.id, old.summary, old.content);
    INSERT INTO events_fts(rowid, summary, content) VALUES (new.id, new.summary, new.content);
END;
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open (creating if needed) a sessiondb database with the schema applied."""
    path = Path(db_path or DEFAULT_DB)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def start_session(conn: sqlite3.Connection, agent: str, session_key: str | None = None,
                  meta: str | None = None) -> int:
    cur = conn.execute(
        "INSERT INTO sessions (agent, session_key, started_at, meta) VALUES (?, ?, ?, ?)",
        (agent, session_key, utcnow(), meta),
    )
    conn.commit()
    return cur.lastrowid


def end_session(conn: sqlite3.Connection, session_id: int) -> bool:
    cur = conn.execute(
        "UPDATE sessions SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
        (utcnow(), session_id),
    )
    conn.commit()
    return cur.rowcount > 0


def add_event(conn: sqlite3.Connection, session_id: int, kind: str,
              summary: str | None = None, content: str | None = None,
              path: str | None = None, meta: str | None = None) -> int:
    cur = conn.execute(
        "INSERT INTO events (session_id, ts, kind, summary, content, path, meta) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (session_id, utcnow(), kind, summary, content, path, meta),
    )
    conn.commit()
    return cur.lastrowid


def add_diff(conn: sqlite3.Connection, event_id: int, file_path: str, patch: str) -> int:
    cur = conn.execute(
        "INSERT INTO diffs (event_id, file_path, patch) VALUES (?, ?, ?)",
        (event_id, file_path, patch),
    )
    conn.commit()
    return cur.lastrowid


def search(conn: sqlite3.Connection, query: str, limit: int = 20) -> list[sqlite3.Row]:
    """Full-text search over recorded events."""
    return conn.execute(
        """
        SELECT e.id, e.ts, e.kind, e.summary, s.agent, s.id AS session_id
        FROM events_fts f
        JOIN events e ON e.id = f.rowid
        JOIN sessions s ON s.id = e.session_id
        WHERE events_fts MATCH ?
        ORDER BY rank
        LIMIT ?
        """,
        (query, limit),
    ).fetchall()
