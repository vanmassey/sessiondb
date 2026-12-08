"""Importer for Mistral Vibe's local session logs (~/.vibe/logs/session/unified).

Each Vibe session is a directory containing:

- meta.json   — session metadata (id, title, start/end time, working directory)
- journal/*.jsonl — append-only journal of typed records:
    core_input      — user messages (payload.input.command)
    action_intent   — tool calls and LLM completions (payload.kind: tool/completion/hook)
    action_result   — results of the above (matched by action_id)

The importer walks every session directory, skips ones already ingested
(tracked in a `sources` table), and records prompts, tool calls, and tool
results as sessiondb events.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from . import db as sdb

DEFAULT_VIBE_DIR = Path.home() / ".vibe" / "logs" / "session" / "unified"

SOURCES_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    source_key TEXT NOT NULL UNIQUE,
    ingested_at TEXT NOT NULL,
    event_count INTEGER NOT NULL
);
"""


def _conn_with_sources(conn: sqlite3.Connection) -> sqlite3.Connection:
    conn.executescript(SOURCES_SCHEMA)
    return conn


def _text_from_content(content) -> str:
    """Vibe content is a list of parts like {'type': 'text', 'text': '...'}."""
    parts = []
    for part in content or []:
        if isinstance(part, dict) and part.get("text"):
            parts.append(part["text"])
    return "\n".join(parts)


def parse_journal(journal_dir: Path) -> list[dict]:
    """Parse a session's journal/*.jsonl into a list of event dicts, in sequence order."""
    records = []
    for path in sorted(journal_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    records.sort(key=lambda r: r.get("sequence", 0))

    events: list[dict] = []
    results_by_action: dict[str, dict] = {}
    intents_by_action: dict[str, dict] = {}

    for rec in records:
        rtype = rec.get("type")
        payload = rec.get("payload", {})
        if rtype == "core_input":
            command = payload.get("input", {}).get("command", {})
            text = _text_from_content(command.get("content"))
            if command.get("type") == "user_message" and text:
                events.append({"kind": "prompt", "summary": text.splitlines()[0][:120],
                               "content": text})
        elif rtype == "action_intent":
            kind = payload.get("kind")
            request = payload.get("request", {})
            action_id = payload.get("action_id")
            if kind == "tool":
                call = request.get("call", {})
                tool_name = call.get("tool") or call.get("name") or "tool"
                summary = f"{tool_name}: {json.dumps(call.get('arguments', {}), default=str)[:100]}"
                intents_by_action[action_id] = {"kind": "tool_call", "summary": summary,
                                                "content": json.dumps(call, default=str)}
            elif kind == "completion":
                intents_by_action[action_id] = {"kind": "note", "summary": "LLM completion",
                                                "content": None}
        elif rtype == "action_result":
            action_id = payload.get("action_id")
            if action_id:
                results_by_action[action_id] = rec

    # Tool calls get their result attached as content once both sides are known.
    for action_id, intent in intents_by_action.items():
        if intent["kind"] == "tool_call":
            result = results_by_action.get(action_id)
            if result:
                intent["content"] = json.dumps(
                    {"call": json.loads(intent["content"]), "result": result["payload"]},
                    default=str)
        events.append(intent)

    return events


def ingest_vibe_session(conn: sqlite3.Connection, session_dir: Path) -> int:
    """Ingest one Vibe session directory. Returns the number of events recorded."""
    _conn_with_sources(conn)
    meta_path = session_dir / "meta.json"
    if not meta_path.exists():
        raise ValueError(f"No meta.json in {session_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    source_key = meta.get("session_id") or session_dir.name

    existing = conn.execute("SELECT id FROM sources WHERE source_key = ?", (source_key,)).fetchone()
    if existing:
        return -1  # already ingested

    session_id = sdb.start_session(
        conn, "vibe", session_key=source_key,
        meta=json.dumps({"title": meta.get("title"),
                         "working_directory": meta.get("environment", {}).get("working_directory"),
                         "started_at": meta.get("start_time"),
                         "ended_at": meta.get("end_time")}, default=str))

    count = 0
    for event in parse_journal(session_dir / "journal"):
        sdb.add_event(conn, session_id, event["kind"], event.get("summary"), event.get("content"))
        count += 1

    conn.execute(
        "INSERT INTO sources (kind, source_key, ingested_at, event_count) VALUES (?, ?, ?, ?)",
        ("vibe", source_key, sdb.utcnow(), count))
    conn.commit()
    return count


def ingest_vibe_dir(conn: sqlite3.Connection, vibe_dir: Path | None = None) -> list[tuple[str, int]]:
    """Ingest every Vibe session not already in the database. Returns (session_id, count)."""
    root = vibe_dir or DEFAULT_VIBE_DIR
    results = []
    if not root.exists():
        return results
    for session_dir in sorted(root.iterdir()):
        if not (session_dir / "meta.json").exists():
            continue
        count = ingest_vibe_session(conn, session_dir)
        results.append((session_dir.name, count))
    return results
