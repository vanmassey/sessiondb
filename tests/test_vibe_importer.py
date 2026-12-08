import json

import pytest

from sessiondb import vibe


def make_vibe_session(tmp_path, session_id="sess-1", title="Test session"):
    d = tmp_path / session_id
    (d / "journal").mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({
        "session_id": session_id, "title": title,
        "start_time": "2026-11-26T18:59:25+00:00",
        "end_time": "2026-11-26T21:06:36+00:00",
        "environment": {"working_directory": "C:/Users/mvanm/Burl"},
    }), encoding="utf-8")
    journal = [
        {"sequence": 1, "type": "core_input", "payload": {"input": {"command": {
            "type": "user_message", "content": [{"type": "text", "text": "Commit and release."}]}}}},
        {"sequence": 2, "type": "action_intent", "payload": {
            "kind": "tool", "action_id": "a1",
            "request": {"call": {"tool": "bash", "arguments": {"command": "git commit -m x"}}}}},
        {"sequence": 3, "type": "action_result", "payload": {
            "action_id": "a1", "result": {"call_id": "c1", "result": {"ok": True}}}},
        {"sequence": 4, "type": "projection_delta", "payload": {}},  # ignored
    ]
    (d / "journal" / "0000000000000001.jsonl").write_text(
        "\n".join(json.dumps(r) for r in journal), encoding="utf-8")
    return d


def test_parse_journal(tmp_path):
    d = make_vibe_session(tmp_path)
    events, max_seq = vibe.parse_journal(d / "journal")
    kinds = [e["kind"] for e in events]
    assert kinds == ["prompt", "tool_call"]
    assert events[0]["summary"] == "Commit and release."
    assert "git commit" in events[1]["summary"]
    assert max_seq == 4
    result_payload = json.loads(events[1]["content"])
    assert result_payload["result"]["result"]["result"]["ok"] is True


def test_ingest_is_idempotent(tmp_path):
    d = make_vibe_session(tmp_path)
    conn = vibe.sdb.connect(":memory:")
    count = vibe.ingest_vibe_session(conn, d)
    assert count == 2
    assert vibe.ingest_vibe_session(conn, d) == -1  # nothing new
    n = conn.execute("SELECT count(*) FROM events").fetchone()[0]
    assert n == 2
    n_sessions = conn.execute("SELECT count(*) FROM sessions").fetchone()[0]
    assert n_sessions == 1


def test_incremental_ingest(tmp_path):
    d = make_vibe_session(tmp_path)
    conn = vibe.sdb.connect(":memory:")
    assert vibe.ingest_vibe_session(conn, d) == 2

    # New journal activity lands in the same session on re-ingest.
    journal = d / "journal" / "0000000000000002.jsonl"
    journal.write_text(json.dumps({
        "sequence": 5, "type": "core_input", "payload": {"input": {"command": {
            "type": "user_message", "content": [{"type": "text", "text": "follow-up"}]}}}}),
        encoding="utf-8")
    assert vibe.ingest_vibe_session(conn, d) == 1
    rows = conn.execute("SELECT summary FROM events WHERE kind='prompt'").fetchall()
    assert [r["summary"] for r in rows] == ["Commit and release.", "follow-up"]
    assert conn.execute("SELECT count(*) FROM sessions").fetchone()[0] == 1
    assert conn.execute("SELECT cursor FROM sources").fetchone()["cursor"] == 5


def test_ingest_vibe_dir(tmp_path):
    make_vibe_session(tmp_path, "sess-1")
    make_vibe_session(tmp_path, "sess-2", title="Second")
    (tmp_path / "not-a-session").mkdir()  # no meta.json, skipped
    conn = vibe.sdb.connect(":memory:")
    results = vibe.ingest_vibe_dir(conn, tmp_path)
    assert sorted(r[0] for r in results) == ["sess-1", "sess-2"]
    rows = conn.execute("SELECT summary FROM events WHERE kind='prompt'").fetchall()
    assert len(rows) == 2


def test_migration_from_pre_cursor_db(tmp_path):
    """A DB created before cursor tracking must not duplicate events on upgrade."""
    d = make_vibe_session(tmp_path)
    conn = vibe.sdb.connect(":memory:")
    # Simulate the old schema + an old-style ingest result.
    conn.executescript("""
        CREATE TABLE sources (
            id INTEGER PRIMARY KEY, kind TEXT NOT NULL,
            source_key TEXT NOT NULL UNIQUE, ingested_at TEXT NOT NULL,
            event_count INTEGER NOT NULL);
    """)
    conn.execute("INSERT INTO sources VALUES (1, 'vibe', 'sess-1', 't', 2)")
    conn.execute(
        "INSERT INTO sessions (agent, session_key, started_at, meta) "
        "VALUES ('vibe', 'sess-1', 't', '{}')")
    assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 0

    # Opening with the new importer upgrades the schema and wipes the stale import...
    vibe._conn_with_sources(conn)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(sources)")}
    assert "cursor" in cols
    assert conn.execute("SELECT count(*) FROM sources").fetchone()[0] == 0
    # ...so a fresh ingest records each event exactly once.
    assert vibe.ingest_vibe_session(conn, d) == 2
    assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 2
    assert vibe.ingest_vibe_session(conn, d) == -1
    assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 2
