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
    events = vibe.parse_journal(d / "journal")
    kinds = [e["kind"] for e in events]
    assert kinds == ["prompt", "tool_call"]
    assert events[0]["summary"] == "Commit and release."
    assert "git commit" in events[1]["summary"]
    result_payload = json.loads(events[1]["content"])
    assert result_payload["result"]["result"]["result"]["ok"] is True


def test_ingest_is_idempotent(tmp_path):
    d = make_vibe_session(tmp_path)
    conn = vibe.sdb.connect(":memory:")
    count = vibe.ingest_vibe_session(conn, d)
    assert count == 2
    assert vibe.ingest_vibe_session(conn, d) == -1  # skipped on re-ingest
    n = conn.execute("SELECT count(*) FROM events").fetchone()[0]
    assert n == 2
    n_sessions = conn.execute("SELECT count(*) FROM sessions").fetchone()[0]
    assert n_sessions == 1


def test_ingest_vibe_dir(tmp_path):
    make_vibe_session(tmp_path, "sess-1")
    make_vibe_session(tmp_path, "sess-2", title="Second")
    (tmp_path / "not-a-session").mkdir()  # no meta.json, skipped
    conn = vibe.sdb.connect(":memory:")
    results = vibe.ingest_vibe_dir(conn, tmp_path)
    assert sorted(r[0] for r in results) == ["sess-1", "sess-2"]
    rows = conn.execute("SELECT summary FROM events WHERE kind='prompt'").fetchall()
    assert len(rows) == 2
