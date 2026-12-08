import json

import pytest
from click.testing import CliRunner

from sessiondb import db as sdb
from sessiondb.cli import cli


@pytest.fixture
def runner(tmp_path):
    db_path = tmp_path / "test.db"
    return CliRunner(), ["--db", str(db_path)]


def test_session_lifecycle_and_search(runner):
    r, args = runner
    res = r.invoke(cli, args + ["start", "vibe", "--key", "abc123"])
    assert res.exit_code == 0, res.output
    sid = int(res.output.strip())

    res = r.invoke(cli, args + ["event", str(sid), "prompt", "-s", "why did we drop the migration"])
    assert res.exit_code == 0, res.output

    res = r.invoke(cli, args + ["search", "migration"])
    assert res.exit_code == 0
    assert "migration" in res.output

    res = r.invoke(cli, args + ["end", str(sid)])
    assert res.exit_code == 0

    res = r.invoke(cli, args + ["end", str(sid)])
    assert res.exit_code != 0  # already ended


def test_sql_escape_hatch(runner):
    r, args = runner
    res = r.invoke(cli, args + ["start", "cursor"])
    sid = int(res.output.strip())
    r.invoke(cli, args + ["event", str(sid), "note", "-s", "hello world", "-c", "body"])
    res = r.invoke(cli, args + ["sql", "SELECT count(*) AS n FROM events"])
    assert json.loads(res.output)["n"] == 1


def test_fts_roundtrip_direct():
    conn = sdb.connect(":memory:")
    sid = sdb.start_session(conn, "claude-code")
    eid = sdb.add_event(conn, sid, "tool_call", summary="edited db.py", content="read schema")
    sdb.add_diff(conn, eid, "sessiondb/db.py", "--- a/db.py\n+++ b/db.py\n")
    hits = sdb.search(conn, "schema")
    assert len(hits) == 1
    assert hits[0]["kind"] == "tool_call"


def test_sessions_listing(runner):
    r, args = runner
    res = r.invoke(cli, args + ["start", "vibe"])
    sid = int(res.output.strip())
    r.invoke(cli, args + ["event", str(sid), "note", "-s", "a note"])
    res = r.invoke(cli, args + ["sessions"])
    assert res.exit_code == 0, res.output
    assert "vibe" in res.output and "1 events" in res.output and "[open]" in res.output

    r.invoke(cli, args + ["end", str(sid)])
    res = r.invoke(cli, args + ["sessions", "--open-only"])
    assert "vibe" not in res.output


def test_stats(runner):
    r, args = runner
    res = r.invoke(cli, args + ["start", "vibe"])
    sid = res.output.strip()
    r.invoke(cli, args + ["event", str(sid), "tool_call", "-s", "bash: git status"])
    res = r.invoke(cli, args + ["stats"])
    assert res.exit_code == 0, res.output
    assert "tool_call: 1" in res.output and "vibe: 1" in res.output
    assert "bash: git status" in res.output
