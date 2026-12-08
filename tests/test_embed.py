import json

import pytest

from sessiondb import db as sdb
from sessiondb import embed as emb
from sessiondb.cli import cli


@pytest.fixture
def seeded_db():
    conn = sdb.connect(":memory:")
    sid = sdb.start_session(conn, "vibe", session_key="s1")
    sdb.add_event(conn, sid, "prompt", summary="debugging CI failures on windows",
                  content="the matrix job fails on windows-latest with sqlite locking")
    sdb.add_event(conn, sid, "prompt", summary="recipe for sourdough starter",
                  content="flour water salt time fermentation")
    sdb.add_event(conn, sid, "note", summary="unrelated", content="x")
    yield conn


def test_hash_backend_deterministic_and_normalized():
    b = emb.HashBackend()
    v1 = b.embed("hello world")
    v2 = b.embed("hello world")
    v3 = b.embed("something else entirely")
    assert v1 == v2
    assert len(v1) == emb.HASH_DIM
    assert abs(sum(x * x for x in v1) - 1.0) < 1e-6
    # Shared vocabulary scores higher than none.
    assert _cos(v1, b.embed("hello there world")) > _cos(v1, v3)


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_embed_pending_and_semantic_search(seeded_db):
    conn = seeded_db
    # The "unrelated"/"x" event is below MIN_TEXT_LEN and not embedded.
    assert emb.embed_pending(conn, "hash") == 2
    assert emb.embed_pending(conn, "hash") == 0  # nothing pending

    hits = emb.search_semantic(conn, "windows CI sqlite", limit=2, backend_name="hash")
    assert len(hits) == 2
    assert hits[0]["summary"].startswith("debugging CI")
    assert hits[0]["score"] > 0

    with pytest.raises(ValueError):
        emb.get_backend("bogus")


def test_semantic_cli(seeded_db, tmp_path):
    db_path = tmp_path / "s.db"
    conn = sdb.connect(db_path)
    sid = sdb.start_session(conn, "vibe")
    sdb.add_event(conn, sid, "prompt", summary="fix flaky test in pytest suite")
    runner_args = ["--db", str(db_path)]
    import click.testing
    r = click.testing.CliRunner()
    res = r.invoke(cli, runner_args + ["embed", "--backend", "hash"])
    assert res.exit_code == 0, res.output
    res = r.invoke(cli, runner_args + ["search", "flaky pytest", "-S", "-b", "hash", "-n", "1"])
    assert res.exit_code == 0, res.output
    assert "flaky test" in res.output
