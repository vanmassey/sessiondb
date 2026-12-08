"""CLI for sessiondb.

Design principle: every command is small, composable, and pipes-friendly.
Recording agent activity is one command; querying it is plain SQL via `sessiondb sql`,
plus a shortcut `sessiondb search` for full-text lookups.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from . import DEFAULT_DB, __version__
from . import db as sdb


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="sessiondb")
@click.option("--db", "db_path", default=None, envvar="SESSIONDB_DB",
              help=f"Path to the SQLite database (default ./{DEFAULT_DB}).")
@click.pass_context
def cli(ctx: click.Context, db_path: str | None):
    """A local, queryable index of everything your LLM agents have ever done."""
    ctx.obj = {"conn": sdb.connect(db_path)}


@cli.command()
@click.argument("agent")
@click.option("--key", "session_key", default=None, help="Agent's own session id.")
def start(agent: str, session_key: str | None):
    """Start a new session for AGENT (e.g. 'claude-code'). Prints the session id."""
    session_id = sdb.start_session(ctx_obj_conn(), agent, session_key)
    click.echo(session_id)


@cli.command("end")
@click.argument("session_id", type=int)
def end_session_cmd(session_id: int):
    """Mark SESSION_ID as ended."""
    if not sdb.end_session(ctx_obj_conn(), session_id):
        raise click.ClickException(f"No open session with id {session_id}")
    click.echo(f"Session {session_id} ended.")


@cli.command()
@click.argument("session_id", type=int)
@click.argument("kind", type=click.Choice(["prompt", "tool_call", "tool_result", "diff", "note"]))
@click.option("--summary", "-s", default=None, help="One-line human summary.")
@click.option("--content", "-c", default=None, help="Full payload; defaults to stdin.")
@click.option("--path", "-p", default=None, help="Related file path.")
def event(session_id: int, kind: str, summary: str | None, content: str | None, path: str | None):
    """Record an event in SESSION_ID. Content read from stdin if not given with -c."""
    if content is None:
        content = sys.stdin.read() if not sys.stdin.isatty() else None
    event_id = sdb.add_event(ctx_obj_conn(), session_id, kind, summary, content, path)
    click.echo(event_id)


@cli.command()
@click.option("--backend", "-b", default="auto", show_default=True,
              type=click.Choice(["auto", "hash", "openai"]),
              help="Embedding backend (auto = OpenAI if key set, else offline hash).")
def embed(backend: str):
    """Compute embeddings for events that don't have them yet."""
    from . import embed as embed_mod

    count = embed_mod.embed_pending(ctx_obj_conn(), backend)
    click.echo(f"Embedded {count} event(s).")


@cli.command("search")
@click.argument("query")
@click.option("--limit", "-n", default=20, show_default=True, help="Max results.")
@click.option("--semantic", "-S", is_flag=True, help="Semantic (embedding) search instead of FTS.")
@click.option("--backend", "-b", default="auto", show_default=True,
              type=click.Choice(["auto", "hash", "openai"]), help="Embedding backend.")
def search(query: str, limit: int, semantic: bool, backend: str):
    """Full-text search across all recorded events. Use -S for semantic search."""
    if semantic:
        from . import embed as embed_mod

        rows = embed_mod.search_semantic(ctx_obj_conn(), query, limit, backend)
        if not rows:
            click.echo("No results (run 'sessiondb embed' first).")
            return
        for r in rows:
            click.echo(f"[{r['id']}] {r['score']:.4f} {r['agent']}#{r['session_id']} "
                       f"{r['kind']}: {r['summary'] or ''}")
        return
    rows = sdb.search(ctx_obj_conn(), query, limit)
    if not rows:
        click.echo("No results.")
        return
    for r in rows:
        summary = r["summary"] or (r["content"][:80] if "content" in r.keys() else "")
        click.echo(f"[{r['id']}] {r['ts']} {r['agent']}#{r['session_id']} {r['kind']}: {summary}")


@cli.command()
def stats():
    """Summary counts: sessions, events by kind and agent, tool usage."""
    conn = ctx_obj_conn()
    click.echo(f"sessions: {conn.execute('SELECT count(*) FROM sessions').fetchone()[0]}")
    click.echo(f"events:   {conn.execute('SELECT count(*) FROM events').fetchone()[0]}")
    click.echo("-- events by kind")
    for row in conn.execute("SELECT kind, count(*) AS n FROM events GROUP BY kind ORDER BY n DESC"):
        click.echo(f"  {row['kind']}: {row['n']}")
    click.echo("-- events by agent")
    for row in conn.execute(
        "SELECT s.agent, count(e.id) AS n FROM events e JOIN sessions s ON s.id = e.session_id "
        "GROUP BY s.agent ORDER BY n DESC"
    ):
        click.echo(f"  {row['agent']}: {row['n']}")
    click.echo("-- top tool calls")
    for row in conn.execute(
        "SELECT summary, count(*) AS n FROM events WHERE kind = 'tool_call' "
        "GROUP BY summary ORDER BY n DESC LIMIT 5"
    ):
        click.echo(f"  {row['n']}x {row['summary'][:80]}")


@cli.command()
@click.argument("sql")
def sql(sql: str):
    """Run arbitrary SQL against the database. The escape hatch; use it."""
    conn = ctx_obj_conn()
    try:
        cur = conn.execute(sql)
    except Exception as e:
        raise click.ClickException(str(e))
    if cur.description is None:
        click.echo(f"{cur.rowcount} row(s) affected.")
        return
    rows = cur.fetchall()
    for row in rows:
        click.echo(json.dumps(dict(row), default=str))


@cli.command()
@click.option("--agent", "-a", default=None, help="Filter by agent name.")
@click.option("--open-only", is_flag=True, help="Only sessions without an end time.")
def sessions(agent: str | None, open_only: bool):
    """List recorded sessions with event counts and titles."""
    conn = ctx_obj_conn()
    query = (
        "SELECT s.id, s.agent, s.session_key, s.started_at, s.ended_at, s.meta, "
        "count(e.id) AS n_events "
        "FROM sessions s LEFT JOIN events e ON e.session_id = s.id "
        "WHERE 1=1"
    )
    params: list = []
    if agent:
        query += " AND s.agent = ?"
        params.append(agent)
    if open_only:
        query += " AND s.ended_at IS NULL"
    rows = conn.execute(query + " GROUP BY s.id ORDER BY s.started_at", params).fetchall()
    if not rows:
        click.echo("No sessions recorded.")
        return
    for r in rows:
        title = ""
        if r["meta"]:
            try:
                title = json.loads(r["meta"]).get("title") or ""
            except json.JSONDecodeError:
                pass
        state = "" if r["ended_at"] else " [open]"
        click.echo(f"{r['id']}\t{r['agent']}\t{r['started_at']}\t{r['n_events']} events{state}\t{title}")


@cli.command()
def schema():
    """Print the database schema."""
    conn = ctx_obj_conn()
    for (row,) in conn.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name"):
        click.echo(row + ";")


@cli.command()
@click.argument("db_file", type=click.Path(exists=True, path_type=Path))
def open_db(db_file: Path):
    """Run an ad-hoc SQL script file against the database (for migrations/imports)."""
    conn = ctx_obj_conn()
    conn.executescript(db_file.read_text(encoding="utf-8"))
    conn.commit()
    click.echo("Done.")


@cli.command()
@click.option("--vibe-dir", type=click.Path(exists=True, file_okay=False, path_type=Path),
              default=None, help="Vibe logs directory (default ~/.vibe/logs/session/unified).")
def ingest(vibe_dir: Path | None):
    """Bulk-import Vibe session logs into the database."""
    from . import vibe as vibe_importer

    results = vibe_importer.ingest_vibe_dir(ctx_obj_conn(), vibe_dir)
    imported = [(sid, n) for sid, n in results if n >= 0]
    skipped = len(results) - len(imported)
    for sid, n in imported:
        click.echo(f"{sid}: {n} event(s)")
    click.echo(f"Imported {len(imported)} session(s), skipped {skipped} already ingested.")


@cli.command()
@click.option("--interval", "-i", default=15.0, show_default=True, help="Seconds between re-ingests.")
@click.option("--once", is_flag=True, help="Ingest once and exit (no watch loop).")
def watch(interval: float, once: bool):
    """Keep the database current: re-ingest Vibe logs forever (Ctrl+C to stop)."""
    import time as _time

    from . import vibe as vibe_importer

    while True:
        results = vibe_importer.ingest_vibe_dir(ctx_obj_conn())
        fresh = [(sid, n) for sid, n in results if n > 0]
        stamp = sdb.utcnow()
        if fresh:
            for sid, n in fresh:
                click.echo(f"{stamp} {sid}: +{n} event(s)")
        else:
            click.echo(f"{stamp} up to date")
        if once:
            break
        _time.sleep(interval)


def ctx_obj_conn():
    """Helper: pull the connection stashed by the group callback."""
    import click as _c
    return _c.get_current_context().obj["conn"]


if __name__ == "__main__":
    cli()
