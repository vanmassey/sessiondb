# sessiondb

[![CI](https://github.com/vanmassey/sessiondb/actions/workflows/ci.yml/badge.svg)](https://github.com/vanmassey/sessiondb/actions/workflows/ci.yml)

A local, queryable index of everything your LLM agents have ever done.

Agents write code, run tools, make decisions, and hit errors — and all of
that evaporates when the session ends. sessiondb records it in SQLite, so
any question can be answered later with SQL.

```
sessiondb start vibe                 # → 1
sessiondb event 1 prompt -s "why did we drop the migration"
sessiondb search "migration"         # full-text search
sessiondb search "CI failures" -S    # semantic search over embeddings
sessiondb embed                      # compute embeddings for new events
sessiondb sessions                   # list sessions with event counts
sessiondb stats                      # events by kind/agent, top tool calls
sessiondb sql "SELECT agent, count(*) FROM sessions GROUP BY agent"
sessiondb ingest                     # bulk-import Vibe logs (~/.vibe), incrementally
sessiondb watch                      # keep the database current (Ctrl+C to stop)
sessiondb watch --once               # single re-ingest pass
```

## Install

```bash
pip install -e '.[test]'
```

## Design principles

1. **Everything lands in SQLite.** Sessions, prompts, tool calls, diffs.
   If it happened, it should be queryable.
2. **The escape hatch is SQL.** `sessiondb sql` runs arbitrary queries;
   the CLI is sugar, not a cage.
3. **Local-first.** No cloud, no telemetry. Your agent history is yours.
4. **Plugin-friendly.** Any agent can emit events with one command; a
   plugin system for structured ingestion is on the roadmap.

## Schema

- `sessions` — one row per agent session (agent, started/ended, meta)
- `events` — prompts, tool calls, tool results, diffs, notes
- `diffs` — unified patches tied to events
- `events_fts` — FTS5 index over summaries and content

## Roadmap

- [x] `sessiondb ingest` bulk importer for Vibe session logs
- [x] Incremental ingest (journal-position cursor) + `watch` loop
- [x] Semantic search (`-S`): offline hashing backend by default,
      OpenAI `text-embedding-3-small` with `--backend openai` + `OPENAI_API_KEY`
- [ ] `sqlite-vec` vector index (current ranking is brute-force cosine)
- [ ] Plugin hooks for Claude Code, Cursor, and Vibe session logs
- [ ] Datasette integration for exploratory browsing

## License

Apache-2.0
