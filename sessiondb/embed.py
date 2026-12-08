"""Embedding backends and the vector store for semantic search.

Backends produce fixed-dimension float vectors:

- HashBackend (default): deterministic signed bag-of-words hashing, 256 dims.
  Fully offline, no dependencies. Captures shared vocabulary, not synonyms.
- OpenAIBackend: text-embedding-3-small via the OpenAI API (1536 dims).
  Requires OPENAI_API_KEY. Selected with --backend openai.

Vectors are stored in the events_vec table as JSON; ranking is brute-force
cosine similarity in Python. That is plenty for tens of thousands of events;
a sqlite-vec index is the documented next optimization.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import urllib.request
from pathlib import Path

from . import db as sdb

VEC_SCHEMA = """
CREATE TABLE IF NOT EXISTS events_vec (
    event_id INTEGER PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
    backend TEXT NOT NULL,
    dim INTEGER NOT NULL,
    embedding TEXT NOT NULL          -- JSON array of floats
);
"""

HASH_DIM = 256
OPENAI_DIM = 1536


class HashBackend:
    """Offline fallback: signed hashing of word tokens into a fixed vector."""
    name = "hash"
    dim = HASH_DIM

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * HASH_DIM
        for token in _tokens(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % HASH_DIM
            sign = 1.0 if digest[4] % 2 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class OpenAIBackend:
    """API backend: text-embedding-3-small. Needs OPENAI_API_KEY."""
    name = "openai"
    dim = OPENAI_DIM
    model = "text-embedding-3-small"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAIBackend requires OPENAI_API_KEY")

    def embed(self, text: str) -> list[float]:
        req = urllib.request.Request(
            "https://api.openai.com/v1/embeddings",
            data=json.dumps({"model": self.model, "input": text[:8000]}).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        vec = data["data"][0]["embedding"]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def _tokens(text: str) -> list[str]:
    return [t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split()
            if len(t) > 1]


def get_backend(name: str = "auto") -> HashBackend | OpenAIBackend:
    """auto: OpenAI if a key is configured, else the offline hash backend."""
    if name == "openai":
        return OpenAIBackend()
    if name == "hash":
        return HashBackend()
    if name == "auto":
        if os.environ.get("OPENAI_API_KEY"):
            return OpenAIBackend()
        return HashBackend()
    raise ValueError(f"Unknown backend: {name}")


def ensure_vec_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(VEC_SCHEMA)


# Events whose text is shorter than this carry no signal worth embedding.
MIN_TEXT_LEN = 24

_EMBEDDABLE = f"""
length(trim(coalesce(e.summary, '') || char(10) || coalesce(e.content, ''))) >= {MIN_TEXT_LEN}
"""


def embed_pending(conn: sqlite3.Connection, backend_name: str = "auto") -> int:
    """Embed every event that has no vector (or was embedded by another backend)."""
    ensure_vec_schema(conn)
    backend = get_backend(backend_name)
    rows = conn.execute(
        f"""
        SELECT e.id, coalesce(e.summary, '') || char(10) || coalesce(e.content, '') AS text
        FROM events e
        LEFT JOIN events_vec v ON v.event_id = e.id AND v.backend = ?
        WHERE v.event_id IS NULL AND {_EMBEDDABLE}
        """,
        (backend.name,),
    ).fetchall()
    for row in rows:
        vec = backend.embed(row["text"])
        conn.execute(
            "INSERT OR REPLACE INTO events_vec (event_id, backend, dim, embedding) "
            "VALUES (?, ?, ?, ?)",
            (row["id"], backend.name, backend.dim, json.dumps(vec)))
    conn.commit()
    return len(rows)


def search_semantic(conn: sqlite3.Connection, query: str, limit: int = 10,
                    backend_name: str = "auto") -> list[sqlite3.Row]:
    """Rank events by cosine similarity to the query, best first."""
    ensure_vec_schema(conn)
    backend = get_backend(backend_name)
    qvec = backend.embed(query)
    rows = conn.execute(
        f"""
        SELECT v.embedding, e.id, e.kind, e.summary, s.agent, s.id AS session_id
        FROM events_vec v
        JOIN events e ON e.id = v.event_id
        JOIN sessions s ON s.id = e.session_id
        WHERE v.backend = ? AND v.dim = ? AND {_EMBEDDABLE}
        """,
        (backend.name, backend.dim),
    ).fetchall()
    scored = []
    for row in rows:
        vec = json.loads(row["embedding"])
        score = sum(a * b for a, b in zip(qvec, vec))
        scored.append((score, row))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [dict(row, score=round(score, 4)) for score, row in scored[:limit]]
