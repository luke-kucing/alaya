"""Optional embedded learned-sparse retrieval (miniCOIL / SPLADE / OpenSearch neural sparse).

Activated opt-in via ``ALAYA_SPARSE_MODEL`` (e.g. ``minicoil``, ``splade``,
``opensearch-v3``, or any fastembed ``SparseTextEmbedding`` model id).

Stores inverted postings in a lightweight embedded SQLite file alongside the
vector index so even LanceDB vaults get tri-modal retrieval (dense + BM25 +
learned sparse) with zero external server.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SPARSE_MODEL_ALIASES: dict[str, str] = {
    "minicoil": "Qdrant/minicoil-v1",
    "splade": "prithivida/Splade_PP_en_v1",
    "opensearch-v3": "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte",
    "bm42": "Qdrant/bm42-all-minilm-l6-v2-attentions",
}


def resolve_sparse_model(model_name: str | None = None) -> str | None:
    """Return canonical sparse model id when enabled, or None when disabled."""
    raw = (
        model_name
        if model_name is not None
        else os.environ.get("ALAYA_SPARSE_MODEL", "")
    ).strip()
    if not raw or raw.lower() in {"off", "none", "false", "0"}:
        return None
    return SPARSE_MODEL_ALIASES.get(raw.lower(), raw)


class FastembedSparseEncoder:
    """ONNX learned-sparse encoder via fastembed ``SparseTextEmbedding``."""

    def __init__(self, model_name: str) -> None:
        from fastembed import SparseTextEmbedding

        self.model_name = model_name
        self._model = SparseTextEmbedding(model_name)

    def encode_documents(self, texts: list[str]) -> list[dict[int, float]]:
        if not texts:
            return []
        out: list[dict[int, float]] = []
        for vec in self._model.embed(texts):
            out.append({int(i): float(w) for i, w in zip(vec.indices, vec.values) if float(w) > 0.0})
        return out

    def encode_query(self, query: str) -> dict[int, float]:
        vec = next(iter(self._model.query_embed(query)))
        return {int(i): float(w) for i, w in zip(vec.indices, vec.values) if float(w) > 0.0}


_encoder_lock = threading.Lock()
_encoder_instance: FastembedSparseEncoder | None = None
_encoder_name: str | None = None


def get_sparse_encoder(model_name: str | None = None) -> FastembedSparseEncoder | None:
    """Return active learned-sparse encoder, or None when ``ALAYA_SPARSE_MODEL`` is unset."""
    global _encoder_instance, _encoder_name
    resolved = resolve_sparse_model(model_name)
    if resolved is None:
        return None
    if _encoder_instance is not None and _encoder_name == resolved:
        return _encoder_instance
    with _encoder_lock:
        if _encoder_instance is None or _encoder_name != resolved:
            logger.info("Loading ONNX sparse encoder via fastembed: %s", resolved)
            _encoder_instance = FastembedSparseEncoder(resolved)
            _encoder_name = resolved
    return _encoder_instance


def reset_sparse_encoder() -> None:
    """Clear the cached sparse encoder singleton. Intended for tests."""
    global _encoder_instance, _encoder_name
    with _encoder_lock:
        _encoder_instance = None
        _encoder_name = None


class SparseIndex:
    """Embedded SQLite inverted index for learned-sparse dot-product retrieval."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        if not self._initialized:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sparse_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    directory TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    modified_date TEXT NOT NULL,
                    note_type TEXT NOT NULL,
                    text TEXT NOT NULL,
                    UNIQUE(path, chunk_index)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sparse_postings (
                    term_id INTEGER NOT NULL,
                    chunk_id INTEGER NOT NULL,
                    weight REAL NOT NULL,
                    PRIMARY KEY (term_id, chunk_id)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sparse_chunk_id ON sparse_postings(chunk_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sparse_path ON sparse_chunks(path)")
            conn.commit()
            self._initialized = True
        return conn

    def upsert_note(self, path: str, chunks: list[Any], sparse_vectors: list[dict[int, float]]) -> None:
        with self._lock:
            conn = self._connect()
            try:
                self._delete_path_locked(conn, path)
                for chunk, vec in zip(chunks, sparse_vectors):
                    cur = conn.execute(
                        """
                        INSERT INTO sparse_chunks
                        (path, chunk_index, title, directory, tags, modified_date, note_type, text)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.path,
                            int(chunk.chunk_index),
                            chunk.title,
                            chunk.directory,
                            ",".join(chunk.tags),
                            chunk.modified_date,
                            getattr(chunk, "note_type", ""),
                            chunk.text,
                        ),
                    )
                    chunk_id = cur.lastrowid
                    if vec:
                        conn.executemany(
                            "INSERT INTO sparse_postings (term_id, chunk_id, weight) VALUES (?, ?, ?)",
                            [(int(tid), chunk_id, float(w)) for tid, w in vec.items()],
                        )
                conn.commit()
            finally:
                conn.close()

    def _delete_path_locked(self, conn: sqlite3.Connection, path: str) -> None:
        rows = conn.execute("SELECT id FROM sparse_chunks WHERE path = ?", (path,)).fetchall()
        if rows:
            ids = [(r[0],) for r in rows]
            conn.executemany("DELETE FROM sparse_postings WHERE chunk_id = ?", ids)
            conn.execute("DELETE FROM sparse_chunks WHERE path = ?", (path,))

    def clear(self) -> None:
        """Drop every posting, e.g. when the sparse model changes (#284)."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM sparse_postings")
                conn.execute("DELETE FROM sparse_chunks")
                conn.commit()
            finally:
                conn.close()

    def delete_note(self, path: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                self._delete_path_locked(conn, path)
                conn.commit()
            finally:
                conn.close()

    def search(
        self,
        query_vec: dict[int, float],
        *,
        directory: str | None = None,
        tags: list[str] | None = None,
        since: str | None = None,
        include_types: list[str] | None = None,
        exclude_types: list[str] | None = None,
        limit: int = 80,
    ) -> list[dict]:
        """Return top chunks ranked by exact sparse inner product."""
        if not query_vec:
            return []
        with self._lock:
            conn = self._connect()
            try:
                term_ids = [int(t) for t in query_vec.keys()]
                postings = conn.execute(
                    "SELECT term_id, chunk_id, weight FROM sparse_postings "
                    "WHERE term_id IN (SELECT value FROM json_each(?))",
                    (json.dumps(term_ids),),
                ).fetchall()
                if not postings:
                    return []

                scores: dict[int, float] = {}
                for term_id, chunk_id, doc_w in postings:
                    scores[chunk_id] = scores.get(chunk_id, 0.0) + query_vec[term_id] * doc_w

                ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)[: max(limit * 3, 120)]
                rows = conn.execute(
                    "SELECT id, path, chunk_index, title, directory, tags, modified_date, note_type, text "
                    "FROM sparse_chunks WHERE id IN (SELECT value FROM json_each(?))",
                    (json.dumps(ranked_ids),),
                ).fetchall()
            finally:
                conn.close()

        by_id = {r[0]: r for r in rows}
        out: list[dict] = []
        for cid in ranked_ids:
            row = by_id.get(cid)
            if row is None:
                continue
            _, path, chunk_index, title, row_dir, row_tags, mod_date, note_type, text = row
            if directory and not path.startswith(directory.strip("/") + "/"):
                continue
            if since and mod_date < since:
                continue
            if tags:
                tag_set = set(row_tags.split(",")) if row_tags else set()
                if not all(t in tag_set for t in tags):
                    continue
            if include_types and note_type not in include_types:
                continue
            if exclude_types and note_type in exclude_types:
                continue
            out.append({
                "path": path,
                "title": title,
                "directory": row_dir,
                "chunk_index": int(chunk_index),
                "_score": scores[cid],
                "score": scores[cid],
                "text": text,
            })
            if len(out) >= limit:
                break
        return out


def fuse_rrf(
    primary: list[dict],
    secondary: list[dict],
    *,
    k: int = 60,
    secondary_weight: float = 0.5,
) -> list[dict]:
    """Reciprocal Rank Fusion over ``(path, chunk_index)`` preserving rich chunk metadata."""
    scores: dict[tuple[str, int], float] = {}
    items: dict[tuple[str, int], dict] = {}
    for rank, hit in enumerate(primary):
        key = (hit["path"], int(hit.get("chunk_index", 0)))
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        items.setdefault(key, hit)
    for rank, hit in enumerate(secondary):
        key = (hit["path"], int(hit.get("chunk_index", 0)))
        scores[key] = scores.get(key, 0.0) + secondary_weight / (k + rank + 1)
        items.setdefault(key, hit)

    merged: list[dict] = []
    for key, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        entry = dict(items[key])
        entry["_relevance_score"] = score
        entry["score"] = score
        merged.append(entry)
    return merged
