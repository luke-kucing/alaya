"""LanceDB store: upsert_note, delete_note_from_index, hybrid_search."""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

logger = logging.getLogger(__name__)

_TABLE_NAME = "notes"
# LanceDB raises OSError (disk/connection), ValueError (bad query),
# and pa.ArrowInvalid (schema mismatch). We catch these specifically
# so programming errors (TypeError, KeyError, etc.) still propagate.
_STORE_ERRORS = (OSError, ValueError, pa.ArrowInvalid)


# Bump to force existing indexes through one full reindex on next start.
# 2: chunks carry note_type (#178, #189).
_INDEX_FORMAT = 2
_FORMAT_MARKER = "index_format"


def _get_dim() -> int:
    from alaya.index.models import get_active_model
    return get_active_model().dimensions


def _sq(value: str) -> str:
    """Escape a string for safe interpolation into a LanceDB SQL filter expression.

    LanceDB does not support parameterized queries, so we centralise escaping here.
    Standard SQL single-quote doubling is the correct approach; this helper ensures
    it is applied consistently rather than inline at each callsite.
    """
    return value.replace("'", "''")


def _sq_like(value: str) -> str:
    """Escape a string for use inside a SQL LIKE pattern.

    Escapes single quotes (SQL string delimiter) and LIKE wildcards
    (% = any sequence, _ = any single character) so the value is matched
    literally rather than as a pattern.
    """
    escaped = value.replace("'", "''")
    escaped = escaped.replace("\\", "\\\\")
    escaped = escaped.replace("%", "\\%")
    escaped = escaped.replace("_", "\\_")
    return escaped


@dataclass
class VaultStore:
    """Thin wrapper around a LanceDB table for the vault index."""
    db_path: Path
    _db: Any = None
    _table: Any = None
    _init_lock: threading.Lock = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._init_lock = threading.Lock()
        self._needs_reindex: bool = False
        self._fts_ready: bool = False

    def _connect(self) -> Any:
        if self._db is None:
            import lancedb
            self._db = lancedb.connect(str(self.db_path))
        return self._db

    def _get_table(self) -> Any:
        if self._table is None:
            with self._init_lock:
                if self._table is None:
                    db = self._connect()
                    schema = pa.schema([
                        pa.field("path", pa.string()),
                        pa.field("title", pa.string()),
                        pa.field("directory", pa.string()),
                        pa.field("tags", pa.string()),  # comma-separated
                        pa.field("note_type", pa.string()),  # frontmatter `type`, "" when absent
                        pa.field("modified_date", pa.string()),
                        pa.field("chunk_index", pa.int32()),
                        pa.field("text", pa.string()),
                        pa.field("vector", pa.list_(pa.float32(), _get_dim())),
                        pa.field("embedding_model", pa.string()),
                    ])
                    try:
                        self._table = db.create_table(_TABLE_NAME, schema=schema, exist_ok=True)
                    except (pa.ArrowInvalid, OSError, ValueError):
                        # Schema mismatch (e.g. old schema, dimension change, LanceDB version upgrade).
                        # Drop and recreate so the table is always consistent with the current schema.
                        # A background reindex will repopulate it; search degrades to zk fallback meanwhile.
                        logger.warning(
                            "Schema mismatch on table %r — dropping and recreating. "
                            "Background reindex will repopulate the index.",
                            _TABLE_NAME,
                        )
                        db.drop_table(_TABLE_NAME)
                        self._table = db.create_table(_TABLE_NAME, schema=schema)
                        self._needs_reindex = True
                    self._check_format(self._table)
        return self._table

    def _check_format(self, table: Any) -> None:
        """Flag a one-time full reindex when existing rows predate _INDEX_FORMAT.

        Covers fixes that change what gets written into an unchanged schema
        (e.g. note_type being dropped before #178), which create_table can't see.
        """
        marker = Path(self.db_path) / _FORMAT_MARKER
        try:
            current = int(marker.read_text().strip())
        except (OSError, ValueError):
            current = 1
        if current >= _INDEX_FORMAT:
            return
        if not self._needs_reindex and table.count_rows() > 0:
            logger.warning(
                "Index format %d < %d: starting a one-time background reindex.", current, _INDEX_FORMAT
            )
            self._needs_reindex = True
        if not self._needs_reindex:
            self.mark_index_current()  # empty, nothing to reindex

    def mark_index_current(self) -> None:
        """Record that the index was fully written at _INDEX_FORMAT (call after a successful reindex)."""
        marker = Path(self.db_path) / _FORMAT_MARKER
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(_INDEX_FORMAT))

    def take_needs_reindex(self) -> bool:
        """Return and clear the needs_reindex flag. Thread-safe via _init_lock."""
        with self._init_lock:
            val = self._needs_reindex
            self._needs_reindex = False
        return val

    def last_write_time(self) -> float | None:
        """Wall-clock time of the index's last write, or None before the table exists.

        LanceDB adds a manifest under ``_versions`` on every write, so the directory mtime moves.
        """
        try:
            return (Path(self.db_path) / f"{_TABLE_NAME}.lance" / "_versions").stat().st_mtime
        except OSError:
            return None

    def count(self) -> int:
        try:
            return self._get_table().count_rows()
        except _STORE_ERRORS:
            return 0

    def ensure_fts_index(self) -> bool:
        """Create FTS index on the text column if not already done.

        Returns True if FTS is available for hybrid search.
        Safe to call repeatedly — only creates the index once.
        """
        if self._fts_ready:
            return True
        try:
            from lancedb.index import FTS

            table = self._get_table()
            if table.count_rows() == 0:
                return False
            table.create_index("text", config=FTS(), replace=True)
            self._fts_ready = True
            return True
        except _STORE_ERRORS as e:
            logger.debug("FTS index creation failed (will use vector-only): %s", e)
            return False


def get_index_model(store: VaultStore) -> str | None:
    """Return the embedding model name stored in the index, or None if index is empty/old schema."""
    try:
        table = store._get_table()
        if "embedding_model" not in {f.name for f in table.schema}:
            return None  # old schema, no model tracking
        rows = table.search().limit(1).to_list()
        if rows:
            return rows[0].get("embedding_model") or None
    except _STORE_ERRORS:
        pass
    return None


def upsert_note(
    path: str,
    chunks: list,
    embeddings: list[np.ndarray],
    store: VaultStore,
) -> None:
    """Replace all chunks for `path` with the new chunks + embeddings."""
    from alaya.index.models import get_active_model
    active_model = get_active_model().key

    table = store._get_table()

    try:
        table.delete(f"path = '{_sq(path)}'")
    except _STORE_ERRORS as e:
        logger.warning("Failed to delete existing chunks for %s before upsert: %s", path, e)

    if not chunks:
        return

    # Check if the table has the embedding_model column (absent on old schemas)
    columns = {f.name for f in table.schema}
    has_model_col = "embedding_model" in columns
    has_type_col = "note_type" in columns

    rows = []
    for chunk, embedding in zip(chunks, embeddings):
        row = {
            "path": chunk.path,
            "title": chunk.title,
            "directory": chunk.directory,
            "tags": "," + ",".join(chunk.tags) + "," if chunk.tags else "",
            "modified_date": chunk.modified_date,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "vector": embedding.tolist(),
        }
        if has_model_col:
            row["embedding_model"] = active_model
        if has_type_col:
            row["note_type"] = getattr(chunk, "note_type", "") or ""
        rows.append(row)

    table.add(rows)


def delete_note_from_index(path: str, store: VaultStore) -> None:
    """Remove all chunks for `path` from the index."""
    try:
        table = store._get_table()
        table.delete(f"path = '{_sq(path)}'")
    except _STORE_ERRORS as e:
        logger.warning("Failed to delete %s from index: %s", path, e)


def update_metadata(
    old_path: str,
    new_path: str,
    new_title: str | None,
    new_tags: list[str] | None,
    store: VaultStore,
) -> None:
    """Update path/title/tags on all chunks for old_path without re-embedding."""
    if old_path == new_path and new_title is None and new_tags is None:
        return

    new_directory = new_path.split("/")[0] if "/" in new_path else ""

    try:
        table = store._get_table()
        existing = table.search().where(f"path = '{_sq(old_path)}'").limit(10000).to_list()
        if not existing:
            return

        updated = []
        for row in existing:
            row = dict(row)
            row["path"] = new_path
            row["directory"] = new_directory
            if new_title is not None:
                row["title"] = new_title
            if new_tags is not None:
                row["tags"] = "," + ",".join(new_tags) + "," if new_tags else ""
            # remove LanceDB internal fields before re-inserting
            row.pop("_distance", None)
            updated.append(row)

        # When paths differ, add first to avoid data loss on failure.
        # When paths are equal, we must delete first since old and new
        # rows share the same path and can't be distinguished.
        if old_path != new_path:
            table.add(updated)
            table.delete(f"path = '{_sq(old_path)}'")
        else:
            table.delete(f"path = '{_sq(old_path)}'")
            table.add(updated)
    except _STORE_ERRORS as e:
        logger.warning("Failed to update metadata for %s: %s", old_path, e)


def _build_filter(
    directory: str | None,
    tags: list[str] | None,
    since: str | None,
    include_types: list[str] | None = None,
    exclude_types: list[str] | None = None,
) -> str | None:
    """Build a SQL WHERE clause from optional metadata filters."""
    filters = []
    if directory:
        filters.append(f"directory = '{_sq(directory)}'")
    if tags:
        for tag in tags:
            filters.append(f"tags LIKE '%,{_sq_like(tag)},%' ESCAPE '\\'")
    if since:
        filters.append(f"modified_date >= '{_sq(since)}'")
    if include_types:
        listed = ", ".join(f"'{_sq(t)}'" for t in include_types)
        filters.append(f"note_type IN ({listed})")
    if exclude_types:
        listed = ", ".join(f"'{_sq(t)}'" for t in exclude_types)
        # note_type is "" for untyped notes, never NULL, so IN-negation is total.
        filters.append(f"note_type NOT IN ({listed})")
    return " AND ".join(filters) if filters else None


def _dedup_by_path(results: list[dict], limit: int) -> list[dict]:
    """Keep the highest-scoring chunk per note path.

    Hybrid search returns ``_relevance_score`` while FTS returns ``_score``.
    Full floating-point precision is preserved through deduplication and sorting
    so tiny RRF score deltas aren't collapsed into ties or overwritten by worse chunks.
    """
    seen: dict[str, dict] = {}
    for row in results:
        raw_score = row.get("_relevance_score")
        if raw_score is None:
            raw_score = row.get("_score", 0.0)
        score = float(raw_score)
        path = row["path"]
        if path not in seen or score > seen[path]["score"]:
            seen[path] = {
                "path": path,
                "title": row["title"],
                "directory": row["directory"],
                "score": score,
                "text": row["text"],
            }
    output = sorted(seen.values(), key=lambda r: r["score"], reverse=True)
    return output[:limit]


def _dedup_by_path_vector(results: list[dict], limit: int) -> list[dict]:
    """Keep the highest-scoring chunk per note path (cosine similarity = 1 - cosine distance)."""
    seen: dict[str, dict] = {}
    for row in results:
        distance = float(row.get("_distance", 1.0))
        score = max(0.0, 1.0 - distance)
        path = row["path"]
        if path not in seen or score > seen[path]["score"]:
            seen[path] = {
                "path": path,
                "title": row["title"],
                "directory": row["directory"],
                "score": score,
                "text": row["text"],
            }
    output = sorted(seen.values(), key=lambda r: r["score"], reverse=True)
    return output[:limit]


def _resolve_hybrid_weight(vector_weight: float | None) -> float | None:
    """Resolve optional LinearCombinationReranker vector weight from arg or ALAYA_HYBRID_WEIGHT."""
    if vector_weight is not None:
        return vector_weight
    raw = os.environ.get("ALAYA_HYBRID_WEIGHT", "").strip()
    if not raw:
        return None
    try:
        w = float(raw)
        if 0.0 <= w <= 1.0:
            return w
    except ValueError:
        pass
    logger.warning("Ignoring invalid ALAYA_HYBRID_WEIGHT=%r (expected float in 0..1)", raw)
    return None


def hybrid_search(
    query: str,
    query_embedding: np.ndarray,
    store: VaultStore,
    directory: str | None = None,
    tags: list[str] | None = None,
    since: str | None = None,
    limit: int = 10,
    rerank: bool = False,
    include_types: list[str] | None = None,
    exclude_types: list[str] | None = None,
    vector_weight: float | None = None,
) -> list[dict]:
    """Search using LanceDB native hybrid search (vector + BM25 FTS).

    Uses RRF by default, or LinearCombinationReranker when *vector_weight* (or
    ``ALAYA_HYBRID_WEIGHT``) is provided. Falls back to vector-only search if
    the FTS index is not available. When rerank=True, applies a cross-encoder
    reranker on the top candidates for higher precision (adds latency).
    Returns list of {path, title, directory, score, text}.
    """
    if store.count() == 0:
        return []

    where = _build_filter(directory, tags, since, include_types, exclude_types)
    # When reranking, fetch more candidates so the cross-encoder has a larger pool
    candidate_limit = limit * 8 if rerank else limit * 4

    # Try native hybrid search (vector + FTS)
    results: list[dict] = []
    if store.ensure_fts_index():
        try:
            raw = _hybrid_search_native(
                query, query_embedding, store, where, candidate_limit,
                vector_weight=_resolve_hybrid_weight(vector_weight),
            )
            results = _dedup_by_path(raw, candidate_limit)
        except _STORE_ERRORS as e:
            logger.debug("Native hybrid search failed, falling back to vector-only: %s", e)

    # Fallback: vector-only search
    if not results:
        try:
            results = _vector_search(query_embedding, store, where, candidate_limit, candidate_limit)
        except _STORE_ERRORS as e:
            logger.warning("hybrid_search failed for query %r: %s", query, e)
            return []

    # Optional cross-encoder reranking for higher precision
    if rerank and results:
        results = _cross_encoder_rerank(query, results, limit)
    else:
        results = results[:limit]

    return results


def _hybrid_search_native(
    query: str,
    query_embedding: np.ndarray,
    store: VaultStore,
    where: str | None,
    fetch_limit: int,
    vector_weight: float | None = None,
) -> list[dict]:
    """Run LanceDB native hybrid search: vector + FTS combined via RRF or linear combination."""
    from lancedb.rerankers import LinearCombinationReranker, RRFReranker

    reranker = (
        LinearCombinationReranker(weight=vector_weight)
        if vector_weight is not None
        else RRFReranker()
    )
    table = store._get_table()
    q = (
        # query text goes through .text(): lancedb rejects it in search() alongside .vector()/.text()
        table.search(query_type="hybrid", vector_column_name="vector")
        .vector(query_embedding.tolist())
        .text(query)
        .distance_type("cosine")
        .rerank(reranker)
        .limit(fetch_limit)
    )
    if where:
        q = q.where(where)
    return q.to_list()


def _vector_search(
    query_embedding: np.ndarray,
    store: VaultStore,
    where: str | None,
    fetch_limit: int,
    limit: int,
) -> list[dict]:
    """Vector-only ANN search using cosine distance so 1 - distance == cosine similarity."""
    table = store._get_table()
    q = (
        table.search(query_embedding.tolist(), vector_column_name="vector")
        .metric("cosine")
        .limit(fetch_limit)
    )
    if where:
        q = q.where(where)
    results = q.to_list()
    return _dedup_by_path_vector(results, limit)


def vector_search(query_embedding: np.ndarray, store: VaultStore, limit: int = 10) -> list[dict]:
    """Nearest notes by embedding alone. Scores are similarities (1 - distance), so callers
    can threshold them; hybrid scores are RRF ranks and can't be."""
    if store.count() == 0:
        return []
    return _vector_search(query_embedding, store, None, limit * 4, limit)


def keyword_search(
    query: str,
    store: VaultStore,
    directory: str | None = None,
    tags: list[str] | None = None,
    since: str | None = None,
    limit: int = 10,
    include_types: list[str] | None = None,
    exclude_types: list[str] | None = None,
) -> list[dict]:
    """FTS-only search using BM25. Best for short exact-term queries.

    Returns list of {path, title, directory, score, text}.
    """
    if store.count() == 0 or not store.ensure_fts_index():
        return []

    where = _build_filter(directory, tags, since, include_types, exclude_types)
    try:
        table = store._get_table()
        q = table.search(query, query_type="fts").limit(limit * 4)
        if where:
            q = q.where(where)
        results = q.to_list()
        return _dedup_by_path(results, limit)
    except _STORE_ERRORS as e:
        logger.debug("keyword_search failed: %s", e)
        return []


DEFAULT_RERANKER_MODEL = "jinaai/jina-reranker-v1-turbo-en"

_reranker_lock = threading.Lock()
_reranker_instance: Any = None
_reranker_model_name: str | None = None


class _FastembedCrossEncoder:
    """Adapter giving fastembed's ONNX TextCrossEncoder the same .predict(pairs) API."""

    def __init__(self, model_name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name)

    def predict(self, pairs: list[list[str]]) -> list[float]:
        return list(self._model.rerank_pairs([(q, d) for q, d in pairs]))


def _fastembed_reranker_models() -> set[str]:
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return {m["model"] for m in TextCrossEncoder.list_supported_models()}
    except Exception:
        return set()


def _get_cross_encoder() -> Any:
    """Lazy-load the cross-encoder model (singleton, keyed by ALAYA_RERANKER_MODEL).

    Uses fastembed ONNX cross-encoders (default: jina-reranker-v1-turbo-en, 8K
    context, no PyTorch required) when supported, and falls back to
    sentence_transformers.CrossEncoder for HuggingFace models outside fastembed.
    """
    global _reranker_instance, _reranker_model_name
    model_name = os.environ.get("ALAYA_RERANKER_MODEL", DEFAULT_RERANKER_MODEL).strip() or DEFAULT_RERANKER_MODEL
    if _reranker_instance is not None and _reranker_model_name == model_name:
        return _reranker_instance
    with _reranker_lock:
        if _reranker_instance is None or _reranker_model_name != model_name:
            if model_name in _fastembed_reranker_models():
                logger.info("Loading ONNX cross-encoder via fastembed: %s", model_name)
                _reranker_instance = _FastembedCrossEncoder(model_name)
            else:
                from sentence_transformers import CrossEncoder

                logger.info("Loading cross-encoder via sentence-transformers: %s", model_name)
                _reranker_instance = CrossEncoder(model_name)
            _reranker_model_name = model_name
    return _reranker_instance


def reset_reranker() -> None:
    """Clear the cached cross-encoder. Intended for use in tests only."""
    global _reranker_instance, _reranker_model_name
    with _reranker_lock:
        _reranker_instance = None
        _reranker_model_name = None


def _cross_encoder_rerank(query: str, results: list[dict], limit: int) -> list[dict]:
    """Rerank results using a cross-encoder for higher precision."""
    try:
        model = _get_cross_encoder()
        pairs = [[query, r["text"]] for r in results]
        # Cross-encoders return raw logits; sort by raw logit BEFORE applying sigmoid /
        # rounding so deeply negative logits (< -7.6) keep their exact relative order.
        logits = np.asarray(model.predict(pairs), dtype=float)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))
        order = np.argsort(-logits, kind="stable")
        ranked = []
        for idx in order[:limit]:
            item = dict(results[int(idx)])
            item["score"] = round(float(probs[int(idx)]), 3)
            item["_logit"] = float(logits[int(idx)])
            ranked.append(item)
        return ranked
    except Exception as e:
        logger.warning("Cross-encoder reranking failed, returning RRF results: %s", e)
        return results[:limit]


_store_cache: dict[Path, VaultStore] = {}
_store_lock = threading.Lock()


def get_store(vault: Path, data_dir: Path | None = None) -> VaultStore:
    """Return the VaultStore for a given vault root, creating it once per process.

    data_dir overrides the default vectors path. When None, falls back to
    .zk/vectors for backward compatibility.

    Uses double-checked locking so the common path (cache hit) avoids lock
    overhead while concurrent first-time calls still produce exactly one instance.
    """
    resolved = vault.resolve()
    if resolved in _store_cache:
        return _store_cache[resolved]
    with _store_lock:
        if resolved not in _store_cache:
            vectors_path = data_dir if data_dir else resolved / ".zk" / "vectors"
            _store_cache[resolved] = VaultStore(db_path=vectors_path)
        return _store_cache[resolved]


def reset_store() -> None:
    """Clear the store cache (and search availability cache). Intended for use in tests only."""
    with _store_lock:
        _store_cache.clear()
    try:
        from alaya.tools.search import _reset_hybrid_available_cache

        _reset_hybrid_available_cache()
    except Exception:
        pass
