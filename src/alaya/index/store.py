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

from alaya.tools._locks import get_path_lock

logger = logging.getLogger(__name__)

_TABLE_NAME = "notes"
# LanceDB raises OSError (disk/connection), ValueError (bad query),
# and pa.ArrowInvalid (schema mismatch). We catch these specifically
# so programming errors (TypeError, KeyError, etc.) still propagate.
_STORE_ERRORS = (OSError, ValueError, pa.ArrowInvalid)
# Note writes between compactions. LanceDB leaves one fragment per write and every query scans
# them all, so an uncompacted 5k-note index answered in 187 ms instead of 34 ms (#387).
_COMPACT_EVERY = 100


# Bump to force existing indexes through one full reindex on next start.
# 2: chunks carry note_type (#178, #189).
# 3: late-chunked vectors were all the doc mean; Qwen3 late chunking off (#281).
_INDEX_FORMAT = 3
_FORMAT_MARKER = "index_format"
_SPARSE_MARKER = "sparse_model"  # sparse model the postings in sparse.db were built with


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
        self._writes_since_compact = 0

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
                    self._check_sparse_model(self._table)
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

    def _check_sparse_model(self, table: Any) -> None:
        """Rebuild sparse postings once when the sparse model is turned on or changed (#284).

        Postings from another model (or none, for notes indexed while sparse was off)
        would skew the fused ranking, so clear them and backfill with a full reindex.
        """
        from alaya.index.sparse import resolve_sparse_model

        marker = Path(self.db_path) / _SPARSE_MARKER
        try:
            stored = marker.read_text().strip()
        except OSError:
            stored = ""
        current = resolve_sparse_model() or ""
        if current == stored:
            return
        if not current:
            # off: postings stop being updated, so turning it back on must rebuild
            self._write_sparse_marker("")
            return
        self.sparse_index.clear()
        if not self._needs_reindex and table.count_rows() > 0:
            logger.warning("Sparse model changed (%r -> %r): starting a one-time background reindex.", stored, current)
            self._needs_reindex = True
        if not self._needs_reindex:
            self._write_sparse_marker(current)  # empty index, nothing to backfill

    def _write_sparse_marker(self, model: str) -> None:
        marker = Path(self.db_path) / _SPARSE_MARKER
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(model)

    def mark_index_current(self) -> None:
        """Record that the index was fully written at _INDEX_FORMAT (call after a successful reindex)."""
        from alaya.index.sparse import resolve_sparse_model

        marker = Path(self.db_path) / _FORMAT_MARKER
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(_INDEX_FORMAT))
        self._write_sparse_marker(resolve_sparse_model() or "")

    def note_written(self) -> None:
        """Count one note write; compact every ``_COMPACT_EVERY`` writes."""
        with self._init_lock:
            self._writes_since_compact += 1
            due = self._writes_since_compact >= _COMPACT_EVERY
        if due:
            self.compact()

    def compact(self) -> None:
        """Merge write fragments and refresh indexes (#387). Old versions go after LanceDB's default retention."""
        try:
            with get_path_lock(Path(self.db_path) / "upsert.lock"):
                self._get_table().optimize()
            with self._init_lock:
                self._writes_since_compact = 0
        except _STORE_ERRORS as e:
            logger.warning("Index compaction failed (search stays correct, just slower): %s", e)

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
            # Same lock as upserts and compaction: a concurrent write, optimize or second
            # create_index makes LanceDB raise a commit conflict that fails the search (#418).
            with get_path_lock(Path(self.db_path) / "upsert.lock"):
                if not self._fts_ready:
                    table.create_index("text", config=FTS(), replace=True)
                    self._fts_ready = True
            return True
        except _STORE_ERRORS as e:
            logger.debug("FTS index creation failed (will use vector-only): %s", e)
            return False

    @property
    def sparse_index(self):
        """Lazy embedded SQLite inverted index for optional learned-sparse retrieval."""
        if not hasattr(self, "_sparse_index") or self._sparse_index is None:
            from alaya.index.sparse import SparseIndex

            self._sparse_index = SparseIndex(self.db_path.parent / "sparse.db")
        return self._sparse_index

    @property
    def late_vector_cache(self):
        """Lazy embedded SQLite float16 token-matrix cache for LateOn / ColBERT rerankers."""
        if not hasattr(self, "_late_vector_cache") or self._late_vector_cache is None:
            from alaya.index.reranker import LateVectorCache

            self._late_vector_cache = LateVectorCache(self.db_path.parent / "late_vectors.db")
        return self._late_vector_cache

    # --- VectorStore protocol methods (delegate to module functions) ---

    def upsert_note(self, path: str, chunks: list, embeddings: list[np.ndarray]) -> None:
        upsert_note(path, chunks, embeddings, self)

    def delete_note(self, path: str) -> None:
        delete_note_from_index(path, self)

    def hybrid_search(
        self,
        query: str,
        query_embedding: np.ndarray,
        *,
        directory: str | None = None,
        tags: list[str] | None = None,
        since: str | None = None,
        limit: int = 10,
        rerank: bool = False,
        include_types: list[str] | None = None,
        exclude_types: list[str] | None = None,
        vector_weight: float | str | None = None,
        max_chunks_per_note: int = 1,
    ) -> list[dict]:
        return hybrid_search(
            query,
            query_embedding,
            self,
            directory=directory,
            tags=tags,
            since=since,
            limit=limit,
            rerank=rerank,
            include_types=include_types,
            exclude_types=exclude_types,
            vector_weight=vector_weight,
            max_chunks_per_note=max_chunks_per_note,
        )

    def vector_search(self, query_embedding: np.ndarray, limit: int = 10) -> list[dict]:
        return vector_search(query_embedding, self, limit=limit)

    def keyword_search(
        self,
        query: str,
        *,
        directory: str | None = None,
        tags: list[str] | None = None,
        since: str | None = None,
        limit: int = 10,
        include_types: list[str] | None = None,
        exclude_types: list[str] | None = None,
        max_chunks_per_note: int = 1,
    ) -> list[dict]:
        return keyword_search(
            query,
            self,
            directory=directory,
            tags=tags,
            since=since,
            limit=limit,
            include_types=include_types,
            exclude_types=exclude_types,
            max_chunks_per_note=max_chunks_per_note,
        )

    def get_indexed_paths(self) -> set[str]:
        """Return all distinct note paths currently stored in the LanceDB table."""
        try:
            table = self._get_table()
            if table.count_rows() == 0:
                return set()
            return set(table.to_arrow().column("path").to_pylist())
        except _STORE_ERRORS:
            return set()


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
    if not isinstance(store, VaultStore):
        store.upsert_note(path, chunks, embeddings)
        return

    from alaya.index.models import get_active_model
    from alaya.index.reranker import LateInteractionReranker, is_late_interaction_active
    from alaya.index.sparse import get_sparse_encoder

    active_model = get_active_model().key

    # One cross-process lock per store, so stdio server processes sharing a vault
    # can't interleave delete+add (A.delete, B.delete, A.add, B.add) into duplicates.
    # get_path_lock keeps its lockfile in the OS temp dir, so nothing lands in the vault.
    with get_path_lock(Path(store.db_path) / "upsert.lock"):
        table = store._get_table()

        try:
            table.delete(f"path = '{_sq(path)}'")
        except _STORE_ERRORS as e:
            logger.warning("Failed to delete existing chunks for %s before upsert: %s", path, e)

        sparse_encoder = get_sparse_encoder()
        if not chunks:
            if sparse_encoder is not None:
                store.sparse_index.delete_note(path)
            store.note_written()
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
        store.note_written()

        if sparse_encoder is not None:
            try:
                sparse_vecs = sparse_encoder.encode_documents([c.text for c in chunks])
                store.sparse_index.upsert_note(path, chunks, sparse_vecs)
            except Exception as e:
                logger.warning("Failed to update sparse index for %s: %s", path, e)

        if is_late_interaction_active():
            try:
                reranker = _get_cross_encoder()
                if isinstance(reranker, LateInteractionReranker):
                    reranker.set_cache(store.late_vector_cache)
                    reranker.precompute_documents([c.text for c in chunks])
            except Exception as e:
                logger.warning("Failed to precompute late-interaction vectors for %s: %s", path, e)


def delete_note_from_index(path: str, store: VaultStore) -> None:
    """Remove all chunks for `path` from the index."""
    if not isinstance(store, VaultStore):
        store.delete_note(path)
        return
    try:
        table = store._get_table()
        table.delete(f"path = '{_sq(path)}'")
        store.note_written()
    except _STORE_ERRORS as e:
        logger.warning("Failed to delete %s from index: %s", path, e)
    from alaya.index.sparse import resolve_sparse_model

    if resolve_sparse_model() is not None:
        try:
            store.sparse_index.delete_note(path)
        except Exception as e:
            logger.debug("Failed to delete %s from sparse index: %s", path, e)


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
        store.note_written()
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
        # path prefix, not the `directory` column: that holds only the top-level folder (#413)
        filters.append(f"path LIKE '{_sq_like(directory.strip('/'))}/%' ESCAPE '\\'")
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


_DEFAULT_RANK_PENALTY = 3
# Tuned on LongMemEval linear-combination scores (#365). Scores are non-negative, so the decay
# needs no rescaling, but RRF's compressed scores make 0.8 act harsher: siblings rank later there.
_SIBLING_DECAY = 0.8


def _select_chunks_by_path(
    scored_rows: list[tuple[float, dict]],
    limit: int,
    max_chunks_per_note: int = 1,
    sibling_decay: float = _SIBLING_DECAY,
) -> list[dict]:
    """Keep up to *max_chunks_per_note* highest-scoring chunks per note path.

    Full floating-point precision is preserved through deduplication and sorting.
    When *max_chunks_per_note* > 1, a note's 2nd, 3rd... chunk ranks by its score
    times ``sibling_decay ** occ`` (``occ`` = 0-based occurrence within its note),
    so a strong sibling still beats a weak distinct note while a note's first chunk
    keeps its place: a fixed rank penalty instead pushed 0.8-scoring evidence behind
    0.2-scoring strangers and out of ``memory_recall``'s budget (#365).
    Each returned dict preserves its true raw ``score``.
    """
    per_note = max(1, max_chunks_per_note)
    by_path: dict[str, dict[int, tuple[float, dict]]] = {}
    for score, row in scored_rows:
        path = row["path"]
        chunk_idx = int(row.get("chunk_index", 0))
        bucket = by_path.setdefault(path, {})
        if chunk_idx not in bucket or score > bucket[chunk_idx][0]:
            bucket[chunk_idx] = (score, row)

    unique_chunks = [
        (score, path, chunk_idx, row)
        for path, chunk_map in by_path.items()
        for chunk_idx, (score, row) in chunk_map.items()
    ]
    unique_chunks.sort(key=lambda item: item[0], reverse=True)

    seen_per_path: dict[str, int] = {}
    picked: list[tuple[float, float, dict]] = []
    for score, path, chunk_idx, row in unique_chunks:
        occ = seen_per_path.get(path, 0)
        if occ >= per_note:
            continue
        seen_per_path[path] = occ + 1
        picked.append((score * sibling_decay ** occ, score, {
            "path": path,
            "title": row["title"],
            "directory": row["directory"],
            "score": score,
            "chunk_index": chunk_idx,
            "text": row["text"],
        }))
    picked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in picked[:limit]]


def _dedup_by_path(
    results: list[dict],
    limit: int,
    max_chunks_per_note: int = 1,
) -> list[dict]:
    """Keep up to *max_chunks_per_note* highest-scoring chunks per note path.

    Hybrid search returns ``_relevance_score`` while FTS returns ``_score``.
    """
    scored = []
    for row in results:
        raw_score = row.get("_relevance_score")
        if raw_score is None:
            raw_score = row.get("_score", 0.0)
        scored.append((float(raw_score), row))
    return _select_chunks_by_path(scored, limit, max_chunks_per_note)


def _dedup_by_path_vector(
    results: list[dict],
    limit: int,
    max_chunks_per_note: int = 1,
) -> list[dict]:
    """Keep up to *max_chunks_per_note* highest-scoring chunks per note path (cosine similarity)."""
    scored = [
        (max(0.0, 1.0 - float(row.get("_distance", 1.0))), row)
        for row in results
    ]
    return _select_chunks_by_path(scored, limit, max_chunks_per_note)


def _resolve_hybrid_weight(vector_weight: float | str | None) -> float | None:
    """Resolve LinearCombinationReranker vector weight from arg, env, or model default.

    Pass ``"rrf"`` (or set ``ALAYA_HYBRID_WEIGHT=rrf``) to force RRF even on models
    whose registry entry sets ``default_hybrid_weight``.
    """
    if isinstance(vector_weight, str):
        if vector_weight.strip().lower() == "rrf":
            return None
        try:
            w = float(vector_weight)
            if 0.0 <= w <= 1.0:
                return w
        except ValueError:
            pass
    elif vector_weight is not None:
        return vector_weight

    raw = os.environ.get("ALAYA_HYBRID_WEIGHT", "").strip()
    if raw:
        if raw.lower() == "rrf":
            return None
        try:
            w = float(raw)
            if 0.0 <= w <= 1.0:
                return w
        except ValueError:
            pass
        logger.warning("Ignoring invalid ALAYA_HYBRID_WEIGHT=%r (expected float in 0..1 or 'rrf')", raw)

    from alaya.index.models import get_active_model

    return get_active_model().default_hybrid_weight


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
    vector_weight: float | str | None = None,
    max_chunks_per_note: int = 1,
) -> list[dict]:
    """Search using LanceDB native hybrid search (vector + BM25 FTS).

    Uses RRF by default, or LinearCombinationReranker when *vector_weight*,
    ``ALAYA_HYBRID_WEIGHT``, or the active model's ``default_hybrid_weight`` is set.
    Falls back to vector-only search if the FTS index is not available.
    When rerank=True, applies a cross-encoder reranker on the top candidates
    for higher precision (adds latency).
    Returns list of {path, title, directory, score, chunk_index, text}.
    """
    if not isinstance(store, VaultStore):
        return store.hybrid_search(
            query,
            query_embedding,
            directory=directory,
            tags=tags,
            since=since,
            limit=limit,
            rerank=rerank,
            include_types=include_types,
            exclude_types=exclude_types,
            vector_weight=vector_weight,
            max_chunks_per_note=max_chunks_per_note,
        )

    if store.count() == 0:
        return []

    where = _build_filter(directory, tags, since, include_types, exclude_types)
    # When reranking, cap the cross-encoder input pool so multi-chunk recall
    # (e.g. limit=60) stays fast instead of scoring the whole vault.
    if rerank:
        rerank_pool = min(max(limit, 40), 60)
        candidate_limit = max(rerank_pool * 2, 120)
        dedup_limit = rerank_pool
    else:
        candidate_limit = max(limit * 4, 80)
        dedup_limit = candidate_limit

    # Optional learned-sparse fusion (tri-modal: dense + BM25 + miniCOIL/SPLADE)
    from alaya.index.sparse import fuse_rrf, get_sparse_encoder

    sparse_encoder = get_sparse_encoder()
    sparse_hits: list[dict] = []
    if sparse_encoder is not None and query.strip():
        try:
            q_sparse = sparse_encoder.encode_query(query)
            sparse_hits = store.sparse_index.search(
                q_sparse,
                directory=directory,
                tags=tags,
                since=since,
                include_types=include_types,
                exclude_types=exclude_types,
                limit=candidate_limit,
            )
        except Exception as e:
            logger.debug("Sparse search skipped: %s", e)

    # Try native hybrid search (vector + FTS)
    results: list[dict] = []
    if store.ensure_fts_index():
        try:
            raw = _hybrid_search_native(
                query, query_embedding, store, where, candidate_limit,
                vector_weight=_resolve_hybrid_weight(vector_weight),
            )
            if sparse_hits:
                raw = fuse_rrf(raw, sparse_hits)
            results = _dedup_by_path(raw, dedup_limit, max_chunks_per_note=max_chunks_per_note)
        except _STORE_ERRORS as e:
            logger.debug("Native hybrid search failed, falling back to vector-only: %s", e)

    # Fallback: vector-only search
    if not results:
        try:
            results = _vector_search(
                query_embedding, store, where, candidate_limit, dedup_limit,
                max_chunks_per_note=max_chunks_per_note,
            )
            if sparse_hits and results:
                fused = fuse_rrf(results, sparse_hits)
                results = _dedup_by_path(fused, dedup_limit, max_chunks_per_note=max_chunks_per_note)
        except _STORE_ERRORS as e:
            logger.warning("hybrid_search failed for query %r: %s", query, e)
            return []

    # Optional cross-encoder reranking for higher precision
    if rerank and results:
        results = _cross_encoder_rerank(
            query, results, limit, max_chunks_per_note=max_chunks_per_note, store=store,
        )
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

    if vector_weight is not None:
        class _SafeLinearCombinationReranker(LinearCombinationReranker):
            """Preserve FTS boost when min==max (e.g. a single exact keyword hit).

            LanceDB's min-max score normalizer collapses equal FTS scores to 0.0,
            which ties an exact single-document BM25 match with non-matching docs
            (missing FTS fill = 1 - 1.0 = 0.0). Restoring all-zero non-empty FTS
            scores to 1.0 preserves the keyword boost for unique exact terms.
            """

            def rerank_hybrid(self, query: str, vector_results: pa.Table, fts_results: pa.Table):
                if len(fts_results) > 0 and "_score" in fts_results.column_names:
                    scores = fts_results["_score"].to_pylist()
                    if scores and all(s == 0.0 for s in scores):
                        idx = fts_results.column_names.index("_score")
                        fts_results = fts_results.set_column(
                            idx,
                            "_score",
                            pa.array([1.0] * len(fts_results), type=pa.float32()),
                        )
                return super().rerank_hybrid(query, vector_results, fts_results)

        reranker = _SafeLinearCombinationReranker(weight=vector_weight)
    else:
        reranker = RRFReranker()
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
    max_chunks_per_note: int = 1,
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
    return _dedup_by_path_vector(results, limit, max_chunks_per_note=max_chunks_per_note)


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
    max_chunks_per_note: int = 1,
) -> list[dict]:
    """FTS-only search using BM25. Best for short exact-term queries.

    Returns list of {path, title, directory, score, chunk_index, text}.
    """
    if store.count() == 0 or not store.ensure_fts_index():
        return []

    where = _build_filter(directory, tags, since, include_types, exclude_types)
    try:
        table = store._get_table()
        q = table.search(query, query_type="fts").limit(max(limit * 4, 80))
        if where:
            q = q.where(where)
        results = q.to_list()
        return _dedup_by_path(results, limit, max_chunks_per_note=max_chunks_per_note)
    except _STORE_ERRORS as e:
        logger.debug("keyword_search failed: %s", e)
        return []


from alaya.index.reranker import (
    DEFAULT_RERANKER_MODEL as DEFAULT_RERANKER_MODEL,
)
from alaya.index.reranker import (
    fastembed_cross_encoder_models as _fastembed_reranker_models,  # noqa: F401
)
from alaya.index.reranker import (
    get_reranker as _get_cross_encoder,
)
from alaya.index.reranker import (
    reset_reranker as reset_reranker,
)


def _cross_encoder_rerank(
    query: str,
    results: list[dict],
    limit: int,
    max_chunks_per_note: int = 1,
    rank_penalty: int = _DEFAULT_RANK_PENALTY,
    store: Any = None,
) -> list[dict]:
    """Rerank results using a cross-encoder or late-interaction model for higher precision.

    When *max_chunks_per_note* > 1 and results carry ``path``, a note's extra
    chunks rank *rank_penalty* distinct notes per occurrence behind it, so they
    do not crowd out distinct notes at small token budgets. (``_select_chunks_by_path``
    decays sibling scores instead; signed logits rule that out here.)
    """
    try:
        from alaya.index.reranker import LateInteractionReranker

        model = _get_cross_encoder()
        if (
            store is not None
            and isinstance(model, LateInteractionReranker)
            and hasattr(store, "late_vector_cache")
        ):
            model.set_cache(store.late_vector_cache)
        pairs = [[query, r["text"]] for r in results]
        # Cross-encoders return raw logits; sort by raw logit BEFORE applying sigmoid /
        # rounding so deeply negative logits (< -7.6) keep their exact relative order.
        logits = np.asarray(model.predict(pairs), dtype=float)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))
        order = np.argsort(-logits, kind="stable")

        if max_chunks_per_note > 1 and all("path" in r for r in results):
            seen_per_path: dict[str, int] = {}
            distinct_notes = 0
            picked: list[tuple[int, float, dict]] = []
            for idx in order:
                i = int(idx)
                path = results[i]["path"]
                occ = seen_per_path.get(path, 0)
                if occ >= max_chunks_per_note:
                    continue
                if occ == 0:
                    eff_rank = distinct_notes
                    distinct_notes += 1
                else:
                    eff_rank = distinct_notes + occ * rank_penalty
                seen_per_path[path] = occ + 1
                item = dict(results[i])
                item["score"] = round(float(probs[i]), 3)
                item["_logit"] = float(logits[i])
                picked.append((eff_rank, -float(logits[i]), item))
            picked.sort(key=lambda t: (t[0], t[1]))
            return [t[2] for t in picked[:limit]]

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


_store_cache: dict[Path, Any] = {}
_store_lock = threading.Lock()
_store_backends: dict[str, Any] = {}


def register_store_backend(name: str, factory: Any) -> None:
    """Register a custom ``VectorStore`` factory callable ``(db_path: Path) -> VectorStore``."""
    _store_backends[name.strip().lower()] = factory


def _create_store(vectors_path: Path) -> Any:
    backend = os.environ.get("ALAYA_INDEX_BACKEND", "lancedb").strip().lower() or "lancedb"
    if backend in _store_backends:
        return _store_backends[backend](vectors_path)
    if backend == "lancedb":
        return VaultStore(db_path=vectors_path)
    if backend == "qdrant":
        from alaya.index.qdrant_store import QdrantLocalStore

        return QdrantLocalStore(db_path=vectors_path.parent / "qdrant")
    raise ValueError(
        f"Unknown ALAYA_INDEX_BACKEND={backend!r}. Available: lancedb, qdrant"
        + (f", {', '.join(sorted(_store_backends))}" if _store_backends else "")
    )


def get_store(vault: Path, data_dir: Path | None = None) -> Any:
    """Return the active VectorStore for a given vault root, creating it once per process.

    Selects the backend from ``ALAYA_INDEX_BACKEND`` (default: ``lancedb``;
    optional: ``qdrant`` or any backend registered via ``register_store_backend``).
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
            if data_dir is not None:
                vectors_path = data_dir
            else:
                from alaya.backend.config import resolve_data_dir

                vectors_path = resolve_data_dir(resolved) / "vectors"
            _store_cache[resolved] = _create_store(vectors_path)
        return _store_cache[resolved]


def reset_store() -> None:
    """Clear the store cache (and search availability / graph caches). Intended for use in tests only."""
    with _store_lock:
        _store_cache.clear()
    try:
        from alaya.tools.search import _reset_hybrid_available_cache

        _reset_hybrid_available_cache()
    except Exception:
        pass
    try:
        from alaya.index.graph_store import reset_graph_store

        reset_graph_store()
    except Exception:
        pass
