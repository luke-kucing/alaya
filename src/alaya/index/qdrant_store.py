"""Optional embedded Qdrant backend implementing the ``VectorStore`` protocol.

Uses ``qdrant-client`` local on-disk mode (zero server / Docker required) with
native dense cosine vectors and optional native learned-sparse vectors
(``ALAYA_SPARSE_MODEL=minicoil`` / ``splade`` / ``opensearch-v3``).

Enable by installing ``qdrant-client`` and setting ``ALAYA_INDEX_BACKEND=qdrant``.
"""
from __future__ import annotations

import logging
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from alaya.index.sparse import get_sparse_encoder

logger = logging.getLogger(__name__)

_COLLECTION = "notes"


class QdrantLocalStore:
    """Embedded Qdrant implementation of ``alaya.index.protocols.VectorStore``."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._client: Any = None
        self._needs_reindex = False
        self._has_sparse = get_sparse_encoder() is not None
        self._late_vector_cache: Any = None

    @property
    def late_vector_cache(self):
        """Lazy embedded SQLite float16 token-matrix cache for LateOn / ColBERT rerankers."""
        if self._late_vector_cache is None:
            from alaya.index.reranker import LateVectorCache

            self._late_vector_cache = LateVectorCache(self.db_path.parent / "late_vectors.db")
        return self._late_vector_cache

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from qdrant_client import QdrantClient
        except ImportError as e:
            raise ImportError(
                "ALAYA_INDEX_BACKEND=qdrant requires qdrant-client. "
                "Install it with: uv pip install qdrant-client"
            ) from e
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._client = QdrantClient(path=str(self.db_path))
        except RuntimeError as e:
            if "already accessed" not in str(e):
                raise
            from alaya.index import health

            msg = "Qdrant embedded store locked by another process; using keyword search"
            logger.warning("%s (%s)", msg, self.db_path)
            health.record_failure("qdrant", msg)
            raise  # callers treat a raising store as "no index" and fall back to keyword search
        return self._client

    def _ensure_collection(self, dims: int) -> None:
        from qdrant_client.models import Distance, SparseVectorParams, VectorParams

        client = self._get_client()
        if client.collection_exists(_COLLECTION):
            return
        sparse_cfg = {"sparse": SparseVectorParams()} if self._has_sparse else None
        client.create_collection(
            collection_name=_COLLECTION,
            vectors_config={"dense": VectorParams(size=dims, distance=Distance.COSINE)},
            sparse_vectors_config=sparse_cfg,
        )

    def count(self) -> int:
        client = self._get_client()
        if not client.collection_exists(_COLLECTION):
            return 0
        return int(client.count(collection_name=_COLLECTION, exact=True).count)

    def upsert_note(self, path: str, chunks: list[Any], embeddings: list[np.ndarray]) -> None:
        from qdrant_client.models import PointStruct, SparseVector

        with self._lock:
            self.delete_note(path)
            if not chunks:
                return
            self._ensure_collection(len(embeddings[0]))
            sparse_enc = get_sparse_encoder()
            sparse_vecs = sparse_enc.encode_documents([c.text for c in chunks]) if sparse_enc else None

            points = []
            for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                vec: dict[str, Any] = {"dense": emb.tolist()}
                if sparse_vecs is not None and sparse_vecs[idx]:
                    s = sparse_vecs[idx]
                    vec["sparse"] = SparseVector(indices=list(s.keys()), values=list(s.values()))
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.path}#{chunk.chunk_index}"))
                points.append(PointStruct(
                    id=point_id,
                    vector=vec,
                    payload={
                        "path": chunk.path,
                        "title": chunk.title,
                        "directory": chunk.directory,
                        "tags": list(chunk.tags),
                        "modified_date": chunk.modified_date,
                        "chunk_index": int(chunk.chunk_index),
                        "note_type": getattr(chunk, "note_type", "") or "",
                        "text": chunk.text,
                    },
                ))
            self._get_client().upsert(collection_name=_COLLECTION, points=points)

        from alaya.index.reranker import (
            LateInteractionReranker,
            get_reranker,
            is_late_interaction_active,
        )

        if is_late_interaction_active():
            try:
                reranker = get_reranker()
                if isinstance(reranker, LateInteractionReranker):
                    reranker.set_cache(self.late_vector_cache)
                    reranker.precompute_documents([c.text for c in chunks])
            except Exception as e:
                logger.warning("Failed to precompute late-interaction vectors for %s: %s", path, e)

    def delete_note(self, path: str) -> None:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        client = self._get_client()
        if not client.collection_exists(_COLLECTION):
            return
        client.delete(
            collection_name=_COLLECTION,
            points_selector=Filter(must=[FieldCondition(key="path", match=MatchValue(value=path))]),
        )

    def _build_filter(
        self,
        directory: str | None,
        tags: list[str] | None,
        since: str | None,
        include_types: list[str] | None,
        exclude_types: list[str] | None,
    ) -> Any:
        from qdrant_client.models import DatetimeRange, FieldCondition, Filter, MatchAny, MatchValue

        must = []
        must_not = []
        if directory:
            # the payload holds only the top-level folder; hybrid_search narrows nested ones (#413)
            must.append(FieldCondition(key="directory", match=MatchValue(value=directory.strip("/").split("/")[0])))
        if tags:
            for tag in tags:
                must.append(FieldCondition(key="tags", match=MatchValue(value=tag)))
        if since:
            must.append(FieldCondition(key="modified_date", range=DatetimeRange(gte=since)))
        if include_types:
            must.append(FieldCondition(key="note_type", match=MatchAny(any=include_types)))
        if exclude_types:
            must_not.append(FieldCondition(key="note_type", match=MatchAny(any=exclude_types)))
        if not must and not must_not:
            return None
        return Filter(must=must or None, must_not=must_not or None)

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
        from qdrant_client.models import Fusion, FusionQuery, Prefetch, SparseVector

        from alaya.index.store import _cross_encoder_rerank, _dedup_by_path

        if self.count() == 0:
            return []
        q_filter = self._build_filter(directory, tags, since, include_types, exclude_types)
        candidate_limit = max(limit * 4, 80)
        client = self._get_client()

        sparse_enc = get_sparse_encoder() if self._has_sparse else None
        if sparse_enc is not None:
            q_sparse = sparse_enc.encode_query(query)
            prefetch = [Prefetch(query=query_embedding.tolist(), using="dense", limit=candidate_limit)]
            if q_sparse:
                prefetch.append(Prefetch(
                    query=SparseVector(indices=list(q_sparse.keys()), values=list(q_sparse.values())),
                    using="sparse",
                    limit=candidate_limit,
                ))
            resp = client.query_points(
                collection_name=_COLLECTION,
                prefetch=prefetch,
                query=FusionQuery(fusion=Fusion.RRF),
                query_filter=q_filter,
                limit=candidate_limit,
            )
        else:
            resp = client.query_points(
                collection_name=_COLLECTION,
                query=query_embedding.tolist(),
                using="dense",
                query_filter=q_filter,
                limit=candidate_limit,
            )

        raw = [
            {**(pt.payload or {}), "_relevance_score": float(pt.score)}
            for pt in resp.points
        ]
        if directory and "/" in directory.strip("/"):
            # shortcut: nested folders are filtered after the query, so fewer than `limit` hits can
            # come back; store ancestor folders in the payload if that matters
            raw = [r for r in raw if str(r.get("path", "")).startswith(directory.strip("/") + "/")]
        dedup_limit = min(max(limit, 40), 60) if rerank else candidate_limit
        results = _dedup_by_path(raw, dedup_limit, max_chunks_per_note=max_chunks_per_note)
        if rerank and results:
            return _cross_encoder_rerank(
                query, results, limit, max_chunks_per_note=max_chunks_per_note, store=self,
            )
        return results[:limit]

    def vector_search(self, query_embedding: np.ndarray, limit: int = 10) -> list[dict]:
        # Dense only: callers threshold on cosine (0.55, 0.85); fused RRF scores are ranks.
        if self.count() == 0:
            return []
        resp = self._get_client().query_points(
            collection_name=_COLLECTION,
            query=query_embedding.tolist(),
            using="dense",
            limit=limit * 4,
        )
        from alaya.index.store import _dedup_by_path

        raw = [{**(pt.payload or {}), "_relevance_score": float(pt.score)} for pt in resp.points]
        return _dedup_by_path(raw, limit)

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
        # Qdrant local falls back to hybrid via caller when keyword_search returns empty.
        return []

    def get_indexed_paths(self) -> set[str]:
        client = self._get_client()
        if not client.collection_exists(_COLLECTION):
            return set()
        paths: set[str] = set()
        offset = None
        while True:
            pts, offset = client.scroll(
                collection_name=_COLLECTION,
                with_payload=["path"],
                with_vectors=False,
                limit=256,
                offset=offset,
            )
            for pt in pts:
                if pt.payload and "path" in pt.payload:
                    paths.add(pt.payload["path"])
            if offset is None:
                break
        return paths

    def take_needs_reindex(self) -> bool:
        val = self._needs_reindex
        self._needs_reindex = False
        return val

    def mark_index_current(self) -> None:
        self._needs_reindex = False
