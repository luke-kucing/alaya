"""Swappable second-stage reranker protocol and implementations.

Supports four backends behind one ``Reranker`` protocol:
1. ONNX cross-encoders via ``fastembed`` (default: ``jinaai/jina-reranker-v1-turbo-en``)
2. ONNX late-interaction (ColBERT / LateOn MaxSim) via ``fastembed``
3. Remote HTTP ``/rerank`` endpoints (Jina Reranker v3.5, vLLM, oMLX, Cohere, TEI)
   configured via ``ALAYA_RERANKER_URL``
4. ``sentence-transformers`` CrossEncoder fallback for HuggingFace models outside fastembed
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "jinaai/jina-reranker-v1-turbo-en"

# Convenient short aliases for ALAYA_RERANKER_MODEL.
RERANKER_ALIASES: dict[str, str] = {
    "jina-v1-turbo": "jinaai/jina-reranker-v1-turbo-en",
    "jina-v1-tiny": "jinaai/jina-reranker-v1-tiny-en",
    "jina-v2": "jinaai/jina-reranker-v2-base-multilingual",
    "bge-v2-m3": "BAAI/bge-reranker-v2-m3",
    "bge-v2-m3-int8": "BAAI/bge-reranker-v2-m3-int8",
    "minilm-l6": "Xenova/ms-marco-MiniLM-L-6-v2",
    "lateon": "lightonai/LateOn",
    "mlateon": "lightonai/mLateOn",
    "colbert-small": "answerdotai/answerai-colbert-small-v1",
    "jina-colbert-v2": "jinaai/jina-colbert-v2",
    "colbert-v2": "colbert-ir/colbertv2.0",
}


@runtime_checkable
class Reranker(Protocol):
    """Protocol for any second-stage reranker returning raw relevance logits."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Score *documents* against *query*, returning one raw logit per document."""
        ...

    def predict(self, pairs: list[list[str]]) -> list[float]:
        """Compatibility adapter matching CrossEncoder.predict([[query, doc], ...])."""
        ...


def resolve_reranker_name(model_name: str | None = None) -> str:
    """Resolve an alias or env var into a canonical reranker model identifier."""
    raw = (
        model_name
        if model_name is not None
        else os.environ.get("ALAYA_RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
    )
    cleaned = raw.strip() or DEFAULT_RERANKER_MODEL
    return RERANKER_ALIASES.get(cleaned.lower(), cleaned)


def fastembed_cross_encoder_models() -> set[str]:
    """Return model names supported by fastembed ONNX TextCrossEncoder."""
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return {m["model"] for m in TextCrossEncoder.list_supported_models()}
    except Exception:
        return set()


def fastembed_late_interaction_models() -> set[str]:
    """Return model names supported by fastembed ONNX LateInteractionTextEmbedding."""
    try:
        from fastembed import LateInteractionTextEmbedding

        return {m["model"] for m in LateInteractionTextEmbedding.list_supported_models()}
    except Exception:
        return set()


def maxsim_score(q_emb: np.ndarray, d_emb: np.ndarray) -> float:
    """Length-normalized cosine MaxSim in [-1, 1] between query and document token matrices."""
    q = np.asarray(q_emb, dtype=np.float32)
    d = np.asarray(d_emb, dtype=np.float32)
    if q.size == 0 or d.size == 0:
        return 0.0
    q_norm = np.linalg.norm(q, axis=1, keepdims=True)
    d_norm = np.linalg.norm(d, axis=1, keepdims=True)
    q = q / np.where(q_norm > 0, q_norm, 1.0)
    d = d / np.where(d_norm > 0, d_norm, 1.0)
    return float((q @ d.T).max(axis=1).mean())


class FastembedCrossEncoderReranker:
    """ONNX cross-encoder reranker via fastembed (no PyTorch required)."""

    def __init__(self, model_name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self._model = TextCrossEncoder(model_name)

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        return [float(s) for s in self._model.rerank(query, documents)]

    def predict(self, pairs: list[list[str]]) -> list[float]:
        return [float(s) for s in self._model.rerank_pairs([(q, d) for q, d in pairs])]


def hash_passage(text: str) -> str:
    """Return a stable SHA-256 hex digest for caching passage token matrices."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_late_interaction_active(model_name: str | None = None) -> bool:
    """Return True if the active reranker is an ONNX late-interaction model.

    Fast-paths to False with zero imports when using the default cross-encoder
    or a remote HTTP ``/rerank`` endpoint.
    """
    if os.environ.get("ALAYA_RERANKER_URL", "").strip():
        return False
    if model_name is None and not os.environ.get("ALAYA_RERANKER_MODEL", "").strip():
        return False
    resolved = resolve_reranker_name(model_name)
    if resolved == DEFAULT_RERANKER_MODEL:
        return False
    return resolved in fastembed_late_interaction_models()


class LateVectorCache:
    """Embedded SQLite cache of ``float16`` passage token matrices for MaxSim rerankers.

    Stores each passage's ``(n_tokens, dim)`` token-embedding matrix as a compact
    ``float16`` BLOB keyed by ``(model_name, sha256(text))`` so LateOn / ColBERT
    queries only encode the query (~15 ms) and compute exact MaxSim against cached
    matrices instead of re-encoding every candidate passage on every query.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS late_vectors (
                model_name TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                n_tokens INTEGER NOT NULL,
                dim INTEGER NOT NULL,
                vec BLOB NOT NULL,
                PRIMARY KEY (model_name, text_hash)
            )
            """
        )
        conn.commit()
        self._conn = conn
        return conn

    def get_many(self, model_name: str, hashes: list[str]) -> dict[str, np.ndarray]:
        """Batch-fetch cached token matrices as ``float32`` arrays."""
        if not hashes:
            return {}
        unique_hashes = list(dict.fromkeys(hashes))
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                """
                SELECT text_hash, n_tokens, dim, vec
                FROM late_vectors
                WHERE model_name = ?
                  AND text_hash IN (SELECT value FROM json_each(?))
                """,
                (model_name, json.dumps(unique_hashes)),
            ).fetchall()
        out: dict[str, np.ndarray] = {}
        for text_hash, n_tokens, dim, blob in rows:
            arr = np.frombuffer(blob, dtype=np.float16).reshape(int(n_tokens), int(dim))
            out[str(text_hash)] = arr.astype(np.float32)
        return out

    def put_many(self, model_name: str, entries: dict[str, np.ndarray]) -> None:
        """Batch-store passage token matrices compressed to ``float16``."""
        if not entries:
            return
        payload: list[tuple[str, str, int, int, bytes]] = []
        for text_hash, raw in entries.items():
            arr = np.asarray(raw, dtype=np.float16)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            arr = np.ascontiguousarray(arr, dtype=np.float16)
            payload.append((model_name, text_hash, int(arr.shape[0]), int(arr.shape[1]), arr.tobytes()))
        with self._lock:
            conn = self._connect()
            conn.executemany(
                """
                INSERT OR REPLACE INTO late_vectors (model_name, text_hash, n_tokens, dim, vec)
                VALUES (?, ?, ?, ?, ?)
                """,
                payload,
            )
            conn.commit()

    def count(self, model_name: str | None = None) -> int:
        """Return total cached passage matrices (optionally filtered by model)."""
        with self._lock:
            conn = self._connect()
            if model_name is None:
                row = conn.execute("SELECT COUNT(*) FROM late_vectors").fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM late_vectors WHERE model_name = ?",
                    (model_name,),
                ).fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


class LateInteractionReranker:
    """ONNX late-interaction (ColBERT / LateOn) reranker using token-level MaxSim.

    Maps normalized MaxSim in [0, 1] onto a centered logit scale ``(sim - 0.5) * 10``
    so downstream sigmoid probabilities and relative-margin cutoffs behave consistently
    with cross-encoder logits.

    Passage token matrices are cached in an in-memory LRU and (when attached) an
    embedded SQLite ``LateVectorCache`` so only cache misses invoke ``passage_embed``.
    """

    def __init__(
        self,
        model_name: str,
        cache: LateVectorCache | None = None,
        mem_cache_size: int = 4096,
    ) -> None:
        from fastembed import LateInteractionTextEmbedding

        self.model_name = model_name
        self._model = LateInteractionTextEmbedding(model_name)
        self._cache: LateVectorCache | None = cache
        self._mem_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._mem_cache_size = max(0, mem_cache_size)
        self._cache_lock = threading.Lock()

    def set_cache(self, cache: LateVectorCache | None) -> None:
        """Attach or replace the persistent SQLite token-matrix cache."""
        with self._cache_lock:
            self._cache = cache

    def _mem_put(self, text_hash: str, arr: np.ndarray) -> None:
        if self._mem_cache_size <= 0:
            return
        self._mem_cache[text_hash] = np.asarray(arr, dtype=np.float16)
        self._mem_cache.move_to_end(text_hash)
        while len(self._mem_cache) > self._mem_cache_size:
            self._mem_cache.popitem(last=False)

    def _encode_passages_cached(self, documents: list[str]) -> tuple[list[np.ndarray], int]:
        """Return token matrices for *documents* using memory + SQLite cache.

        Returns ``(embeddings, newly_encoded_count)``.
        """
        hashes = [hash_passage(doc) for doc in documents]
        resolved: dict[str, np.ndarray] = {}
        missing_from_mem: list[str] = []
        seen_miss: set[str] = set()

        with self._cache_lock:
            disk_cache = self._cache
            for h in hashes:
                cached = self._mem_cache.get(h)
                if cached is not None:
                    self._mem_cache.move_to_end(h)
                    resolved[h] = cached.astype(np.float32)
                elif h not in seen_miss:
                    seen_miss.add(h)
                    missing_from_mem.append(h)

        if missing_from_mem and disk_cache is not None:
            disk_hits = disk_cache.get_many(self.model_name, missing_from_mem)
            if disk_hits:
                with self._cache_lock:
                    for h, arr in disk_hits.items():
                        resolved[h] = arr
                        self._mem_put(h, arr)

        to_encode_hashes: list[str] = []
        to_encode_docs: list[str] = []
        seen_encode: set[str] = set()
        for doc, h in zip(documents, hashes):
            if h not in resolved and h not in seen_encode:
                seen_encode.add(h)
                to_encode_hashes.append(h)
                to_encode_docs.append(doc)

        if to_encode_docs:
            encoded = list(self._model.passage_embed(to_encode_docs))
            new_entries: dict[str, np.ndarray] = {}
            with self._cache_lock:
                for h, arr in zip(to_encode_hashes, encoded):
                    f32 = np.asarray(arr, dtype=np.float32)
                    resolved[h] = f32
                    new_entries[h] = f32
                    self._mem_put(h, f32)
                disk_cache = self._cache
            if disk_cache is not None and new_entries:
                disk_cache.put_many(self.model_name, new_entries)

        return [resolved[h] for h in hashes], len(to_encode_docs)

    def precompute_documents(self, documents: list[str]) -> int:
        """Warm the token-matrix cache for *documents*, returning newly encoded count."""
        if not documents:
            return 0
        _, newly_encoded = self._encode_passages_cached(documents)
        return newly_encoded

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        q_emb = next(iter(self._model.query_embed(query)))
        doc_embs, _ = self._encode_passages_cached(documents)
        return [(maxsim_score(q_emb, d_emb) - 0.5) * 10.0 for d_emb in doc_embs]

    def predict(self, pairs: list[list[str]]) -> list[float]:
        if not pairs:
            return []
        # Fast path when all pairs share the same query (the normal rerank path).
        first_q = pairs[0][0]
        if all(q == first_q for q, _ in pairs):
            return self.score(first_q, [d for _, d in pairs])
        return [self.score(q, [d])[0] for q, d in pairs]


class RemoteReranker:
    """HTTP ``/rerank`` reranker compatible with Jina, Cohere, vLLM, oMLX, and TEI."""

    def __init__(
        self,
        url: str,
        model_name: str,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.url = url.rstrip("/")
        if not self.url.endswith("/rerank"):
            self.url = f"{self.url}/rerank"
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout

    def _raw_scores(self, query: str, documents: list[str]) -> list[float]:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model_name,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
        }
        resp = httpx.post(self.url, json=payload, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        raw_results = data.get("results") or data.get("data") or []
        scores = [0.0] * len(documents)
        for item in raw_results:
            idx = int(item["index"])
            val = float(item.get("relevance_score", item.get("score", 0.0)))
            if 0 <= idx < len(documents):
                scores[idx] = val
        return scores

    @staticmethod
    def _to_logits(scores: list[float]) -> list[float]:
        """Map API probabilities to logits so sigmoid(logit) recovers them.

        Decided for the whole batch: converting only some scores would reorder
        raw logits (e.g. [1.5, 0.9] -> [1.5, 2.2]) (#283).
        """
        if not scores or not all(0.0 <= v <= 1.0 for v in scores):
            return scores
        p = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1 - 1e-6)
        return np.log(p / (1.0 - p)).tolist()

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        return self._to_logits(self._raw_scores(query, documents))

    def predict(self, pairs: list[list[str]]) -> list[float]:
        if not pairs:
            return []
        first_q = pairs[0][0]
        if all(q == first_q for q, _ in pairs):
            return self.score(first_q, [d for _, d in pairs])
        return self._to_logits([self._raw_scores(q, [d])[0] for q, d in pairs])


class SentenceTransformersReranker:
    """Fallback reranker using sentence_transformers.CrossEncoder."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        return self.predict([[query, d] for d in documents])

    def predict(self, pairs: list[list[str]]) -> list[float]:
        return [float(s) for s in self._model.predict(pairs)]


_reranker_lock = threading.Lock()
_reranker_instance: Any = None
_reranker_cache_key: tuple[str, str] | None = None


def can_rerank(model_name: str | None = None) -> bool:
    """Return True if the active reranker can be loaded in this environment."""
    if os.environ.get("ALAYA_RERANKER_URL", "").strip():
        return True
    resolved = resolve_reranker_name(model_name)
    if resolved in fastembed_cross_encoder_models():
        return True
    if resolved in fastembed_late_interaction_models():
        return True
    return importlib.util.find_spec("sentence_transformers") is not None


def get_reranker(model_name: str | None = None) -> Reranker:
    """Lazy-load the active reranker singleton (keyed by model name and remote URL)."""
    global _reranker_instance, _reranker_cache_key
    resolved = resolve_reranker_name(model_name)
    remote_url = os.environ.get("ALAYA_RERANKER_URL", "").strip()
    cache_key = (resolved, remote_url)

    if _reranker_instance is not None and _reranker_cache_key == cache_key:
        return _reranker_instance

    with _reranker_lock:
        if _reranker_instance is None or _reranker_cache_key != cache_key:
            if remote_url:
                api_key = os.environ.get("ALAYA_RERANKER_API_KEY", "").strip() or None
                logger.info("Using remote reranker %s at %s", resolved, remote_url)
                _reranker_instance = RemoteReranker(remote_url, resolved, api_key=api_key)
            elif resolved in fastembed_cross_encoder_models():
                logger.info("Loading ONNX cross-encoder via fastembed: %s", resolved)
                _reranker_instance = FastembedCrossEncoderReranker(resolved)
            elif resolved in fastembed_late_interaction_models():
                logger.info("Loading ONNX late-interaction reranker via fastembed: %s", resolved)
                _reranker_instance = LateInteractionReranker(resolved)
            else:
                logger.info("Loading cross-encoder via sentence-transformers: %s", resolved)
                _reranker_instance = SentenceTransformersReranker(resolved)
            _reranker_cache_key = cache_key
    return _reranker_instance


def reset_reranker() -> None:
    """Clear the cached reranker singleton. Intended for use in tests only."""
    global _reranker_instance, _reranker_cache_key
    with _reranker_lock:
        _reranker_instance = None
        _reranker_cache_key = None
