"""Swappable second-stage reranker protocol and implementations.

Supports four backends behind one ``Reranker`` protocol:
1. ONNX cross-encoders via ``fastembed`` (default: ``jinaai/jina-reranker-v1-turbo-en``)
2. ONNX late-interaction (ColBERT / LateOn MaxSim) via ``fastembed``
3. Remote HTTP ``/rerank`` endpoints (Jina Reranker v3.5, vLLM, oMLX, Cohere, TEI)
   configured via ``ALAYA_RERANKER_URL``
4. ``sentence-transformers`` CrossEncoder fallback for HuggingFace models outside fastembed
"""
from __future__ import annotations

import importlib.util
import logging
import os
import threading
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


class LateInteractionReranker:
    """ONNX late-interaction (ColBERT / LateOn) reranker using token-level MaxSim.

    Maps normalized MaxSim in [0, 1] onto a centered logit scale ``(sim - 0.5) * 10``
    so downstream sigmoid probabilities and relative-margin cutoffs behave consistently
    with cross-encoder logits.
    """

    def __init__(self, model_name: str) -> None:
        from fastembed import LateInteractionTextEmbedding

        self.model_name = model_name
        self._model = LateInteractionTextEmbedding(model_name)

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        q_emb = next(iter(self._model.query_embed(query)))
        doc_embs = list(self._model.passage_embed(documents))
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

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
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
                # Remote APIs often return probabilities in (0, 1); convert to logit space
                # when strictly inside (0, 1) so sigmoid(logit) recovers the API score.
                if 0.0 < val < 1.0:
                    val = float(np.log(val / (1.0 - val)))
                scores[idx] = val
        return scores

    def predict(self, pairs: list[list[str]]) -> list[float]:
        if not pairs:
            return []
        first_q = pairs[0][0]
        if all(q == first_q for q, _ in pairs):
            return self.score(first_q, [d for _, d in pairs])
        return [self.score(q, [d])[0] for q, d in pairs]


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
