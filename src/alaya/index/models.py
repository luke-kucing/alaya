"""Embedding model registry for alaya."""
from __future__ import annotations

import dataclasses
import functools
import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmbeddingModelConfig:
    key: str  # unique registry key used for identity comparisons
    name: str  # HuggingFace model name passed to fastembed
    file_name: str | None
    dimensions: int
    search_prefix: str
    document_prefix: str
    supports_late_chunking: bool = False  # model supports contextual chunk embeddings
    backend: str = "fastembed"  # or "openai": an OpenAI-compatible /embeddings endpoint (#159)
    url: str | None = None  # endpoint base URL when backend == "openai"
    # Optional default LinearCombinationReranker vector weight (0..1); None uses RRF.
    default_hybrid_weight: float | None = None


MODELS: dict[str, EmbeddingModelConfig] = {
    "nomic-v1.5": EmbeddingModelConfig(
        key="nomic-v1.5",
        name="nomic-ai/nomic-embed-text-v1.5",
        file_name=None,  # fastembed default (model.onnx)
        dimensions=768,
        search_prefix="search_query: ",
        document_prefix="search_document: ",
    ),
    "nomic-v1.5-q4": EmbeddingModelConfig(
        key="nomic-v1.5-q4",
        # fastembed ignores model_file kwargs; its quantized nomic model is registered under -Q
        name="nomic-ai/nomic-embed-text-v1.5-Q",
        file_name=None,
        dimensions=768,
        search_prefix="search_query: ",
        document_prefix="search_document: ",
    ),
    "qwen3-0.6b": EmbeddingModelConfig(
        key="qwen3-0.6b",
        name="Qwen/Qwen3-Embedding-0.6B",
        file_name=None,
        dimensions=1024,
        search_prefix="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        document_prefix="",
        # Off: fastembed last-token-pools Qwen3 queries, late chunking mean-pools spans (#281).
        supports_late_chunking=False,
    ),
    "qwen3-0.6b-q": EmbeddingModelConfig(
        key="qwen3-0.6b-q",
        name="Qwen/Qwen3-Embedding-0.6B-Q",
        file_name=None,
        dimensions=1024,
        search_prefix="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        document_prefix="",
        supports_late_chunking=False,  # see qwen3-0.6b
    ),
    "arctic-m-long": EmbeddingModelConfig(
        key="arctic-m-long",
        name="snowflake/snowflake-arctic-embed-m-long",
        file_name=None,
        dimensions=768,
        search_prefix="Represent this sentence for searching relevant passages: ",
        document_prefix="",
    ),
    "jina-v3": EmbeddingModelConfig(
        key="jina-v3",
        name="jinaai/jina-embeddings-v3",
        file_name=None,
        dimensions=1024,
        search_prefix="",
        document_prefix="",
        supports_late_chunking=True,
    ),
    # Prefixes per each model card. Compared on LongMemEval in docs/benchmarks/longmemeval.md.
    "embeddinggemma-300m": EmbeddingModelConfig(
        key="embeddinggemma-300m",
        name="google/embeddinggemma-300m",
        file_name=None,
        dimensions=768,
        search_prefix="task: search result | query: ",
        document_prefix="title: {title} | text: ",
        # LongMemEval-S (470 qs): weight=0.7 ties dense 0.987 recall_all while lifting
        # evidence_hit +10.2 pts (0.700 vs 0.598, p=1.4e-8) and beating 50/50 RRF (0.972).
        default_hybrid_weight=0.7,
    ),
    "granite-small-r2": EmbeddingModelConfig(
        key="granite-small-r2",
        name="ibm-granite/granite-embedding-small-english-r2",
        file_name=None,
        dimensions=384,
        search_prefix="",
        document_prefix="",
    ),
    # Static (model2vec) embeddings: no transformer at query or index time.
    "potion-retrieval-32m": EmbeddingModelConfig(
        key="potion-retrieval-32m",
        name="minishlab/potion-retrieval-32M",
        file_name=None,
        dimensions=512,
        search_prefix="",
        document_prefix="",
    ),
}

DEFAULT_MODEL_KEY = "embeddinggemma-300m"


def get_active_model() -> EmbeddingModelConfig:
    """Return the active model config from ALAYA_EMBEDDING_MODEL env var, or the default.

    With ALAYA_EMBEDDING_URL set, embeddings come from that OpenAI-compatible endpoint instead.
    The registry entry still supplies prefixes and dims; ALAYA_EMBEDDING_REMOTE_MODEL names the
    served model (default: the entry's HuggingFace name).
    """
    key = os.environ.get("ALAYA_EMBEDDING_MODEL", DEFAULT_MODEL_KEY)
    if key not in MODELS:
        raise ValueError(f"Unknown embedding model {key!r}. Available: {sorted(MODELS)}")
    cfg = MODELS[key]
    url = os.environ.get("ALAYA_EMBEDDING_URL")
    if not url:
        return cfg
    return _resolve_remote(cfg, url.rstrip("/"), os.environ.get("ALAYA_EMBEDDING_REMOTE_MODEL", cfg.name))


@functools.cache
def _resolve_remote(cfg: EmbeddingModelConfig, url: str, model: str) -> EmbeddingModelConfig:
    """Probe the endpoint once per process; fall back to local *cfg* if it is down or mismatched."""
    from alaya.index.remote_embedder import RemoteEmbedding
    try:
        prefix = cfg.document_prefix.format(title="none") if "{title}" in cfg.document_prefix else cfg.document_prefix
        dims = len(next(RemoteEmbedding(url, model).embed([f"{prefix}ping"])))
    except Exception as e:  # any failure: keep serving on the local model
        logger.warning("Embedding endpoint %s unavailable (%s); using local %s", url, e, cfg.key)
        return cfg
    if dims != cfg.dimensions:
        logger.warning("Endpoint %s model %s returns %d dims, %s expects %d; using local %s",
                       url, model, dims, cfg.key, cfg.dimensions, cfg.key)
        return cfg
    # A distinct key, so switching backend triggers the background re-embed (#78).
    return dataclasses.replace(cfg, key=f"openai:{model}", name=model, file_name=None,
                               supports_late_chunking=False, backend="openai", url=url)
