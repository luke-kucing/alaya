"""HyDE: LLM-backed Hypothetical Document Embeddings with query-vector blending.

Template-only HyDE was retired after LongMemEval showed boilerplate templates
consistently degraded retrieval compared to raw query embeddings.

When an OpenAI-compatible LLM is configured via ``ALAYA_LLM_URL`` (e.g. a local
Inkling 2 Mini or Ollama endpoint), ``embed_with_hyde`` generates a concise
hypothetical note excerpt, embeds it in document space, and L2-normalizes a
weighted blend with the raw query embedding so exact query terms are never lost.
When ``ALAYA_LLM_URL`` is unset (or the endpoint errors), it safely returns the
raw query embedding unchanged.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_HYDE_SYSTEM_PROMPT = (
    "You write brief, factual personal-knowledge-base note excerpts. "
    "Given a user's search question, write 2-4 concise sentences resembling a "
    "stored note that directly answers it. Include plausible domain terminology "
    "and concrete phrasing, with no preamble, no meta-commentary, and no markdown headings."
)


def generate_hypothetical_document(
    query: str,
    *,
    llm: Any = None,
) -> str | None:
    """Generate a concise hypothetical note excerpt using the configured LLM backend.

    Returns ``None`` when *query* is empty, no ``ALAYA_LLM_URL`` backend is
    configured, or the LLM request fails (never falls back to boilerplate templates).
    """
    cleaned = query.strip()
    if not cleaned:
        return None

    if llm is None:
        from alaya.index.llm import get_llm_backend

        llm = get_llm_backend()
    if llm is None:
        return None

    try:
        text = llm.complete(
            cleaned,
            system=_HYDE_SYSTEM_PROMPT,
            max_tokens=160,
            temperature=0.2,
        )
    except Exception as exc:
        logger.warning("HyDE generation failed; falling back to raw query embedding: %s", exc)
        return None

    result = (text or "").strip()
    return result or None


def embed_with_hyde(
    query: str,
    *,
    llm: Any = None,
    blend_weight: float = 0.5,
) -> np.ndarray:
    """Embed *query* using LLM-backed HyDE blended with the raw query embedding.

    When no LLM is configured, returns ``embed_query(query)`` directly without
    degrading retrieval. When a hypothetical passage is generated, embeds it
    with the active model's document prefix and returns the L2-normalized blend
    ``(1 - blend_weight) * query_emb + blend_weight * hyde_doc_emb``.
    """
    from alaya.index.embedder import Chunk, embed_chunks, embed_query

    q_emb = embed_query(query)
    hypothetical_doc = generate_hypothetical_document(query, llm=llm)
    if not hypothetical_doc:
        logger.debug("HyDE skipped (no LLM configured); using raw query embedding")
        return q_emb

    logger.debug("HyDE hypothetical excerpt: %s", hypothetical_doc[:120])
    w = min(max(float(blend_weight), 0.0), 1.0)
    if w == 0.0:
        return q_emb

    try:
        doc_chunk = Chunk(
            path="",
            title="",
            tags=[],
            directory="",
            modified_date="",
            chunk_index=0,
            text=hypothetical_doc,
        )
        doc_embs = embed_chunks([doc_chunk])
        if not doc_embs:
            return q_emb
        d_emb = np.asarray(doc_embs[0], dtype=np.float32)
    except Exception as exc:
        logger.warning("HyDE document embedding failed; using raw query embedding: %s", exc)
        return q_emb

    blended = (1.0 - w) * np.asarray(q_emb, dtype=np.float32) + w * d_emb
    norm = float(np.linalg.norm(blended))
    if norm > 0.0:
        blended = blended / norm
    return blended.astype(np.float32)
