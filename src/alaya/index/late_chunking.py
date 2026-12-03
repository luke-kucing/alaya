"""Late chunking: embed full document, then pool per-chunk token embeddings.

Late chunking preserves cross-chunk context (pronouns, coreference, section
framing) by running the full document through the transformer *before* splitting
into chunks, then mean-pooling each chunk's token span.

Execution priority (zero-PyTorch ONNX first):
1. Pure ONNX token-level inference via the active ``fastembed`` ONNX session +
   Rust ``tokenizers`` offset mapping (no PyTorch required).
2. ``transformers.AutoModel`` (PyTorch) fallback when available.
3. Returns ``None`` so ``embed_chunks`` transparently falls back to standard
   chunk-then-embed.

Controlled by the model's ``supports_late_chunking`` flag or overridden via
``ALAYA_LATE_CHUNKING`` (``1``/``true`` to force on, ``0``/``false`` to disable).
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any

import numpy as np

from alaya.index.embedder import Chunk
from alaya.index.models import get_active_model

logger = logging.getLogger(__name__)

_late_model: Any = None
_late_tokenizer: Any = None


def supports_late_chunking() -> bool:
    """Return True if late chunking is enabled for the active embedding model."""
    override = os.environ.get("ALAYA_LATE_CHUNKING", "").strip().lower()
    if override in {"0", "false", "off", "no"}:
        return False
    if override in {"1", "true", "on", "yes"}:
        return True
    return get_active_model().supports_late_chunking


def pool_token_spans(
    token_embeddings: np.ndarray,
    offsets: list[tuple[int, int]],
    full_text: str,
    chunks: list[Chunk],
) -> list[np.ndarray]:
    """Mean-pool and L2-normalize token embeddings over each chunk's character span.

    Pure NumPy helper shared by ONNX and PyTorch late-chunking paths.
    """
    from alaya.index.contextual import strip_context_prefix

    tok_emb = np.asarray(token_embeddings, dtype=np.float32)
    if tok_emb.ndim != 2 or tok_emb.shape[0] == 0:
        raise ValueError(f"Expected 2D [seq_len, dim] token embeddings, got {tok_emb.shape}")

    doc_mean = tok_emb.mean(axis=0)
    results: list[np.ndarray] = []
    search_from = 0

    for chunk in chunks:
        # Chunkers drop "## " markers and rejoin lines/paragraphs/words, so match the
        # chunk's words with any whitespace between them, not the text verbatim (#281).
        # shortcut: a tiny chunk could first match inside frontmatter; fine unless chunks shrink to a word.
        words = strip_context_prefix(chunk.text).split()
        pattern = re.compile(r"\s*".join(map(re.escape, words))) if words else None
        match = pattern and (pattern.search(full_text, search_from) or pattern.search(full_text))

        if not match:
            vec = doc_mean.copy()
        else:
            start_char, end_char = match.span()
            search_from = start_char + 1
            token_indices = [
                i
                for i, (tok_start, tok_end) in enumerate(offsets)
                if i < tok_emb.shape[0] and tok_end > tok_start and tok_end > start_char and tok_start < end_char
            ]
            if token_indices:
                vec = tok_emb[token_indices].mean(axis=0)
            else:
                vec = doc_mean.copy()

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        results.append(vec.astype(np.float32))

    return results


def _onnx_late_chunk_embed(full_text: str, chunks: list[Chunk], cfg: Any) -> list[np.ndarray] | None:
    """Run pure-ONNX late chunking using fastembed's loaded ONNX session + tokenizer."""
    from alaya.index.embedder import get_model

    model_wrapper, _ = get_model()
    inner = getattr(model_wrapper, "model", None)
    session = getattr(inner, "model", None)
    tokenizer = getattr(inner, "tokenizer", None)
    if session is None or tokenizer is None or not hasattr(session, "run"):
        return None

    prefix = cfg.document_prefix.format(title=chunks[0].title or "none") if "{title}" in cfg.document_prefix else cfg.document_prefix
    prefixed_text = f"{prefix}{full_text}" if prefix else full_text
    encoded = tokenizer.encode(prefixed_text)
    ids = getattr(encoded, "ids", None)
    offsets = getattr(encoded, "offsets", None)
    if not ids or not offsets:
        return None

    seq_len = len(ids)
    input_ids = np.array([ids], dtype=np.int64)
    attention_mask = np.ones((1, seq_len), dtype=np.int64)
    type_ids = getattr(encoded, "type_ids", None)

    feed: dict[str, np.ndarray] = {}
    input_names = {inp.name for inp in session.get_inputs()}
    if "input_ids" in input_names:
        feed["input_ids"] = input_ids
    if "attention_mask" in input_names:
        feed["attention_mask"] = attention_mask
    if "token_type_ids" in input_names:
        feed["token_type_ids"] = np.array([type_ids if type_ids else [0] * seq_len], dtype=np.int64)

    outputs = session.run(None, feed)
    if not outputs:
        return None
    hidden = np.asarray(outputs[0])
    # Only models whose ONNX graph emits 3D [batch, seq_len, dim] token states support ONNX late chunking.
    if hidden.ndim != 3 or hidden.shape[0] < 1 or hidden.shape[1] != seq_len:
        return None

    # Shift offsets back past prefix so character coordinates match full_text
    prefix_len = len(prefix)
    shifted_offsets = [
        (max(0, s - prefix_len), max(0, e - prefix_len))
        for s, e in offsets
    ]
    return pool_token_spans(hidden[0], shifted_offsets, full_text, chunks)


def embed_chunks_late(full_text: str, chunks: list[Chunk]) -> list[np.ndarray] | None:
    """Embed chunks using late chunking: full doc -> token embeddings -> per-chunk pooling.

    Tries pure-ONNX late chunking first (zero PyTorch), then falls back to
    ``transformers.AutoModel`` when available, or returns ``None`` so the caller
    falls back to standard chunk embedding.
    """
    cfg = get_active_model()
    if not supports_late_chunking():
        return None
    if not chunks or not full_text.strip():
        return None

    # 1. Pure-ONNX path (fastembed session + Rust tokenizer)
    try:
        onnx_result = _onnx_late_chunk_embed(full_text, chunks, cfg)
        if onnx_result is not None:
            return onnx_result
    except Exception as e:
        logger.debug("ONNX late chunking unavailable (%s); trying transformers fallback", e)

    # 2. PyTorch transformers fallback
    try:
        model, tokenizer = _load_late_model(cfg)
    except Exception as e:
        logger.debug("Transformers late chunking model unavailable: %s", e)
        return None

    try:
        return _late_chunk_embed(full_text, chunks, model, tokenizer)
    except Exception as e:
        logger.warning("Late chunking failed, falling back to standard: %s", e)
        return None


def _load_late_model(cfg: Any) -> tuple[Any, Any]:
    """Load the transformers model and tokenizer for late chunking."""
    global _late_model, _late_tokenizer
    if _late_model is not None:
        return _late_model, _late_tokenizer

    from transformers import AutoModel, AutoTokenizer

    logger.info("Loading late chunking model: %s", cfg.name)
    _late_tokenizer = AutoTokenizer.from_pretrained(cfg.name, trust_remote_code=True)
    _late_model = AutoModel.from_pretrained(cfg.name, trust_remote_code=True)
    _late_model.eval()
    logger.info("Late chunking model loaded")
    return _late_model, _late_tokenizer


def _late_chunk_embed(
    full_text: str,
    chunks: list[Chunk],
    model: Any,
    tokenizer: Any,
) -> list[np.ndarray]:
    """Run late chunking via PyTorch transformers: encode full doc, pool per span."""
    import torch

    inputs = tokenizer(
        full_text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=8192,
    )
    offsets_tensor = inputs.pop("offset_mapping", None)
    with torch.no_grad():
        outputs = model(**inputs)
    token_embeddings = outputs.last_hidden_state[0].numpy().astype(np.float32)

    if offsets_tensor is not None:
        offsets = [(int(s), int(e)) for s, e in offsets_tensor[0].tolist()]
        return pool_token_spans(token_embeddings, offsets, full_text, chunks)

    # Fallback when fast tokenizer offsets are unavailable
    doc_mean = token_embeddings.mean(axis=0)
    norm = float(np.linalg.norm(doc_mean))
    if norm > 0.0:
        doc_mean = doc_mean / norm
    return [doc_mean.astype(np.float32) for _ in chunks]
