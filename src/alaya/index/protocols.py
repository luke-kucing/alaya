"""Modular protocols for Alaya's retrieval, graph, sparse, and LLM layers.

Just as ``alaya.backend.protocol.VaultBackend`` decouples tools from zk vs.
Obsidian, these protocols decouple retrieval and memory consolidation from any
single storage engine (LanceDB, Qdrant, SQLite) or model runtime (fastembed,
Ollama, llama.cpp, oMLX, vLLM).
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class VectorStore(Protocol):
    """Protocol for an embedded or remote vector + full-text chunk store."""

    def count(self) -> int:
        """Return total indexed chunks."""
        ...

    def upsert_note(self, path: str, chunks: list[Any], embeddings: list[np.ndarray]) -> None:
        """Replace all chunks for *path* with *chunks* and *embeddings*."""
        ...

    def delete_note(self, path: str) -> None:
        """Delete all indexed chunks belonging to *path*."""
        ...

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
        """Hybrid semantic + lexical search returning ranked chunk dicts."""
        ...

    def vector_search(self, query_embedding: np.ndarray, limit: int = 10) -> list[dict]:
        """Pure vector similarity search."""
        ...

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
        """Pure lexical / BM25 search."""
        ...

    def get_indexed_paths(self) -> set[str]:
        """Return all note paths currently indexed."""
        ...

    def take_needs_reindex(self) -> bool:
        """Return True once if the store requires a full reindex."""
        ...

    def mark_index_current(self) -> None:
        """Record that the index matches the current schema/format."""
        ...


@runtime_checkable
class GraphStore(Protocol):
    """Protocol for a bi-temporal knowledge graph store with PPR traversal."""

    def upsert_note_graph(
        self,
        path: str,
        *,
        title: str,
        links: list[str] | None = None,
        tags: list[str] | None = None,
        supersedes: list[str] | None = None,
        relations: list[dict[str, Any]] | None = None,
        valid_from: str | None = None,
        valid_to: str | None = None,
        valid_from_chapter: int | None = None,
        valid_to_chapter: int | None = None,
        revealed_at_chapter: int | None = None,
    ) -> None:
        """Replace all graph nodes/edges originating from *path*."""
        ...

    def delete_note(self, path: str) -> None:
        """Remove all edges originating from *path*."""
        ...

    def add_relations(self, source_path: str, relations: list[dict[str, Any]]) -> int:
        """Append typed bi-temporal relation edges attributed to *source_path*."""
        ...

    def invalidate_edge(
        self,
        src: str,
        relation: str,
        dst: str,
        *,
        valid_to: str | None = None,
        valid_to_chapter: int | None = None,
    ) -> int:
        """Mark matching edges invalid as of *valid_to* / *valid_to_chapter*."""
        ...

    def neighbors(
        self,
        node_id: str,
        *,
        hops: int = 1,
        max_chapter: int | None = None,
        as_of: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return valid edges within *hops* of *node_id*."""
        ...

    def ppr_search(
        self,
        seed_paths: list[str],
        *,
        seed_terms: list[str] | None = None,
        seed_weights: list[float] | None = None,
        max_chapter: int | None = None,
        as_of: str | None = None,
        limit: int = 10,
        damping: float = 0.85,
    ) -> list[dict[str, Any]]:
        """Run time-gated Personalized PageRank and return top note paths with scores."""
        ...

    def stats(self) -> dict[str, int]:
        """Return node and edge counts."""
        ...

    def clear(self) -> None:
        """Drop all graph data (used on full reindex)."""
        ...


@runtime_checkable
class SparseEncoder(Protocol):
    """Protocol for learned sparse encoders (miniCOIL, SPLADE, BM42)."""

    def encode_documents(self, texts: list[str]) -> list[dict[int, float]]:
        """Encode documents into sparse {term_id: weight} mappings."""
        ...

    def encode_query(self, query: str) -> dict[int, float]:
        """Encode a query into a sparse {term_id: weight} mapping."""
        ...


@runtime_checkable
class LLMBackend(Protocol):
    """Protocol for an optional local or remote LLM used for sleep-time consolidation."""

    model: str
    max_context_tokens: int

    def available(self) -> bool:
        """Return True if the LLM endpoint is configured and reachable."""
        ...

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        max_tokens: int = 2048,
        temperature: float = 0.1,
    ) -> str:
        """Run a chat completion and return the assistant message content."""
        ...
