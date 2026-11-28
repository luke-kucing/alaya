"""Contextual retrieval: prepend chunk context at index time.

Inspired by Anthropic's contextual retrieval technique. Each chunk gets
a context prefix that situates it within its parent document, improving
retrieval accuracy by up to 49% (Anthropic benchmarks).

This implementation uses metadata-based context (no LLM call):
- Note title and directory for topical grounding
- Tags for semantic categorization
- Section header (if the chunk came from a section) for structural context
"""
from __future__ import annotations

from dataclasses import replace

from alaya.index.embedder import Chunk


def add_chunk_context(chunks: list[Chunk]) -> list[Chunk]:
    """Prepend contextual metadata to each chunk's text.

    The context prefix helps the embedding model understand what the chunk
    is about even when the chunk text alone is ambiguous. This is especially
    useful for chunks that begin mid-paragraph or reference things defined
    elsewhere in the note.
    """
    contextualized = []
    for chunk in chunks:
        prefix = _build_context_prefix(chunk)
        # replace() keeps every other field, note_type included.
        contextualized.append(replace(chunk, text=prefix + chunk.text))
    return contextualized


def _build_context_prefix(chunk: Chunk) -> str:
    """Build a context prefix from chunk metadata."""
    parts = []

    if chunk.title:
        parts.append(f"From note: {chunk.title}")

    if chunk.directory:
        parts.append(f"Directory: {chunk.directory}")

    if chunk.modified_date:
        parts.append(f"Date: {chunk.modified_date}")

    if chunk.tags:
        parts.append(f"Tags: {', '.join(chunk.tags)}")

    # Use explicit section metadata from SectionChunker/DailyNoteChunker, or fall back
    # to parsing a leading markdown heading when chunks were built directly.
    section = getattr(chunk, "section", "") or ""
    if not section:
        lines = chunk.text.split("\n", 1)
        if lines and lines[0].startswith(("## ", "### ")):
            section = lines[0].lstrip("#").strip()
    if section:
        parts.append(f"Section: {section}")

    if not parts:
        return ""

    return " | ".join(parts) + "\n\n"


_PREFIX_LABELS = ("From note: ", "Directory: ", "Date: ", "Tags: ", "Section: ")


def strip_context_prefix(text: str) -> str:
    """Inverse of add_chunk_context: the chunk text as written in the note."""
    head, sep, rest = text.partition("\n\n")
    return rest if sep and head.startswith(_PREFIX_LABELS) else text
