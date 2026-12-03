"""Pluggable chunking strategies for note indexing."""
from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from alaya.index.embedder import Chunk
from alaya.vault import heading_lines, parse_note


@dataclass
class ChunkConfig:
    # 384 estimated tokens (~430-480 WordPiece tokens after contextual prefix) fits cleanly
    # inside 512-token embedders/cross-encoders without silent tail truncation.
    max_tokens: int = 384
    overlap_tokens: int = 50
    min_chunk_tokens: int = 30


def _approx_tokens(text: str) -> int:
    """Approximate token count: 1 word ≈ 1.3 tokens, floored at ~6 chars per token.

    The char floor only bites on whitespace-poor text (base64, minified code), which
    the word count alone would call one token.
    """
    return int(max(len(text.split()) * 1.3, len(text) / 6))


# Embedder-safe ceiling for fenced code blocks, which stay atomic below this cap.
# Prose paragraphs above max_tokens are always split so no chunk silently overflows
# 512-token models or spikes attention memory (#190).
_HARD_CAP_TOKENS = 1024


def _bound_paragraphs(paragraphs: list[str], max_tokens: int) -> list[str]:
    """Split oversized paragraphs into max_tokens pieces: by line, then by width.

    Fenced code blocks stay atomic up to _HARD_CAP_TOKENS; prose paragraphs are
    bounded at max_tokens (or _HARD_CAP_TOKENS if smaller).
    """
    code_cap = max(_HARD_CAP_TOKENS, max_tokens)
    width = max(16, max_tokens * 4)  # chars; within max_tokens by either estimate
    out: list[str] = []
    for para in paragraphs:
        is_code = para.lstrip().startswith("```")
        cap = code_cap if is_code else max_tokens
        if _approx_tokens(para) <= cap:
            out.append(para)
            continue
        lines: list[str] = []
        for line in para.splitlines():
            if _approx_tokens(line) <= max_tokens:
                lines.append(line)
            else:
                lines += textwrap.wrap(line, width=width, break_long_words=True, break_on_hyphens=False)
        part: list[str] = []
        for line in lines:
            if part and _approx_tokens("\n".join([*part, line])) > max_tokens:
                out.append("\n".join(part))
                part = []
            part.append(line)
        if part:
            out.append("\n".join(part))
    return out


def _make_chunk(
    path: str, text: str, idx: int, title: str, tags: list[str], date: str,
    note_type: str = "", section: str = "",
) -> Chunk:
    directory = path.split("/")[0] if "/" in path else ""
    return Chunk(
        path=path,
        title=title,
        tags=tags,
        directory=directory,
        modified_date=date,
        chunk_index=idx,
        text=text.strip(),
        note_type=note_type,
        section=section,
    )


class ChunkingStrategy(Protocol):
    def chunk(self, path: str, content: str, config: ChunkConfig) -> list[Chunk]: ...


class SectionChunker:
    """Split on ## headers. Sub-split long sections on paragraph boundaries."""

    def chunk(self, path: str, content: str, config: ChunkConfig) -> list[Chunk]:
        note = parse_note(content)
        title = note.title or Path(path).stem
        lines = note.body.splitlines()

        raw_sections: list[tuple[str, list[str]]] = []
        current_header = ""
        current_lines: list[str] = []

        headings = dict(heading_lines(lines))
        for i, line in enumerate(lines):
            if i in headings:
                if current_lines and "".join(current_lines).strip():
                    raw_sections.append((current_header, current_lines))
                current_header = headings[i]
                current_lines = []
            else:
                current_lines.append(line)

        if current_lines and "".join(current_lines).strip():
            raw_sections.append((current_header, current_lines))

        if not raw_sections:
            return [_make_chunk(path, content.strip(), 0, title, note.tags, note.date, note.extra.get("type", ""))]

        chunks: list[Chunk] = []
        idx = 0
        for header, section_lines in raw_sections:
            text = "\n".join(section_lines).strip()
            if not text:
                continue
            prefix = f"{header}\n" if header else ""
            full_text = f"{prefix}{text}"

            if _approx_tokens(full_text) > config.max_tokens:
                sub_chunks = _split_on_paragraphs(full_text, config)
                for sub in sub_chunks:
                    chunks.append(_make_chunk(path, sub, idx, title, note.tags, note.date, note.extra.get("type", ""), section=header))
                    idx += 1
            else:
                chunks.append(_make_chunk(path, full_text, idx, title, note.tags, note.date, note.extra.get("type", ""), section=header))
                idx += 1

        return chunks or [_make_chunk(path, content.strip(), 0, title, note.tags, note.date, note.extra.get("type", ""))]


class SlidingWindowChunker:
    """Fixed-size token window with overlap. No structural awareness."""

    def chunk(self, path: str, content: str, config: ChunkConfig) -> list[Chunk]:
        note = parse_note(content)
        title = note.title or Path(path).stem
        words = note.body.split()

        if not words:
            return [_make_chunk(path, content.strip(), 0, title, note.tags, note.date, note.extra.get("type", ""))]

        # Convert token limits to approximate word counts
        window = max(1, int(config.max_tokens / 1.3))
        overlap = max(0, int(config.overlap_tokens / 1.3))
        step = max(1, window - overlap)

        chunks: list[Chunk] = []
        start = 0
        idx = 0
        while start < len(words):
            end = min(start + window, len(words))
            text = " ".join(words[start:end])
            if _approx_tokens(text) >= config.min_chunk_tokens or not chunks:
                chunks.append(_make_chunk(path, text, idx, title, note.tags, note.date, note.extra.get("type", "")))
                idx += 1
            start += step

        return chunks


class SemanticChunker:
    """Split on paragraph boundaries; merge short paragraphs; respect code blocks."""

    def chunk(self, path: str, content: str, config: ChunkConfig) -> list[Chunk]:
        note = parse_note(content)
        title = note.title or Path(path).stem
        paragraphs = _bound_paragraphs(_extract_paragraphs(note.body), config.max_tokens)

        if not paragraphs:
            return [_make_chunk(path, content.strip(), 0, title, note.tags, note.date, note.extra.get("type", ""))]

        # Merge short paragraphs up to max_tokens
        merged: list[str] = []
        current_parts: list[str] = []
        current_tokens = 0

        for para in paragraphs:
            tokens = _approx_tokens(para)
            if current_tokens + tokens > config.max_tokens and current_parts:
                merged.append("\n\n".join(current_parts))
                current_parts = [para]
                current_tokens = tokens
            else:
                current_parts.append(para)
                current_tokens += tokens

        if current_parts:
            merged.append("\n\n".join(current_parts))

        chunks = [
            _make_chunk(path, text, idx, title, note.tags, note.date, note.extra.get("type", ""))
            for idx, text in enumerate(merged)
            if text.strip()
        ]
        return chunks or [_make_chunk(path, content.strip(), 0, title, note.tags, note.date, note.extra.get("type", ""))]


class DailyNoteChunker:
    """Split on ### sub-headers (date entries). Each entry is one chunk."""

    def chunk(self, path: str, content: str, config: ChunkConfig) -> list[Chunk]:
        note = parse_note(content)
        title = note.title or Path(path).stem
        lines = note.body.splitlines()

        raw_sections: list[tuple[str, list[str]]] = []
        current_header = ""
        current_lines: list[str] = []

        headings = dict(heading_lines(lines, 3))
        for i, line in enumerate(lines):
            if i in headings:
                if current_lines and "".join(current_lines).strip():
                    raw_sections.append((current_header, current_lines))
                current_header = headings[i]
                current_lines = []
            else:
                current_lines.append(line)

        if current_lines and "".join(current_lines).strip():
            raw_sections.append((current_header, current_lines))

        if not raw_sections:
            return [_make_chunk(path, content.strip(), 0, title, note.tags, note.date, note.extra.get("type", ""))]

        chunks = []
        idx = 0
        for header, section_lines in raw_sections:
            text = "\n".join(section_lines).strip()
            if not text:
                continue
            full_text = f"{header}\n{text}" if header else text
            if _approx_tokens(full_text) > config.max_tokens:
                for sub in _split_on_paragraphs(full_text, config):
                    chunks.append(_make_chunk(path, sub, idx, title, note.tags, note.date, note.extra.get("type", ""), section=header))
                    idx += 1
            else:
                chunks.append(_make_chunk(path, full_text, idx, title, note.tags, note.date, note.extra.get("type", ""), section=header))
                idx += 1

        return chunks or [_make_chunk(path, content.strip(), 0, title, note.tags, note.date, note.extra.get("type", ""))]


def select_strategy(path: str, content: str, daily_dir: str = "daily") -> ChunkingStrategy:
    """Choose the best chunking strategy based on path and content."""
    directory = path.split("/")[0] if "/" in path else ""
    if directory == daily_dir:
        return DailyNoteChunker()
    note = parse_note(content)
    if "## " in note.body:
        return SectionChunker()
    # SemanticChunker splits on paragraph boundaries with code block awareness,
    # producing better chunks than the naive sliding window for prose-heavy notes.
    return SemanticChunker()


# --- helpers ---

def _split_on_paragraphs(text: str, config: ChunkConfig) -> list[str]:
    """Sub-split a text block on blank lines to stay under max_tokens."""
    paragraphs = _bound_paragraphs(_extract_paragraphs(text), config.max_tokens)
    result: list[str] = []
    current_parts: list[str] = []
    current_tokens = 0

    for para in paragraphs:
        tokens = _approx_tokens(para)
        if current_tokens + tokens > config.max_tokens and current_parts:
            result.append("\n\n".join(current_parts))
            current_parts = [para]
            current_tokens = tokens
        else:
            current_parts.append(para)
            current_tokens += tokens

    if current_parts:
        result.append("\n\n".join(current_parts))

    return result or [text]


def _extract_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs, keeping code blocks atomic."""
    paragraphs: list[str] = []
    current_lines: list[str] = []
    in_code_block = False

    for line in text.splitlines():
        if line.startswith("```"):
            in_code_block = not in_code_block
            current_lines.append(line)
            continue

        if in_code_block:
            current_lines.append(line)
            continue

        if line.strip() == "" and current_lines:
            block = "\n".join(current_lines).strip()
            if block:
                paragraphs.append(block)
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        block = "\n".join(current_lines).strip()
        if block:
            paragraphs.append(block)

    return paragraphs
