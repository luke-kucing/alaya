"""Vault path utilities, frontmatter parsing, and shared scan constants."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class NoteMeta:
    title: str
    date: str
    tags: list[str]
    extra: dict[str, Any]
    body: str


def parse_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter from note content and return ``(meta_dict, body)``.

    Uses ``yaml.safe_load`` so standard Obsidian/zk YAML lists (block and flow),
    quoted scalars, and nested metadata (e.g. ``relations:``) are all handled
    consistently. Falls back to simple key:value splitting only if YAML is malformed.
    """
    if not content.startswith("---"):
        return {}, content
    end = content.find("\n---", 3)
    if end == -1:
        return {}, content
    fm_block = content[3:end].strip()
    body = content[end + 4:].lstrip("\n")
    if not fm_block:
        return {}, body
    try:
        parsed = yaml.safe_load(fm_block)
        if isinstance(parsed, dict):
            result: dict[str, Any] = {}
            for key, val in parsed.items():
                k = str(key)
                if isinstance(val, (list, dict)):
                    result[k] = val
                elif val is None:
                    result[k] = ""
                else:
                    result[k] = str(val)
            return result, body
        return {}, body
    except yaml.YAMLError:
        # Fallback for mildly malformed frontmatter lines
        fallback: dict[str, Any] = {}
        for line in fm_block.splitlines():
            if ":" in line:
                key, _, val = line.partition(":")
                fallback[key.strip()] = _yaml_unquote(val.strip())
        return fallback, body


def parse_note(content: str) -> NoteMeta:
    """Parse frontmatter + inline tags from note content."""
    raw_meta, body = parse_frontmatter(content)
    meta = dict(raw_meta)

    title = _yaml_unquote(str(meta.pop("title", "")))
    date = _yaml_unquote(str(meta.pop("date", "")))
    tags_raw = meta.pop("tags", None)

    if isinstance(tags_raw, list):
        tags = [str(t).lstrip("#").strip() for t in tags_raw if str(t).strip()]
    elif isinstance(tags_raw, str) and tags_raw.strip():
        tags = [t.lstrip("#") for t in tags_raw.split() if t.strip()]
    else:
        tags = _parse_inline_tags(body)

    return NoteMeta(title=title, date=date, tags=tags, extra=meta, body=body)


_YAML_NEEDS_QUOTING = re.compile(r"[:\#{}\[\],>|&*!?'\"\\`@\n]|^[ \t]|[ \t]$")


def _yaml_quote(val: str) -> str:
    """Quote a YAML value if it contains special characters."""
    if _YAML_NEEDS_QUOTING.search(val):
        escaped = val.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return val


def _yaml_unquote(val: str) -> str:
    """Inverse of _yaml_quote for a single-line scalar ('...' or "...")."""
    if len(val) >= 2 and val[0] == val[-1] == '"':
        return re.sub(r"\\(.)", r"\1", val[1:-1])
    if len(val) >= 2 and val[0] == val[-1] == "'":
        return val[1:-1].replace("''", "'")
    return val


def render_frontmatter(meta: dict) -> str:
    """Render a dict back to a YAML frontmatter block."""
    lines = ["---"]
    for key, val in meta.items():
        if val:
            lines.append(f"{key}: {_yaml_quote(str(val))}")
        else:
            lines.append(f"{key}:")
    lines.append("---\n")
    return "\n".join(lines)


_MAX_TAG_LINE_LEN = 500
_MAX_TAGS = 50


def _parse_inline_tags(body: str) -> list[str]:
    """Extract #hashtags from the first non-empty tag line.

    Lines longer than _MAX_TAG_LINE_LEN are skipped to avoid regex performance
    issues. Returns at most _MAX_TAGS tags.
    """
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped) > _MAX_TAG_LINE_LEN:
            break
        tags = re.findall(r"#([\w-]+)", stripped)
        # re.fullmatch avoids catastrophic backtracking from the repeated group
        if tags and re.fullmatch(r"(#[\w-]+ *)+", stripped):
            return tags[:_MAX_TAGS]
        break
    return []


# Single source of truth for vault scan skip directories and ingestible suffixes.
_SKIP_DIRS: frozenset[str] = frozenset({".zk", ".obsidian", ".git", ".venv", "__pycache__", ".trash"})
_INGESTIBLE_SUFFIXES: frozenset[str] = frozenset({".pdf", ".md", ".txt"})


def iter_vault_md(vault: Path):
    """Yield .md files in vault, skipping tooling directories and unreadable files."""
    for md_file in vault.rglob("*.md"):
        if any(part in _SKIP_DIRS for part in md_file.relative_to(vault).parts):
            continue
        yield md_file


def resolve_note_path(relative: str, vault: Path, *, allow_dir: bool = False) -> Path:
    """Resolve a relative note path inside the vault with traversal and tooling guards.

    Raises ValueError if the path escapes the vault root, passes through a
    protected tooling directory (``.git``, ``.zk``, ``.obsidian``, etc.), or
    does not end in ``.md`` (unless *allow_dir* is True).
    """
    vault_root = vault.resolve()
    resolved = (vault / relative).resolve()
    try:
        rel = resolved.relative_to(vault_root)
    except ValueError:
        raise ValueError(f"Path '{relative}' escapes vault root")

    if any(part in _SKIP_DIRS for part in rel.parts):
        raise ValueError(f"Path '{relative}' targets a protected vault directory")

    if not allow_dir and resolved.suffix.lower() != ".md":
        raise ValueError(f"Path '{relative}' must be a Markdown (.md) note")

    return resolved
