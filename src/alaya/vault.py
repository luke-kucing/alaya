"""Vault path utilities, frontmatter parsing, and shared scan constants."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Canonical wikilink regex: captures note target, stripping optional #heading and |alias.
WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_FM_OPEN_RE = re.compile(r"\A---[ \t]*\r?\n")
_FM_CLOSE_RE = re.compile(r"\r?\n---[ \t]*(?=\r?\n|\Z)")


_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def heading_lines(lines: list[str], level: int = 2) -> list[tuple[int, str]]:
    """Return (line_index, heading_text) for each real ATX heading of exactly `level`.

    Lines inside fenced code blocks (``` or ~~~) are not headings. An unclosed
    fence runs to EOF. A closing fence uses the same char and is at least as long.
    """
    marker = "#" * level + " "
    out: list[tuple[int, str]] = []
    fence = ""
    for i, line in enumerate(lines):
        m = _FENCE_RE.match(line.rstrip("\r\n"))
        if fence:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not m.group(2).strip():
                fence = ""
        elif m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            fence = m.group(1)
        elif line.startswith(marker):
            out.append((i, line[len(marker):].strip()))
    return out


def extract_wikilinks(content: str, *, strip_folder: bool = False) -> list[str]:
    """Extract normalized wikilink targets from Markdown *content*.

    Strips ``#heading`` anchors and ``|alias`` display text. When *strip_folder*
    is True (Obsidian filename-based links), also strips any leading ``folder/``
    path prefix so ``[[sub/Target#Sec|alias]]`` yields ``Target``.
    """
    targets: list[str] = []
    for match in WIKILINK_RE.finditer(content):
        target = match.group(1).strip()
        if strip_folder and "/" in target:
            target = target.rsplit("/", 1)[-1].strip()
        if target:
            targets.append(target)
    return targets


def _wikilink_path(target: str) -> str:
    return target.split("|", 1)[0].split("#", 1)[0].strip().strip("/")


def wikilink_stem(target: str) -> str:
    """Lowercased filename stem of a wikilink target: ``sub/Plan#H|a`` -> ``plan``."""
    return _wikilink_path(target).rsplit("/", 1)[-1].strip().lower()


def pick_wikilink_path(target: str, candidates: list[str]) -> str | None:
    """Obsidian resolution of *target* among same-stem *candidates* (rel paths, shortest first).

    A folder-qualified target prefers a path-suffix match (case-insensitive);
    otherwise, as Obsidian does, the shortest path wins.
    """
    want = _wikilink_path(target).lower()
    if "/" in want:
        for rel in candidates:
            low = rel[:-3].lower()
            if low == want or low.endswith("/" + want):
                return rel
    return candidates[0] if candidates else None


def resolve_filename_links(
    links: dict[str, set[str]], candidates_for,
) -> dict[str, set[str]]:
    """Map each note's raw wikilink targets to resolved rel paths (Obsidian rules); unresolved targets stay raw.

    *candidates_for(stem)* returns same-stem rel paths, shortest first.
    """
    out: dict[str, set[str]] = {}
    for src, targets in links.items():
        out[src] = {
            pick_wikilink_path(t, candidates_for(wikilink_stem(t))) or t for t in targets
        }
    return out


def stem_groups(paths) -> "callable":
    """Return candidates_for(stem) over *paths*, grouped by lowercase stem, shortest first."""
    groups: dict[str, list[str]] = {}
    for p in sorted(paths, key=lambda r: (len(r), r)):
        groups.setdefault(p.rsplit("/", 1)[-1][:-3].lower(), []).append(p)
    return lambda stem: groups.get(stem, [])


def wikilink_prefix_pattern(key: str) -> re.Pattern[str]:
    """Match the ``[[<key>`` prefix of exact, aliased, and heading wikilinks."""
    return re.compile(r"\[\[" + re.escape(key) + r"(?=[|#\]])")


def slugify(text: str, *, max_length: int = 80, default: str = "") -> str:
    """Convert *text* to a filename-safe slug capped at *max_length* characters."""
    slug = text.lower().strip()
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"[\s_]+", "-", slug)
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    if max_length > 0:
        slug = slug[:max_length].rstrip("-")
    return slug or default


def set_frontmatter_field(content: str, key: str, value: Any) -> str:
    """Set *key* in YAML frontmatter without re-parsing or clobbering other lines.

    Serializes *value* as JSON (valid YAML flow syntax for scalars, lists, and
    dicts) so colons, quotes, and newlines never corrupt frontmatter or inject
    keys. Preserves all other frontmatter lines verbatim, even if malformed.
    """
    line = f"{key}: {json.dumps(value, ensure_ascii=False)}\n"
    open_m = _FM_OPEN_RE.match(content)
    if not open_m:
        return f"---\n{line}---\n\n{content}"

    close_m = _FM_CLOSE_RE.search(content, open_m.end() - 1)
    if not close_m:
        return f"---\n{line}---\n\n{content}"

    if close_m.start() < open_m.end():
        # Empty frontmatter block: ---\n---
        return f"---\n{line}{content[open_m.end():]}"

    fm_lines = content[open_m.end():close_m.start() + 1].splitlines(keepends=True)
    after = content[close_m.start() + 1:]
    kept: list[str] = []
    skipping = False
    placed = False
    for existing in fm_lines:
        if existing.startswith(f"{key}:"):
            skipping = True
            if not placed:  # replace in place at the first occurrence
                kept.append(line)
                placed = True
            continue
        # A replaced block value continues on indented or "- " list lines.
        if skipping and existing[:1] in (" ", "\t", "-"):
            continue
        skipping = False
        kept.append(existing)
    return "---\n" + "".join(kept) + ("" if placed else line) + after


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
    except yaml.YAMLError:
        # Hand-written lines like ``title: Meeting: Q3 plan`` break YAML; quote
        # bare top-level values and retry before giving up on list fields.
        try:
            parsed = yaml.safe_load(_FM_BARE_VALUE_RE.sub(_quote_bare_value, fm_block))
        except yaml.YAMLError:
            return _fallback_frontmatter(fm_block), body
    if not isinstance(parsed, dict):
        return {}, body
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


# Top-level ``key: value`` whose value is not already quoted, flow, or block scalar.
_FM_BARE_VALUE_RE = re.compile(r"^([^\s#-][^:\n]*):[ \t]+([^\s\"'\[{|>][^\n]*?)[ \t\r]*$", re.M)


def _quote_bare_value(m: re.Match[str]) -> str:
    val = m.group(2).replace("\\", "\\\\").replace('"', '\\"')
    return f'{m.group(1)}: "{val}"'


def _fallback_frontmatter(fm_block: str) -> dict[str, Any]:
    """Line-split parse for YAML that even quoting can't fix; keeps block lists."""
    result: dict[str, Any] = {}
    list_key = ""
    for line in fm_block.splitlines():
        if list_key and line[:1] in (" ", "\t", "-"):
            item = line.strip()
            if item.startswith("-"):
                item = item[1:].strip()
            if item:
                result[list_key].append(_fallback_item(item))
            continue
        list_key = ""
        key, sep, val = line.partition(":")
        key, val = key.strip(), val.strip()
        if sep and key:
            if not val:
                result[key] = []
            elif val[0] in "[{":  # one-line flow list/dict, as set_frontmatter_field writes
                result[key] = _fallback_item(val)
            else:
                result[key] = _yaml_unquote(val)
            list_key = "" if val else key
    return {k: v if v != [] else "" for k, v in result.items()}


def _fallback_item(item: str) -> Any:
    try:
        val = yaml.safe_load(item)
    except yaml.YAMLError:
        val = None
    return val if isinstance(val, (list, dict)) else _yaml_unquote(item)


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
