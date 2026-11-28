"""Vault path utilities shared across tools."""
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class NoteMeta:
    title: str
    date: str
    tags: list[str]
    extra: dict[str, str]
    body: str


def parse_note(content: str) -> NoteMeta:
    """Parse frontmatter + inline tags from note content."""
    raw_meta: dict[str, str] = {}
    body = content

    if content.startswith("---"):
        end = content.find("\n---", 3)
        if end != -1:
            fm_block = content[3:end].strip()
            body = content[end + 4:].lstrip("\n")
            for line in fm_block.splitlines():
                if ":" in line:
                    key, _, val = line.partition(":")
                    raw_meta[key.strip()] = val.strip()

    title = _yaml_unquote(raw_meta.pop("title", ""))
    date = _yaml_unquote(raw_meta.pop("date", ""))
    tags_raw = raw_meta.pop("tags", "")

    if tags_raw:
        tags = tags_raw.split()
    else:
        tags = _parse_inline_tags(body)

    return NoteMeta(title=title, date=date, tags=tags, extra=raw_meta, body=body)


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


# Top-level vault directories to skip during full-vault scans.
_SKIP_DIRS = {".zk", ".obsidian", ".git", ".venv", "__pycache__", ".trash"}


def iter_vault_md(vault: Path):
    """Yield .md files in vault, skipping tooling directories and unreadable files."""
    for md_file in vault.rglob("*.md"):
        if any(part in _SKIP_DIRS for part in md_file.relative_to(vault).parts):
            continue
        yield md_file


def resolve_note_path(relative: str, vault: Path) -> Path:
    """Resolve a relative note path inside the vault.

    Raises ValueError if the path escapes the vault root (traversal attempt).
    """
    resolved = (vault / relative).resolve()
    try:
        resolved.relative_to(vault.resolve())
    except ValueError:
        raise ValueError(f"Path '{relative}' escapes vault root")
    return resolved
