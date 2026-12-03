"""VaultMetadataCache: in-memory metadata index for vault notes.

Eliminates redundant O(N) filesystem scans by caching frontmatter,
tags, wikilinks, and secondary lookup indices. Thread-safe and
invalidatable per-file for use with the file watcher.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from alaya.vault import (
    _SKIP_DIRS,
    extract_wikilinks,
    parse_frontmatter,
    pick_wikilink_path,
    wikilink_stem,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CachedNote:
    path: str
    title: str
    date: str
    tags: list[str]
    outlinks: set[str]  # folder-stripped stems (graph tools key on these)
    stem: str
    mtime: float
    links: set[str]  # raw targets, folder kept, resolved at query time


class VaultMetadataCache:
    """In-memory metadata cache for all .md files in a vault.

    Lazily warmed on first access. Thread-safe via RLock.
    """

    def __init__(self, vault: Path, skip_dirs: frozenset[str] = _SKIP_DIRS) -> None:
        self._vault = vault
        self._skip_dirs = skip_dirs
        self._notes: dict[str, CachedNote] = {}
        self._title_index: dict[str, list[str]] = {}  # lowercase title -> rel paths
        self._stem_index: dict[str, list[str]] = {}   # lowercase stem -> rel paths, shortest first
        self._warmed = False
        self._lock = threading.RLock()

    # -- Lazy init --

    def _ensure_warm(self) -> None:
        if self._warmed:
            return
        with self._lock:
            if not self._warmed:
                self.warm()

    def warm(self) -> None:
        """Scan the full vault and populate the cache."""
        notes: dict[str, CachedNote] = {}
        title_idx: dict[str, list[str]] = {}
        stem_idx: dict[str, list[str]] = {}

        for md_file in self._vault.rglob("*.md"):
            try:
                rel = str(md_file.relative_to(self._vault))
            except ValueError:
                continue
            if any(part in self._skip_dirs for part in Path(rel).parts):
                continue
            entry = self._read_note(md_file, rel)
            if entry is None:
                continue
            notes[rel] = entry
            title_idx.setdefault(entry.title.lower(), []).append(rel)
            stem_idx.setdefault(entry.stem.lower(), []).append(rel)

        for paths in (*title_idx.values(), *stem_idx.values()):
            paths.sort(key=lambda r: (len(r), r))

        with self._lock:
            self._notes = notes
            self._title_index = title_idx
            self._stem_index = stem_idx
            self._warmed = True

        logger.info("VaultMetadataCache warmed: %d notes", len(notes))

    # -- Single-file mutation --

    def invalidate(self, relative_path: str) -> None:
        """Re-read a single file and update cache + indices."""
        md_file = self._vault / relative_path
        with self._lock:
            # Remove old entry first
            self._remove_from_indices(relative_path)
            if md_file.exists():
                entry = self._read_note(md_file, relative_path)
                if entry is not None:
                    self._notes[relative_path] = entry
                    for idx, key in ((self._title_index, entry.title.lower()),
                                     (self._stem_index, entry.stem.lower())):
                        idx.setdefault(key, []).append(relative_path)
                        idx[key].sort(key=lambda r: (len(r), r))

    def remove(self, relative_path: str) -> None:
        """Remove a file from the cache."""
        with self._lock:
            self._remove_from_indices(relative_path)

    def _remove_from_indices(self, relative_path: str) -> None:
        """Remove a path from all indices. Caller must hold _lock."""
        old = self._notes.pop(relative_path, None)
        if old is None:
            return
        # Drop only this path so the next candidate takes over
        for idx, key in ((self._title_index, old.title.lower()),
                         (self._stem_index, old.stem.lower())):
            paths = idx.get(key, [])
            if relative_path in paths:
                paths.remove(relative_path)
            if not paths:
                idx.pop(key, None)

    # -- Accessors --

    def iter_notes(self) -> list[CachedNote]:
        """Return a snapshot list of all cached notes."""
        self._ensure_warm()
        with self._lock:
            return list(self._notes.values())

    def get_meta(self, relative_path: str) -> CachedNote | None:
        self._ensure_warm()
        with self._lock:
            return self._notes.get(relative_path)

    def title_candidates(self, title: str) -> list[str]:
        """All paths with this title (case-insensitive), shortest first."""
        self._ensure_warm()
        with self._lock:
            return list(self._title_index.get(title.lower(), []))

    def stem_candidates(self, stem: str) -> list[str]:
        """All paths with this filename stem (case-insensitive), shortest first."""
        self._ensure_warm()
        with self._lock:
            return list(self._stem_index.get(stem.lower(), []))

    def title_to_path(self, title: str) -> str | None:
        """Lookup by title (case-insensitive); first candidate."""
        return next(iter(self.title_candidates(title)), None)

    def stem_to_path(self, stem: str) -> str | None:
        """Lookup by filename stem (case-insensitive); shortest path."""
        return next(iter(self.stem_candidates(stem)), None)

    def get_outlinks(self, relative_path: str) -> set[str]:
        """Return the raw wikilink targets (folder kept, no #heading/|alias) of a note."""
        self._ensure_warm()
        with self._lock:
            entry = self._notes.get(relative_path)
            return set(entry.links) if entry else set()

    def get_inlinks(self, relative_path: str) -> list[str]:
        """Return paths of notes with a wikilink that resolves to relative_path."""
        self._ensure_warm()
        stem = Path(relative_path).stem.lower()
        with self._lock:
            rels = list(self._stem_index.get(stem, []))
            return [
                n.path for n in self._notes.values()
                if n.path != relative_path and any(
                    wikilink_stem(link) == stem and pick_wikilink_path(link, rels) == relative_path
                    for link in n.links
                )
            ]

    def all_tags(self) -> dict[str, int]:
        """Return {tag: count} across the entire vault."""
        self._ensure_warm()
        counts: dict[str, int] = {}
        with self._lock:
            for entry in self._notes.values():
                for tag in entry.tags:
                    counts[tag] = counts.get(tag, 0) + 1
        return counts

    def dir_counts(self) -> dict[str, int]:
        """Return {top_dir: note_count}."""
        self._ensure_warm()
        counts: dict[str, int] = {}
        with self._lock:
            for entry in self._notes.values():
                parts = Path(entry.path).parts
                top = parts[0] if len(parts) > 1 else "(root)"
                counts[top] = counts.get(top, 0) + 1
        return counts

    # -- Internal --

    def _read_note(self, md_file: Path, rel: str) -> CachedNote | None:
        """Read and parse a single .md file. Returns None on error."""
        try:
            content = md_file.read_text()
            mtime = md_file.stat().st_mtime
        except OSError:
            return None

        meta = _parse_frontmatter(content)
        title = meta.get("title", "") or md_file.stem
        date = meta.get("date", "")
        tags = _extract_tags(meta, content)
        outlinks = set(extract_wikilinks(content, strip_folder=True))
        links = set(extract_wikilinks(content))

        return CachedNote(
            path=rel,
            title=title,
            date=date,
            tags=tags,
            outlinks=outlinks,
            stem=md_file.stem,
            mtime=mtime,
            links=links,
        )


# -- Standalone parsing helpers (avoid coupling to ObsidianBackend) --

def _parse_frontmatter(content: str) -> dict:
    """Parse YAML frontmatter from note content."""
    meta, _ = parse_frontmatter(content)
    return meta


def _extract_tags(meta: dict, content: str) -> list[str]:
    """Extract tags from YAML frontmatter or inline #tags."""
    yaml_tags = meta.get("tags")
    if isinstance(yaml_tags, list):
        return [str(t) for t in yaml_tags if t]
    if isinstance(yaml_tags, str) and yaml_tags:
        return yaml_tags.split()

    from alaya.vault import _parse_inline_tags
    body_start = content.find("\n---", 3)
    if body_start != -1:
        body = content[body_start + 4:].lstrip("\n")
    else:
        body = content
    return _parse_inline_tags(body)
