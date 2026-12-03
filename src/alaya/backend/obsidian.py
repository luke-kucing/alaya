"""ObsidianBackend: pure-Python vault backend for Obsidian vaults."""
from __future__ import annotations

from pathlib import Path

from alaya.backend.protocol import (
    LinkEntry,
    NoteEntry,
    TagEntry,
    VaultConfig,
)
from alaya.vault import (
    _yaml_quote,
    extract_wikilinks,
    iter_vault_md,
    parse_frontmatter,
    pick_wikilink_path,
    wikilink_stem,
)


class ObsidianBackend:
    """VaultBackend implementation for Obsidian vaults (pure Python, no CLI)."""

    def __init__(self, config: VaultConfig, cache=None) -> None:
        self.config = config
        self.cache = cache

    # -- Protocol methods --

    def list_notes(
        self,
        directory: str | None = None,
        tag: str | None = None,
        limit: int = 50,
        since: str | None = None,
        until: str | None = None,
        sort: str | None = None,
    ) -> list[NoteEntry]:
        if self.cache:
            return self._list_notes_cached(directory, tag, limit, since, until, sort)

        entries: list[NoteEntry] = []

        for md_file in iter_vault_md(self.config.root):
            rel = str(md_file.relative_to(self.config.root))

            if directory and not rel.startswith(directory.rstrip("/") + "/"):
                continue

            try:
                content = md_file.read_text()
            except OSError:
                continue

            meta = self.parse_frontmatter(content)
            title = meta.get("title", "") or md_file.stem
            date_str = meta.get("date", "")
            file_tags = self._extract_tags(meta, content)
            tags_str = " ".join(f"#{t}" for t in file_tags)

            if tag and tag not in file_tags:
                continue

            if since and date_str < since:
                continue
            if until and date_str > until:
                continue

            entries.append(NoteEntry(path=rel, title=title, date=date_str, tags=tags_str))

        # Sort
        if sort == "title":
            entries.sort(key=lambda e: e.title.lower())
        elif sort == "created":
            entries.sort(key=lambda e: e.date, reverse=True)
        else:
            # default: modification time (most recent first) — use path as proxy
            entries.sort(key=lambda e: e.path, reverse=True)

        return entries[:limit]

    def _list_notes_cached(self, directory, tag, limit, since, until, sort):
        entries: list[NoteEntry] = []
        for n in self.cache.iter_notes():
            if directory and not n.path.startswith(directory.rstrip("/") + "/"):
                continue
            if tag and tag not in n.tags:
                continue
            if since and n.date < since:
                continue
            if until and n.date > until:
                continue
            tags_str = " ".join(f"#{t}" for t in n.tags)
            entries.append(NoteEntry(path=n.path, title=n.title, date=n.date, tags=tags_str))

        if sort == "title":
            entries.sort(key=lambda e: e.title.lower())
        elif sort == "created":
            entries.sort(key=lambda e: e.date, reverse=True)
        else:
            entries.sort(key=lambda e: e.path, reverse=True)
        return entries[:limit]

    def get_backlinks(self, relative_path: str) -> list[LinkEntry]:
        """Find notes with a wikilink that resolves to relative_path."""
        relative_path = str(Path(relative_path))
        if self.cache:
            entries = []
            for src_path in self.cache.get_inlinks(relative_path):
                meta = self.cache.get_meta(src_path)
                if meta:
                    entries.append(LinkEntry(path=src_path, title=meta.title))
            return entries

        stem = Path(relative_path).stem.lower()
        rels = self._stem_candidates({stem})[stem]
        entries: list[LinkEntry] = []

        for md_file in iter_vault_md(self.config.root):
            rel = str(md_file.relative_to(self.config.root))
            if rel == relative_path:
                continue
            try:
                content = md_file.read_text()
            except OSError:
                continue

            if any(
                wikilink_stem(link) == stem and pick_wikilink_path(link, rels) == relative_path
                for link in extract_wikilinks(content)
            ):
                meta = self.parse_frontmatter(content)
                title = meta.get("title", "") or md_file.stem
                entries.append(LinkEntry(path=rel, title=title))

        return entries

    def get_outlinks(self, relative_path: str) -> list[LinkEntry]:
        """Find notes linked from relative_path, resolved like resolve_wikilink."""
        relative_path = str(Path(relative_path))
        if self.cache:
            links = self.cache.get_outlinks(relative_path)
        else:
            try:
                links = extract_wikilinks((self.config.root / relative_path).read_text())
            except OSError:
                return []

        candidates = self._stem_candidates({wikilink_stem(link) for link in links})
        entries: list[LinkEntry] = []
        seen: set[str] = set()
        for link in links:
            rel = pick_wikilink_path(link, candidates[wikilink_stem(link)])
            if rel is None or rel in seen:
                continue
            seen.add(rel)
            if self.cache:
                meta = self.cache.get_meta(rel)
                title = meta.title if meta else Path(rel).stem
            else:
                try:
                    title = self.parse_frontmatter((self.config.root / rel).read_text()).get("title", "")
                except OSError:
                    title = ""
                title = title or Path(rel).stem
            entries.append(LinkEntry(path=rel, title=title))

        return entries

    def list_tags(self) -> list[TagEntry]:
        """Scan all notes for tags (YAML frontmatter + inline)."""
        if self.cache:
            tag_counts = self.cache.all_tags()
            return [TagEntry(name=name, count=count) for name, count in sorted(tag_counts.items())]

        tag_counts: dict[str, int] = {}

        for md_file in iter_vault_md(self.config.root):
            try:
                content = md_file.read_text()
            except OSError:
                continue

            meta = self.parse_frontmatter(content)
            tags = self._extract_tags(meta, content)
            for tag in tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

        entries = [TagEntry(name=name, count=count) for name, count in sorted(tag_counts.items())]
        return entries

    def keyword_search(
        self,
        query: str,
        directory: str | None = None,
        tags: list[str] | None = None,
        since: str | None = None,
        limit: int = 20,
    ) -> list[NoteEntry]:
        """Simple substring search across all .md files."""
        if self.cache:
            return self._keyword_search_cached(query, directory, tags, since, limit)

        query_lower = query.lower()
        entries: list[NoteEntry] = []

        for md_file in iter_vault_md(self.config.root):
            rel = str(md_file.relative_to(self.config.root))

            if directory and not rel.startswith(directory.rstrip("/") + "/"):
                continue

            try:
                content = md_file.read_text()
            except OSError:
                continue

            if query_lower not in content.lower():
                continue

            meta = self.parse_frontmatter(content)
            title = meta.get("title", "") or md_file.stem
            date_str = meta.get("date", "")
            file_tags = self._extract_tags(meta, content)

            if tags and not any(t in file_tags for t in tags):
                continue
            if since and date_str < since:
                continue

            entries.append(NoteEntry(path=rel, title=title, date=date_str))

            if len(entries) >= limit:
                break

        return entries

    def _keyword_search_cached(self, query, directory, tags, since, limit):
        """Keyword search using cache for metadata, still reads content for matching."""
        query_lower = query.lower()
        entries: list[NoteEntry] = []

        for n in self.cache.iter_notes():
            if directory and not n.path.startswith(directory.rstrip("/") + "/"):
                continue
            if tags and not any(t in n.tags for t in tags):
                continue
            if since and n.date < since:
                continue

            try:
                content = (self.config.root / n.path).read_text()
            except OSError:
                continue

            if query_lower not in content.lower():
                continue

            entries.append(NoteEntry(path=n.path, title=n.title, date=n.date))
            if len(entries) >= limit:
                break

        return entries

    def resolve_wikilink(self, link_text: str) -> Path | None:
        """Resolve a filename-based wikilink: folder-qualified suffix match, else shortest path."""
        stem = wikilink_stem(link_text)
        if not stem:
            return None
        rel = pick_wikilink_path(link_text, self._stem_candidates({stem})[stem])
        return (self.config.root / rel) if rel else None

    def _stem_candidates(self, stems: set[str]) -> dict[str, list[str]]:
        """Lowercased stem -> rel paths with that stem, shortest first (cache index or one vault walk)."""
        if self.cache:
            return {s: self.cache.stem_candidates(s) for s in stems}
        found: dict[str, list[str]] = {s: [] for s in stems}
        for md_file in iter_vault_md(self.config.root):
            if (s := md_file.stem.lower()) in found:
                found[s].append(str(md_file.relative_to(self.config.root)))
        for rels in found.values():
            rels.sort(key=lambda r: (len(r), r))
        return found

    def parse_frontmatter(self, content: str) -> dict:
        """Parse frontmatter via the canonical parser, stringifying non-list values."""
        result = {}
        for key, val in parse_frontmatter(content)[0].items():
            result[key] = val if isinstance(val, list) else str(val)
        return result

    def render_frontmatter(self, meta: dict) -> str:
        """Render a dict as YAML frontmatter."""
        lines = ["---"]
        for key, val in meta.items():
            if isinstance(val, list):
                lines.append(f"{key}:")
                for item in val:
                    lines.append(f"  - {_yaml_quote(item) if isinstance(item, str) else item}")
            elif val:
                lines.append(f"{key}: {_yaml_quote(val) if isinstance(val, str) else val}")
            else:
                lines.append(f"{key}:")
        lines.append("---\n")
        return "\n".join(lines)

    def note_link_key(self, path: Path, content: str) -> str:
        """Return the filename stem (Obsidian uses filename-based wikilinks)."""
        return path.stem

    def check_available(self) -> None:
        """Obsidian backend has no external dependencies."""
        pass

    # -- Internal helpers --

    def _extract_tags(self, meta: dict, content: str) -> list[str]:
        """Extract tags from YAML frontmatter tags list, falling back to inline #tags."""
        yaml_tags = meta.get("tags")
        if isinstance(yaml_tags, list):
            return [str(t) for t in yaml_tags if t]
        if isinstance(yaml_tags, str) and yaml_tags:
            return yaml_tags.split()

        # Fall back to inline #tag parsing (same as zk)
        from alaya.vault import _parse_inline_tags
        body_start = content.find("\n---", 3)
        if body_start != -1:
            body = content[body_start + 4:].lstrip("\n")
        else:
            body = content
        return _parse_inline_tags(body)
