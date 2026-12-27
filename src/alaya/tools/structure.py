"""Structure tools: move_note, rename_note, delete_note, find_references."""
import logging
import re
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

from fastmcp import FastMCP
from alaya.errors import error, NOT_FOUND, OUTSIDE_VAULT, INVALID_ARGUMENT, ALREADY_EXISTS
from alaya.events import emit, NoteEvent, EventType
from alaya.vault import (
    _yaml_unquote,
    iter_vault_md as _iter_vault_md,
    parse_frontmatter,
    resolve_note_path,
    set_frontmatter_field,
    slugify as _slugify,
    wikilink_prefix_pattern,
    WIKILINK_RE,
    mask_code,
    sub_wikilinks,
)
from alaya.tools.write import _validate_directory
from alaya.tools._locks import get_path_lock, atomic_write
from alaya.confirm import ConfirmError, guard

_DEFAULT_ARCHIVES_DIR = "archives"


def find_and_replace_wikilinks(old_key: str, new_key: str, vault: Path) -> list[str]:
    """Replace [[old_key]] (including [[old_key|alias]] and [[old_key#Heading]])
    with [[new_key...]] across all markdown files.

    Returns list of relative paths of files that were updated.
    Skips unreadable files with a warning rather than aborting.
    """
    pattern = wikilink_prefix_pattern(old_key)
    updated = []
    for md_file in _iter_vault_md(vault):
        try:
            with get_path_lock(md_file):
                content = md_file.read_text()
                replacement = f"[[{new_key}"
                new_content, count = sub_wikilinks(pattern, lambda _m, r=replacement: r, content)
                if count:
                    atomic_write(md_file, new_content)
                    updated.append(str(md_file.relative_to(vault)))
            if count:
                emit(NoteEvent(EventType.MODIFIED, updated[-1]))
        except OSError as e:
            logger.warning("Skipping %s during wikilink update: %s", md_file, e)
    return updated


_UNSAFE_FILENAME_RE = re.compile(r'[\\/:*?"<>|#^\[\]]')


def _is_obsidian(backend) -> bool:
    from alaya.backend.obsidian import ObsidianBackend
    return isinstance(backend, ObsidianBackend)


def _obsidian_filename_stem(title: str) -> str:
    """Keep the title as the filename; drop only chars unsafe on disk or forbidden by Obsidian."""
    stem = _UNSAFE_FILENAME_RE.sub("", title)
    return re.sub(r"\s+", " ", stem).strip(" .")[:80].rstrip(" .")


def _obsidian_link_targets(src: Path, vault: Path, backend) -> dict[Path, set[str]]:
    """Per file, the raw link targets that resolve to `src`. Call before the file moves."""
    src_resolved = src.resolve()
    stem = src.stem.lower()
    found: dict[Path, set[str]] = {}
    for md_file in _iter_vault_md(vault):
        try:
            text = md_file.read_text()
        except OSError as e:
            logger.warning("Skipping %s during wikilink scan: %s", md_file, e)
            continue
        for m in WIKILINK_RE.finditer(mask_code(text)):
            # cheap stem check first: resolve_wikilink may scan the vault per call
            if m.group(1).strip().rsplit("/", 1)[-1].strip().lower() != stem:
                continue
            hit = backend.resolve_wikilink(m.group(1))
            if hit is not None and hit.resolve() == src_resolved:
                found.setdefault(md_file, set()).add(m.group(1))
    return found


def _rewrite_obsidian_links(text: str, targets: set[str], new_stem: str) -> tuple[str, int]:
    """Swap the stem of each link whose target is in `targets`, keeping folder, #heading and |alias."""
    def repl(m: re.Match) -> str:
        if m.group(1) not in targets:
            return m.group(0)
        folder = m.group(1).rpartition("/")[0]
        new_target = f"{folder}/{new_stem}" if folder else new_stem
        a, b = m.start(1) - m.start(0), m.end(1) - m.start(0)
        return m.group(0)[:a] + new_target + m.group(0)[b:]

    return sub_wikilinks(WIKILINK_RE, repl, text)


def find_references(
    title: str,
    vault: Path,
    include_text_mentions: bool = False,
) -> list[dict]:
    """Return all notes that reference `title` as a wikilink or text mention."""
    wikilink_pattern = wikilink_prefix_pattern(title)
    text_pattern = re.compile(re.escape(title)) if include_text_mentions else None

    results = []
    for md_file in _iter_vault_md(vault):
        try:
            content = md_file.read_text()
        except OSError as e:
            logger.warning("Skipping %s during reference scan: %s", md_file, e)
            continue
        rel = str(md_file.relative_to(vault))

        if wikilink_pattern.search(mask_code(content)):
            results.append({"path": rel, "type": "wikilink"})
        elif text_pattern and text_pattern.search(content):
            results.append({"path": rel, "type": "text"})

    return results


def move_note(relative_path: str, destination_dir: str, vault: Path) -> str:
    """Move a note to destination_dir. Returns the new relative path."""
    src = resolve_note_path(relative_path, vault)
    dest_dir = _validate_directory(destination_dir, vault)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name

    with get_path_lock(src):
        if not src.exists():
            raise FileNotFoundError(f"Note not found: {relative_path}")
        if dest.exists():
            raise FileExistsError(f"A note already exists at {dest.relative_to(vault)}")
        shutil.move(str(src), str(dest))
    old_relative = str(src.relative_to(vault.resolve()))
    new_relative = str(dest.relative_to(vault.resolve()))
    emit(NoteEvent(EventType.MOVED, new_relative, old_path=old_relative))
    return new_relative


def rename_note(relative_path: str, new_title: str, vault: Path, backend=None) -> str:
    """Rename a note: update title in frontmatter, rename file, update wikilinks vault-wide.

    When backend is provided, uses its link resolution strategy to determine
    the wikilink key. Otherwise defaults to frontmatter title (zk behavior).
    """
    src = resolve_note_path(relative_path, vault)

    with get_path_lock(src):
        if not src.exists():
            raise FileNotFoundError(f"Note not found: {relative_path}")
        content = src.read_text()

        old_key = _wikilink_key_for(src, content, backend)

        obsidian = _is_obsidian(backend)
        new_slug = _obsidian_filename_stem(new_title) if obsidian else _slugify(new_title)
        if not new_slug.strip("-"):
            raise ValueError("Title must contain at least one alphanumeric character")
        # nosemgrep: semgrep.alaya-path-traversal -- src from resolve_note_path(), slug sanitised above
        dest = src.parent / f"{new_slug}.md"
        if dest.exists() and dest != src:
            raise FileExistsError(f"A note already exists at {dest.relative_to(vault)}")
        # resolve links while src is still at its old path
        link_targets = _obsidian_link_targets(src, vault, backend) if obsidian else {}

        # update frontmatter title then rename atomically
        # only when frontmatter already has a title: never touch the body or add frontmatter
        if "title" in parse_frontmatter(content)[0]:
            content = set_frontmatter_field(content, "title", new_title)
        atomic_write(src, content)
        src.rename(dest)

    # Determine new wikilink key based on backend strategy
    if backend:
        new_content = dest.read_text()
        new_key = backend.note_link_key(dest, new_content)
    else:
        new_key = new_title

    # MOVED before the rewrite: the rewrite emits MODIFIED for linking notes,
    # which may include dest itself, and must land after the index path moves
    old_relative = str(src.relative_to(vault.resolve()))
    new_relative = str(dest.relative_to(vault.resolve()))
    emit(NoteEvent(EventType.MOVED, new_relative, old_path=old_relative))
    # MOVED re-indexes the note cleanly in server._register_index_listener;
    # keep MODIFIED for any listener that handles title updates on MODIFIED.
    emit(NoteEvent(EventType.MODIFIED, new_relative))

    if obsidian:
        for md_file, targets in link_targets.items():
            md_file = dest if md_file == src else md_file
            try:
                with get_path_lock(md_file):
                    text = md_file.read_text()
                    new_text, count = _rewrite_obsidian_links(text, targets, new_slug)
                    if count:
                        atomic_write(md_file, new_text)
                if count:
                    emit(NoteEvent(EventType.MODIFIED, str(md_file.relative_to(vault.resolve()))))
            except OSError as e:
                logger.warning("Skipping %s during wikilink update: %s", md_file, e)
        return new_relative

    # update all [[old_key]] -> [[new_key]] across vault
    find_and_replace_wikilinks(old_key, new_key, vault)
    return new_relative


def delete_note(relative_path: str, vault: Path, reason: str | None = None, archives_dir: str = _DEFAULT_ARCHIVES_DIR) -> str:
    """Soft-delete: move note to archives/. Returns the archive path.

    Raises ValueError if the note is already in archives/.
    """
    src = resolve_note_path(relative_path, vault)
    # nosemgrep: semgrep.alaya-path-traversal -- archives_dir from backend config, validated below
    archive_path = (vault / archives_dir).resolve()
    if not archive_path.is_relative_to(vault.resolve()):
        raise ValueError(f"Archives directory '{archives_dir}' escapes vault root")
    archive_path.mkdir(exist_ok=True)

    with get_path_lock(src):
        if not src.exists():
            raise FileNotFoundError(f"Note not found: {relative_path}")

        if src.resolve().is_relative_to(archive_path):
            raise ValueError(f"Note is already archived: {relative_path}")

        if reason:
            existing = src.read_text()
            atomic_write(src, set_frontmatter_field(existing, "archived_reason", reason))

        dest = archive_path / src.name
        if dest.exists():
            stem, suffix = src.stem, src.suffix
            counter = 1
            while dest.exists():
                dest = archive_path / f"{stem}-{counter}{suffix}"  # nosemgrep: semgrep.alaya-path-traversal -- archive_path checked with is_relative_to(vault) above; stem/suffix come from src
                counter += 1
        shutil.move(str(src), str(dest))

    old_relative = str(src.relative_to(vault.resolve()))
    archive_relative = str(dest.relative_to(vault.resolve()))
    emit(NoteEvent(EventType.DELETED, old_relative))
    return archive_relative


# --- Confirmation previews ---

def _wikilink_key_for(src: Path, content: str, backend=None) -> str:
    """The key other notes use to link to this note."""
    if backend:
        return backend.note_link_key(src, content)
    # Legacy zk behavior: wikilink key is the frontmatter title
    match = re.search(r"^title:\s*(.+)$", content, re.MULTILINE)
    return _yaml_unquote(match.group(1).strip()) if match else src.stem


def preview_move(relative_path: str, destination_dir: str, vault: Path) -> str:
    src = resolve_note_path(relative_path, vault)
    if not src.exists():
        raise FileNotFoundError(f"Note not found: {relative_path}")
    dest = _validate_directory(destination_dir, vault) / src.name
    lines = [f"Move `{relative_path}` -> `{dest.relative_to(vault)}`"]
    if dest.exists():
        lines.append("WARNING: a note already exists at that path; the move will fail.")
    lines.append("Wikilinks are unaffected — only the file location changes.")
    return "\n".join(lines)


def preview_rename(relative_path: str, new_title: str, vault: Path, backend=None) -> str:
    src = resolve_note_path(relative_path, vault)
    if not src.exists():
        raise FileNotFoundError(f"Note not found: {relative_path}")

    content = src.read_text()
    old_key = _wikilink_key_for(src, content, backend)
    obsidian = _is_obsidian(backend)
    new_slug = _obsidian_filename_stem(new_title) if obsidian else _slugify(new_title)
    if not new_slug.strip("-"):
        raise ValueError("Title must contain at least one alphanumeric character")
    dest = src.parent / f"{new_slug}.md"

    lines = [
        f"Rename `{relative_path}` -> `{dest.relative_to(vault)}`",
        f"Frontmatter title: {old_key!r} -> {new_title!r}",
    ]
    if dest.exists() and dest != src:
        lines.append("WARNING: a note already exists at that path; the rename will fail.")

    # Every note whose wikilinks this rewrites.
    affected = []
    if obsidian:
        for md_file, targets in _obsidian_link_targets(src, vault, backend).items():
            hits = _rewrite_obsidian_links(md_file.read_text(), targets, new_slug)[1]
            affected.append((str(md_file.relative_to(vault)), hits))
    else:
        pattern = wikilink_prefix_pattern(old_key)
        for md_file in _iter_vault_md(vault):
            try:
                hits = len(pattern.findall(mask_code(md_file.read_text())))
            except OSError as e:
                logger.warning("Skipping %s during rename preview: %s", md_file, e)
                continue
            if hits:
                affected.append((str(md_file.relative_to(vault)), hits))

    if affected:
        total = sum(h for _, h in affected)
        lines.append(f"\nWikilinks rewritten: {total} in {len(affected)} note(s):")
        lines += [f"  - `{path}` ({hits} link{'s' if hits != 1 else ''})" for path, hits in sorted(affected)]
    else:
        lines.append("\nNo other note links to this one; no wikilinks will change.")
    return "\n".join(lines)


def preview_delete(relative_path: str, vault: Path, reason: str | None = None,
                   archives_dir: str = _DEFAULT_ARCHIVES_DIR, backend=None) -> str:
    src = resolve_note_path(relative_path, vault)
    if not src.exists():
        raise FileNotFoundError(f"Note not found: {relative_path}")

    content = src.read_text()
    key = _wikilink_key_for(src, content, backend)
    lines = [
        f"Archive `{relative_path}` -> `{archives_dir}/{src.name}` (soft delete, the file is moved not erased)",
    ]
    if reason:
        lines.append(f"Recorded reason: {reason}")

    refs = [r for r in find_references(key, vault) if r["path"] != relative_path]
    if refs:
        lines.append(f"\n{len(refs)} note(s) link to this one and will be left with broken links:")
        lines += [f"  - `{r['path']}`" for r in refs]
    else:
        lines.append("\nNo other note links to this one.")
    return "\n".join(lines)


# --- FastMCP tool registration ---

def _register(mcp: FastMCP, vault: Path, backend=None) -> None:
    _archives = backend.config.archives_dir if backend else _DEFAULT_ARCHIVES_DIR

    @mcp.tool(name="move_note")
    def move_note_tool(path: str, destination: str, confirm_token: str = "") -> str:
        """Move a note to a different directory. Returns the new path.

        Call without confirm_token to preview the move and receive a token,
        then call again with the token to execute.
        """
        try:
            proposal = guard(
                "move_note", {"path": path, "destination": destination}, confirm_token,
                lambda: preview_move(path, destination, vault),
            )
            if proposal:
                return proposal
            return move_note(path, destination, vault)
        except ConfirmError as e:
            return error(INVALID_ARGUMENT, str(e))
        except FileNotFoundError as e:
            return error(NOT_FOUND, str(e))
        except FileExistsError as e:
            return error(ALREADY_EXISTS, str(e))
        except ValueError as e:
            return error(OUTSIDE_VAULT, str(e))

    @mcp.tool(name="rename_note")
    def rename_note_tool(path: str, new_title: str, confirm_token: str = "") -> str:
        """Rename a note and update all wikilinks referencing it. Returns the new path.

        Call without confirm_token to preview every note whose wikilinks would
        change and receive a token, then call again with the token to execute.
        """
        try:
            proposal = guard(
                "rename_note", {"path": path, "new_title": new_title}, confirm_token,
                lambda: preview_rename(path, new_title, vault, backend=backend),
            )
            if proposal:
                return proposal
            return rename_note(path, new_title, vault, backend=backend)
        except ConfirmError as e:
            return error(INVALID_ARGUMENT, str(e))
        except FileNotFoundError as e:
            return error(NOT_FOUND, str(e))
        except FileExistsError as e:
            return error(ALREADY_EXISTS, str(e))
        except ValueError as e:
            return error(OUTSIDE_VAULT, str(e))

    @mcp.tool(name="delete_note")
    def delete_note_tool(path: str, reason: str = "", confirm_token: str = "") -> str:
        """Soft-delete a note by moving it to archives/.

        Call without confirm_token to preview the archive path and any notes
        left with broken links, then call again with the token to execute.
        """
        try:
            proposal = guard(
                "delete_note", {"path": path, "reason": reason}, confirm_token,
                lambda: preview_delete(
                    path, vault, reason=reason or None, archives_dir=_archives, backend=backend
                ),
            )
            if proposal:
                return proposal
            return delete_note(path, vault, reason=reason or None, archives_dir=_archives)
        except ConfirmError as e:
            return error(INVALID_ARGUMENT, str(e))
        except FileNotFoundError as e:
            return error(NOT_FOUND, str(e))
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))

    @mcp.tool(name="find_references")
    def find_references_tool(
        title: str, include_text_mentions: bool = False, unbounded: bool = False
    ) -> str:
        """Find all notes that reference the given title as a wikilink or text mention.

        Output is capped; pass unbounded=True to bypass the cap.
        """
        results = find_references(title, vault, include_text_mentions)
        if not results:
            return f"No references to '{title}' found."
        lines = [f"- `{r['path']}` ({r['type']})" for r in results]
        return "\n".join(lines)
