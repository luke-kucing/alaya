"""Read tools: get_note, list_notes, get_backlinks, get_links, get_tags, reindex_vault."""
from pathlib import Path

from fastmcp import FastMCP
from alaya.errors import error, NOT_FOUND, OUTSIDE_VAULT, INVALID_ARGUMENT
from alaya.vault import resolve_note_path, parse_note
from alaya.confirm import ConfirmError, guard


def reindex_vault(vault: Path, confirm: bool = False, force: bool = False) -> str:
    """Reindex the vault. Uses incremental mode by default (skips unchanged files).

    confirm=True is required to prevent accidental triggering.
    force=True runs a full rebuild regardless of state.
    """
    if not confirm:
        return "Reindex requires confirm=True. This will update the vector index."
    try:
        if force:
            from alaya.index.reindex import reindex_all
            result = reindex_all(vault)
            return (
                f"Full reindex complete: {result.notes_indexed} notes, "
                f"{result.chunks_created} chunks in {result.duration_seconds}s."
            )
        else:
            from alaya.index.reindex import reindex_incremental
            result = reindex_incremental(vault)
            return (
                f"Incremental reindex complete: {result.notes_indexed} updated, "
                f"{result.notes_skipped} skipped, {result.notes_deleted} deleted, "
                f"{result.chunks_created} chunks in {result.duration_seconds}s."
            )
    except Exception as e:
        return f"Reindex failed: {e}"


def _format_note(
    relative_path: str,
    content: str,
    offset: int = 0,
    limit: int | None = None,
    unbounded: bool = False,
) -> str:
    """Format a note with a structured metadata header above the body.

    *offset* and *limit* page through the body by line. Paging is applied before
    the output cap, and the truncation footer names the line to resume from, so
    successive calls reconstruct the whole note.
    """
    note = parse_note(content)
    title = note.title or Path(relative_path).stem
    tags_raw = " ".join(f"#{t}" for t in note.tags)

    header = [f"**Title:** {title}", f"**Date:** {note.date}"]
    if tags_raw:
        header.append(f"**Tags:** {tags_raw}")
    header.append(f"**Path:** {relative_path}")

    body_lines = note.body.strip().splitlines()
    total_lines = len(body_lines)

    if offset < 0:
        raise ValueError("offset must be zero or positive")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    end = total_lines if limit is None else min(offset + limit, total_lines)
    page = body_lines[offset:end]

    if offset or limit is not None:
        header.append(f"**Lines:** {offset}-{end} of {total_lines}")

    parts = header + ["", "---", ""] + page
    rendered = "\n".join(parts)

    if unbounded:
        return _with_more_marker(rendered, relative_path, end, total_lines)

    capped, truncated = _cap_note_body(rendered, relative_path, header, page, offset)
    if truncated:
        return capped
    return _with_more_marker(rendered, relative_path, end, total_lines)


def _with_more_marker(rendered: str, relative_path: str, end: int, total_lines: int) -> str:
    """Note where to resume when paging stopped short of the end."""
    if end >= total_lines:
        return rendered
    remaining = total_lines - end
    return (
        f"{rendered}\n\n…[+{remaining} more line(s); "
        f'get_note(path="{relative_path}", offset={end})]'
    )


def _cap_note_body(
    rendered: str,
    relative_path: str,
    header: list[str],
    page: list[str],
    offset: int,
) -> tuple[str, bool]:
    """Trim the body to the output cap, resumable by line offset."""
    from alaya.responses import get_max_output_tokens
    from alaya.tokens import count_tokens

    limit = get_max_output_tokens()
    if limit <= 0 or count_tokens(rendered) <= limit:
        return rendered, False

    prefix = "\n".join(header + ["", "---", ""])
    budget = limit - count_tokens(prefix) - 60
    kept: list[str] = []
    used = 0
    for line in page:
        cost = count_tokens(line) + 1
        if used + cost > budget:
            break
        kept.append(line)
        used += cost

    resume = offset + len(kept)
    dropped = len(page) - len(kept)
    body = "\n".join(header + ["", "---", ""] + kept)
    footer = (
        f"…[+{dropped} line(s) truncated; "
        f'get_note(path="{relative_path}", offset={resume})]'
    )
    return f"{body}\n\n{footer}", True


def get_note(
    relative_path: str,
    vault: Path,
    offset: int = 0,
    limit: int | None = None,
    unbounded: bool = False,
) -> str:
    """Return a note's content with a structured metadata header."""
    path = resolve_note_path(relative_path, vault)
    if not path.exists():
        raise FileNotFoundError(f"Note not found: {relative_path}")
    return _format_note(
        relative_path, path.read_text(), offset=offset, limit=limit, unbounded=unbounded
    )


def get_note_by_title(
    title: str,
    vault: Path,
    cache=None,
    offset: int = 0,
    limit: int | None = None,
    unbounded: bool = False,
) -> str:
    """Find a note by its frontmatter title and return formatted content.

    Raises FileNotFoundError if no match, ValueError if multiple matches.
    """
    if cache:
        found = cache.title_candidates(title)
        if not found:
            raise FileNotFoundError(f"No note found with title: {title!r}")
        if len(found) > 1:
            raise ValueError(f"Ambiguous title {title!r} -- matches: {', '.join(found)}")
        rel = found[0]
        # nosemgrep: semgrep.alaya-path-traversal -- rel comes from the cache's vault scan, not the caller
        path = vault / rel
        return _format_note(
            rel, path.read_text(), offset=offset, limit=limit, unbounded=unbounded
        )

    from alaya.vault import iter_vault_md as _iter_vault_md
    title_lower = title.lower()
    matches = []
    for md_file in _iter_vault_md(vault):
        try:
            content = md_file.read_text()
        except OSError:
            continue
        note = parse_note(content)
        note_title = note.title or md_file.stem
        if note_title.lower() == title_lower:
            matches.append((md_file, content))

    if not matches:
        raise FileNotFoundError(f"No note found with title: {title!r}")
    if len(matches) > 1:
        paths = ", ".join(str(f.relative_to(vault)) for f, _ in matches)
        raise ValueError(f"Ambiguous title {title!r} -- matches: {paths}")

    md_file, content = matches[0]
    relative_path = str(md_file.relative_to(vault))
    return _format_note(
        relative_path, content, offset=offset, limit=limit, unbounded=unbounded
    )


def list_notes(
    vault: Path,
    directory: str | None = None,
    tag: str | None = None,
    limit: int = 50,
    since: str | None = None,
    until: str | None = None,
    recent: int | None = None,
    sort: str | None = None,
    backend=None,
) -> str:
    """Return a Markdown table of notes, optionally filtered/sorted.

    When backend is provided, delegates to backend.list_notes().
    Otherwise falls back to zk CLI for backward compatibility.
    """
    from datetime import date, timedelta

    if since and recent is not None:
        raise ValueError("since and recent are exclusive -- use one or the other, not both")

    effective_since = since
    if recent is not None:
        effective_since = (date.today() - timedelta(days=recent)).isoformat()

    if backend:
        entries = backend.list_notes(
            directory=directory, tag=tag, limit=limit,
            since=effective_since, until=until, sort=sort,
        )
    else:
        # Legacy zk CLI fallback
        from alaya.zk import run_zk, _reject_flag
        args = ["list", "--format", "{{path}}\t{{title}}\t{{format-date created '%Y-%m-%d'}}\t{{tags}}", "--limit", str(limit)]
        if tag:
            args += ["--tag", _reject_flag(tag, "tag")]
        if effective_since:
            args += ["--modified-after", _reject_flag(effective_since, "since")]
        if until:
            args += ["--modified-before", _reject_flag(until, "until")]
        if sort:
            args += ["--sort", _reject_flag(sort, "sort")]
        if directory:
            args += ["--", _reject_flag(directory, "directory")]

        raw = run_zk(args, vault)
        if not raw:
            return "No notes found."

        from alaya.backend.protocol import NoteEntry
        entries = []
        for line in raw.splitlines():
            parts = line.split("\t")
            entries.append(NoteEntry(
                path=parts[0] if len(parts) > 0 else "",
                title=parts[1] if len(parts) > 1 else "",
                date=parts[2] if len(parts) > 2 else "",
                tags=parts[3] if len(parts) > 3 else "",
            ))

    if not entries:
        return "No notes found."

    rows = []
    for e in entries:
        rows.append(f"| [[{e.title}]] | `{e.path}` | {e.date} | {e.tags} |")

    header = "| Title | Path | Date | Tags |\n|---|---|---|---|"
    return header + "\n" + "\n".join(rows)


def get_backlinks(relative_path: str, vault: Path, backend=None) -> str:
    """Return a Markdown list of notes that link to the given note."""
    resolve_note_path(relative_path, vault)  # validates path safety

    if backend:
        entries = backend.get_backlinks(relative_path)
    else:
        from alaya.zk import run_zk, ZKError
        try:
            raw = run_zk(["list", "--link-to", relative_path, "--format", "{{path}}\t{{title}}"], vault)
        except ZKError:
            return "No backlinks found."
        if not raw:
            return "No backlinks found."
        from alaya.backend.protocol import LinkEntry
        entries = []
        for line in raw.splitlines():
            parts = line.split("\t")
            path = parts[0] if len(parts) > 0 else ""
            title = parts[1] if len(parts) > 1 else ""
            entries.append(LinkEntry(path=path, title=title or path))

    if not entries:
        return "No backlinks found."

    lines = [f"- [[{e.title}]] (`{e.path}`)" for e in entries]
    return "\n".join(lines)


def get_links(relative_path: str, vault: Path, backend=None) -> str:
    """Return a Markdown list of notes that the given note links to."""
    resolve_note_path(relative_path, vault)  # validates path safety

    if backend:
        entries = backend.get_outlinks(relative_path)
    else:
        from alaya.zk import run_zk, ZKError
        try:
            raw = run_zk(["list", "--linked-by", relative_path, "--format", "{{path}}\t{{title}}"], vault)
        except ZKError:
            return "No links found."
        if not raw:
            return "No links found."
        from alaya.backend.protocol import LinkEntry
        entries = []
        for line in raw.splitlines():
            parts = line.split("\t")
            path = parts[0] if len(parts) > 0 else ""
            title = parts[1] if len(parts) > 1 else ""
            entries.append(LinkEntry(path=path, title=title or path))

    if not entries:
        return "No links found."

    lines = [f"- [[{e.title}]] (`{e.path}`)" for e in entries]
    return "\n".join(lines)


def get_tags(vault: Path, backend=None) -> str:
    """Return a Markdown table of all tags in the vault with counts."""
    if backend:
        entries = backend.list_tags()
    else:
        from alaya.zk import run_zk
        raw = run_zk(["tag", "list", "--format", "{{name}}\t{{note-count}}"], vault)
        if not raw:
            return "No tags found."
        from alaya.backend.protocol import TagEntry
        entries = []
        for line in raw.splitlines():
            parts = line.split("\t")
            name = parts[0] if len(parts) > 0 else ""
            count = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            entries.append(TagEntry(name=name, count=count))

    if not entries:
        return "No tags found."

    rows = [f"| #{e.name} | {e.count} |" for e in entries]
    header = "| Tag | Notes |\n|---|---|"
    return header + "\n" + "\n".join(rows)


# --- FastMCP tool registration ---

def preview_reindex(vault: Path, force: bool) -> str:
    """Describe the work a reindex would do."""
    lines = []
    try:
        from alaya.index.store import get_store
        chunks = get_store(vault).count()
        lines.append(f"Index currently holds {chunks} chunk(s).")
    except Exception as e:  # index may be absent or unreadable — say so, don't fail
        lines.append(f"Could not read current index state: {e}")

    if force:
        lines.append(
            "force=True: FULL rebuild. Every note is re-chunked and re-embedded, which is "
            "CPU-bound and can take minutes on a large vault. Search quality degrades until "
            "it finishes."
        )
    else:
        lines.append(
            "Incremental: only notes whose content changed are re-embedded. Unchanged notes "
            "are skipped."
        )
    lines.append("No notes are modified — this rebuilds the vector index only.")
    return "\n".join(lines)


def _register(mcp: FastMCP, vault: Path, backend=None, cache=None) -> None:
    @mcp.tool(name="get_note")
    def get_note_tool(
        path: str = "",
        title: str = "",
        offset: int = 0,
        limit: int = 0,
        unbounded: bool = False,
    ) -> str:
        """Read a note. Provide exactly one of path (relative path) or title (frontmatter title).

        Long notes are truncated to the output cap; the response says which line
        to resume from. Page explicitly with offset (0-based body line) and
        limit (lines per page), or pass unbounded=True to get the whole note.
        """
        if path and title:
            return error(INVALID_ARGUMENT, "Provide path or title, not both.")
        if not path and not title:
            return error(INVALID_ARGUMENT, "Either path or title is required.")
        try:
            if title:
                return get_note_by_title(
                    title, vault, cache=cache,
                    offset=offset, limit=limit or None, unbounded=unbounded,
                )
            return get_note(
                path, vault, offset=offset, limit=limit or None, unbounded=unbounded
            )
        except FileNotFoundError as e:
            return error(NOT_FOUND, str(e))
        except ValueError as e:
            if "offset" in str(e) or "limit" in str(e):
                return error(INVALID_ARGUMENT, str(e))
            return error(OUTSIDE_VAULT, str(e))

    @mcp.tool(name="list_notes")
    def list_notes_tool(
        directory: str = "",
        tag: str = "",
        limit: int = 50,
        since: str = "",
        until: str = "",
        recent: int = 0,
        sort: str = "",
        unbounded: bool = False,
    ) -> str:
        """List notes. Filter by directory, tag, date range (since/until) or recent N days. Sort by modified/created/title.

        Output is capped; pass unbounded=True to bypass the cap.
        """
        try:
            return list_notes(
                vault,
                directory=directory or None,
                tag=tag or None,
                limit=limit,
                since=since or None,
                until=until or None,
                recent=recent or None,
                sort=sort or None,
                backend=backend,
            )
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))

    @mcp.tool(name="get_backlinks")
    def get_backlinks_tool(path: str) -> str:
        """Return all notes that link to the given note (backlinks)."""
        return get_backlinks(path, vault, backend=backend)

    @mcp.tool(name="get_links")
    def get_links_tool(path: str) -> str:
        """Return all notes that the given note links to (outgoing links)."""
        return get_links(path, vault, backend=backend)

    @mcp.tool(name="get_tags")
    def get_tags_tool(unbounded: bool = False) -> str:
        """Return all tags in the vault with note counts.

        Output is capped; pass unbounded=True to bypass the cap.
        """
        return get_tags(vault, backend=backend)

    @mcp.tool(name="reindex_vault")
    def reindex_vault_tool(
        confirm: bool = False, force: bool = False, confirm_token: str = ""
    ) -> str:
        """Update the LanceDB vector index. Uses incremental mode by default (skips unchanged files).

        Call without confirm_token to see what the reindex would do and receive
        a token, then call again with the token to execute. force=True is a full
        rebuild. The legacy confirm=True flag still works when server-side
        confirmation is disabled.
        """
        try:
            proposal = guard(
                "reindex_vault", {"force": force}, confirm_token,
                lambda: preview_reindex(vault, force),
            )
        except ConfirmError as e:
            return error(INVALID_ARGUMENT, str(e))
        if proposal:
            return proposal
        # A verified token is itself the confirmation; confirm= remains for
        # ALAYA_CONFIRM_MODE=off, where the old client-side contract applies.
        return reindex_vault(vault, confirm=confirm or bool(confirm_token), force=force)
