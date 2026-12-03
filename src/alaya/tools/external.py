"""Generic external bridge: pull_external, push_external."""
from __future__ import annotations

from pathlib import Path

from fastmcp import FastMCP

from alaya.confirm import ConfirmError, guard
from alaya.errors import EXTERNAL, INVALID_ARGUMENT, NOT_FOUND, OUTSIDE_VAULT, error


def pull_external(
    source: str,
    directory: str,
    tags: list[str],
    vault: Path,
) -> str:
    """Pull an external item into the vault as a note.

    source: a URL (https://gitlab.com/..., https://github.com/...) or
            a provider shorthand (gitlab:open, github:assigned, github:label=bug).

    Returns the relative path of the created/updated note, or an error string.
    """
    from alaya.tools.providers import detect_provider, get_provider

    provider_name = detect_provider(source)
    if not provider_name:
        return error(INVALID_ARGUMENT, f"Unsupported source: {source!r}. Supported providers: gitlab, github.")

    try:
        provider = get_provider(provider_name)
    except ValueError as e:
        return error(INVALID_ARGUMENT, str(e))

    try:
        # URL fetch (single item)
        if source.startswith("http"):
            item = provider.fetch_item(source)
            items = [item]
        else:
            # shorthand like "gitlab:open"
            items = provider.fetch_items(source)
    except Exception as e:
        return error(EXTERNAL, f"Failed to fetch from {provider_name}: {e}")

    if not items:
        return "No items found."

    from alaya.tools.write import create_note
    from alaya.vault import slugify

    created_paths = []
    for item in items:
        # idempotency: check if a note referencing this URL already exists
        existing = _find_note_by_url(item.url, vault)
        if existing:
            created_paths.append(existing)
            continue

        label_str = ", ".join(item.labels) if item.labels else "none"
        body = (
            f"## Item\n"
            f"**URL:** {item.url}\n"
            f"**State:** {item.state}\n"
            f"**Labels:** {label_str}\n\n"
            f"## Description\n"
            f"{item.body or ''}\n"
        )
        note_tags = [provider_name] + [s for s in map(slugify, item.labels) if s] + tags

        try:
            path = create_note(
                title=item.title,
                directory=directory,
                tags=note_tags,
                body=body,
                vault=vault,
            )
            created_paths.append(path)
        except FileExistsError:
            # slug collision: that file is a different note, so report instead of returning it
            created_paths.append(
                f"[skipped] {item.url}: a note named {slugify(item.title)}.md already exists"
            )

    if len(created_paths) == 1:
        return created_paths[0]
    return "\n".join(created_paths)


def push_external(
    note_path: str,
    target: str,
    vault: Path,
    title: str = "",
    labels: list[str] | None = None,
) -> str:
    """Push a vault note to an external provider as an issue.

    Returns the URL of the created item, or an error string.
    """
    from alaya.tools.providers import get_provider
    from alaya.vault import resolve_note_path

    try:
        path = resolve_note_path(note_path, vault)
    except ValueError as e:
        return error(OUTSIDE_VAULT, str(e))
    if not path.exists():
        return error(NOT_FOUND, f"Note not found: {note_path}")

    try:
        provider = get_provider(target)
    except ValueError as e:
        return error(INVALID_ARGUMENT, str(e))

    content = path.read_text()
    from alaya.vault import parse_note
    note = parse_note(content)

    issue_title = title or note.title or path.stem
    issue_body = note.body.strip()

    try:
        url = provider.create_item(issue_title, issue_body, labels or [])
    except Exception as e:
        return error(EXTERNAL, f"Failed to create item in {target}: {e}")

    # append a back-reference to the vault note
    from alaya.tools.write import append_to_note
    try:
        append_to_note(note_path, f"**{target.capitalize()}:** {url}", vault)
    except Exception:
        pass  # back-reference is nice to have, not critical

    return url


def _find_note_by_url(url: str, vault: Path) -> str | None:
    """Return the relative path of the first note containing the URL, or None."""
    from alaya.vault import iter_vault_md as _iter_vault_md
    for md_file in _iter_vault_md(vault):
        try:
            if f"**URL:** {url}\n" in md_file.read_text():
                return str(md_file.relative_to(vault))
        except OSError:
            continue
    return None


def preview_push_external(
    note_path: str,
    target: str,
    vault: Path,
    title: str = "",
    labels: list[str] | None = None,
) -> str:
    """Build a human-readable confirmation preview before publishing a note externally."""
    from alaya.tools.providers import get_provider
    from alaya.vault import parse_note, resolve_note_path

    path = resolve_note_path(note_path, vault)
    if not path.exists():
        raise FileNotFoundError(f"Note not found: {note_path}")
    get_provider(target)

    note = parse_note(path.read_text())
    issue_title = title or note.title or path.stem
    issue_body = note.body.strip()
    snippet = issue_body[:200] + ("..." if len(issue_body) > 200 else "")
    label_text = ", ".join(labels) if labels else "none"
    return "\n".join([
        f"Publish `{note_path}` to **{target}** (external, cannot be undone automatically):",
        f"  Title: {issue_title}",
        f"  Labels: {label_text}",
        f"  Body ({len(issue_body)} chars): {snippet or '(empty)'}",
    ])


# --- FastMCP tool registration ---

def _register(mcp: FastMCP, vault: Path, backend=None) -> None:
    _default_dir = backend.config.default_external_dir if backend else "projects"

    @mcp.tool(name="pull_external")
    def pull_external_tool(
        source: str,
        directory: str = "",
        tags: list[str] | None = None,
    ) -> str:
        """Pull an external item (GitLab/GitHub issue) into the vault as a note.

        source: URL or shorthand (gitlab:open, github:assigned, github:label=bug).
        """
        return pull_external(source, directory or _default_dir, tags or [], vault)

    @mcp.tool(name="push_external")
    def push_external_tool(
        note_path: str,
        target: str,
        title: str = "",
        labels: list[str] | None = None,
        confirm_token: str = "",
    ) -> str:
        """Push a vault note to an external provider (gitlab, github) as an issue.

        Call without confirm_token to preview what will be published and receive
        a token, then call again with the token to publish. Returns the created
        item's URL.
        """
        label_list = list(labels or [])
        try:
            proposal = guard(
                "push_external",
                {"note_path": note_path, "target": target, "title": title, "labels": label_list},
                confirm_token,
                lambda: preview_push_external(
                    note_path, target, vault, title=title, labels=label_list
                ),
            )
            if proposal:
                return proposal
        except ConfirmError as e:
            return error(INVALID_ARGUMENT, str(e))
        except FileNotFoundError as e:
            return error(NOT_FOUND, str(e))
        except ValueError as e:  # path outside the vault, or unknown target provider
            return error(INVALID_ARGUMENT, str(e))
        return push_external(note_path, target, vault, title=title, labels=label_list)
