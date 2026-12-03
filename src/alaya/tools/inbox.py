"""Inbox tools: capture_to_inbox, get_inbox, clear_inbox_item."""
import re
from datetime import datetime
from pathlib import Path

from fastmcp import FastMCP
from alaya.errors import error, NOT_FOUND, INVALID_ARGUMENT
from alaya.tools._locks import get_path_lock, atomic_write
from alaya.confirm import ConfirmError, guard
from alaya.events import emit, NoteEvent, EventType

_INBOX_FILENAME = "inbox.md"


def _inbox_path(vault: Path) -> Path:
    return vault / _INBOX_FILENAME


def capture_to_inbox(text: str, vault: Path) -> str:
    """Append a timestamped entry to inbox.md and return a confirmation string."""
    inbox = _inbox_path(vault)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    entry = f"- {timestamp} {text}"

    with get_path_lock(inbox):
        existing = inbox.read_text() if inbox.exists() else "# Inbox\n\nQuick capture. Process weekly.\n"
        separator = "\n" if existing.endswith("\n") else "\n"
        atomic_write(inbox, existing + separator + entry + "\n")

    emit(NoteEvent(EventType.MODIFIED, _INBOX_FILENAME))
    return f"Captured: {entry}"


def get_inbox(vault: Path) -> str:
    """Return the contents of inbox.md."""
    inbox = _inbox_path(vault)
    if not inbox.exists():
        return "Inbox is empty."

    content = inbox.read_text().strip()

    # collect bullet items
    items = [l for l in content.splitlines() if l.strip().startswith("- ")]
    if not items:
        return "Inbox is empty. No items to process."

    return content


def clear_inbox_item(text: str, vault: Path) -> None:
    """Remove the first inbox line whose item content matches `text`.

    Matching strips the timestamp prefix (e.g. '2026-02-23 09:15 ') before
    comparing, so Claude can pass the captured text without the timestamp.
    Falls back to substring match if no exact content match is found, to
    handle cases where only part of the text is provided.

    Raises ValueError if no matching line is found.
    """
    inbox = _inbox_path(vault)

    with get_path_lock(inbox):
        lines = inbox.read_text().splitlines(keepends=True)
        idx, _ = _find_item(lines, text)
        lines.pop(idx)
        atomic_write(inbox, "".join(lines))

    emit(NoteEvent(EventType.MODIFIED, _INBOX_FILENAME))


def preview_clear_inbox_item(text: str, vault: Path) -> str:
    """Show the exact inbox line that would be removed."""
    inbox = _inbox_path(vault)
    if not inbox.exists():
        raise ValueError(f"Inbox item not found: '{text}'")

    lines = inbox.read_text().splitlines()
    idx, exact = _find_item(lines, text)
    if exact:
        return f"Remove this inbox line (exact match):\n\n    {lines[idx].rstrip()}"
    return (
        "Remove this inbox line (substring match — check it is the one you meant):\n\n"
        f"    {lines[idx].rstrip()}"
    )


_TS_PREFIX = re.compile(r"^-\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\s+")


def _find_item(lines: list[str], text: str) -> tuple[int, bool]:
    """Index of the inbox item matching *text* exactly (timestamp stripped), else by substring.

    Only ``- `` item lines count, so the ``# Inbox`` header can't be removed (#267).
    """
    if not text.strip():
        raise ValueError("Inbox item text is empty")
    items = [i for i, line in enumerate(lines) if line.startswith("- ")]
    for i in items:
        if _TS_PREFIX.sub("", lines[i].rstrip()) == text:
            return i, True
    for i in items:
        if text in lines[i]:
            return i, False
    raise ValueError(f"Inbox item not found: '{text}'")


# --- FastMCP tool registration ---

def _register(mcp: FastMCP, vault: Path) -> None:
    @mcp.tool(name="capture_to_inbox")
    def capture_to_inbox_tool(text: str) -> str:
        """Capture a quick note to inbox.md with a timestamp."""
        return capture_to_inbox(text, vault)

    @mcp.tool(name="get_inbox")
    def get_inbox_tool(unbounded: bool = False) -> str:
        """Return the current inbox contents.

        Output is capped; pass unbounded=True to bypass the cap.
        """
        return get_inbox(vault)

    @mcp.tool(name="clear_inbox_item")
    def clear_inbox_item_tool(text: str, confirm_token: str = "") -> str:
        """Remove an inbox item by matching text.

        Call without confirm_token to see the exact line that would be removed
        and receive a token, then call again with the token to execute.
        """
        try:
            proposal = guard(
                "clear_inbox_item", {"text": text}, confirm_token,
                lambda: preview_clear_inbox_item(text, vault),
            )
            if proposal:
                return proposal
            clear_inbox_item(text, vault)
            return f"Removed inbox item: '{text}'"
        except ConfirmError as e:
            return error(INVALID_ARGUMENT, str(e))
        except ValueError as e:
            return error(NOT_FOUND, str(e))

