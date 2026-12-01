import argparse
import ipaddress
import logging
import os
import threading
import time
from pathlib import Path

from fastmcp import FastMCP
from fastmcp.server.middleware import Middleware
from fastmcp.tools import ToolResult

from alaya.backend.config import get_vault_root, ConfigError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

mcp = FastMCP(
    name="alaya",
    instructions=(
        "You are connected to a personal knowledge vault.\n\n"
        "CAPTURE RULES:\n"
        "- When the user shares a thought, observation, or experience, use smart_capture immediately.\n"
        "- NEVER paraphrase, summarize, or reword user input. Capture their exact words verbatim.\n"
        "- NEVER ask 'where should I put this?' -- smart_capture routes automatically.\n"
        "- Only use create_note or append_to_note when the user gives explicit structural instructions "
        "(specific directory, specific title, specific section).\n"
        "- No confirmation needed for capture or append operations. They are always safe.\n\n"
        "DESTRUCTIVE OPERATIONS:\n"
        "- Always confirm before moving, renaming, deleting, or bulk-modifying notes.\n\n"
        "SEARCH:\n"
        "- If search results seem stale or incomplete, call vault_health to check index sync status.\n"
        "- Use search_notes for retrieval. Use smart_capture for input."
    ),
)

# Explicit registration: server -> tools (one direction only).
# vault is resolved once here and closed over in each tool wrapper.
from alaya.tools import read, write, inbox, search, structure, edit, tasks, external, ingest, stats, graph, capture, enrich, memory, consolidate  # noqa: E402

def _register_all(vault: Path, backend=None, cache=None) -> None:
    # Tools that accept a backend parameter
    read._register(mcp, vault, backend=backend, cache=cache)
    search._register(mcp, vault, backend=backend, cache=cache)
    structure._register(mcp, vault, backend=backend)
    edit._register(mcp, vault, backend=backend)
    graph._register(mcp, vault, backend=backend, cache=cache)
    capture._register(mcp, vault, backend=backend)
    external._register(mcp, vault, backend=backend)
    memory._register(mcp, vault, backend=backend, cache=cache)
    consolidate._register(mcp, vault, backend=backend, cache=cache)

    # Tools that don't need backend
    write._register(mcp, vault)
    inbox._register(mcp, vault)
    tasks._register(mcp, vault, backend=backend)
    ingest._register(mcp, vault)
    stats._register(mcp, vault, cache=cache)
    enrich._register(mcp, vault)


# How a caller gets the rest of a truncated response, per tool. Tools absent
# here fall back to the generic footer.
_TRUNCATION_HINTS = {
    "search_notes": "narrow the query, lower limit, or pass unbounded=True",
    "list_notes": "lower limit or pass unbounded=True",
    "get_todos": "restrict directories or pass unbounded=True",
    "find_references": "pass unbounded=True",
    "get_tags": "pass unbounded=True",
    "get_inbox": "pass unbounded=True",
    "vault_graph": "lower max_nodes or pass unbounded=True",
}


class _ToolMiddleware(Middleware):
    """Shape and audit every tool call.

    Shaping happens here rather than in each tool so that no tool can forget:
    every text response is capped to ALAYA_MAX_TOOL_OUTPUT_TOKENS and carries
    a token_count comment. Tools that page their own output (get_note) cap
    themselves first, so their resumable footer survives. Calls that raise
    (including argument validation) are audited with status "error".
    """

    def __init__(self, vault: Path, audit_path: Path | None) -> None:
        self.vault = vault
        self.audit_path = audit_path

    async def on_call_tool(self, context, call_next):
        import time
        from alaya.audit import log_tool_call
        from alaya.confirm import audit_id_for
        from alaya.responses import shape
        from mcp.types import TextContent

        name = context.message.name
        args = dict(context.message.arguments or {})
        start = time.perf_counter()
        try:
            result = await call_next(context)
        except Exception as e:
            log_tool_call(
                self.vault, name, args, f"ERROR [EXCEPTION]: {type(e).__name__}: {e}",
                (time.perf_counter() - start) * 1000,
                audit_path=self.audit_path, confirm_id=audit_id_for(args, ""),
            )
            raise
        elapsed = (time.perf_counter() - start) * 1000

        rendered = ""
        if len(result.content) == 1 and isinstance(result.content[0], TextContent):
            raw = result.content[0].text
            rendered = shape(raw, unbounded=bool(args.get("unbounded")), hint=_TRUNCATION_HINTS.get(name))
            structured = result.structured_content
            if structured == {"result": raw}:
                structured = {"result": rendered}
            result = ToolResult(
                content=[TextContent(type="text", text=rendered)],
                structured_content=structured,
                meta=result.meta,
            )
        log_tool_call(
            self.vault, name, args, rendered[:200], elapsed,
            audit_path=self.audit_path, confirm_id=audit_id_for(args, rendered),
        )
        return result


def _instrument_tools(vault: Path, backend=None) -> None:
    audit_path = backend.config.audit_log_path if backend else None
    mcp.add_middleware(_ToolMiddleware(vault, audit_path))


def _register_index_listener(vault: Path, watcher_handler=None, cache=None) -> None:
    """Subscribe the index updater to note change events emitted by write tools.

    Graph, cache and watcher bookkeeping run synchronously so reads right after a
    write see them; chunking, embedding and the vector upsert/delete run on the
    index worker (alaya.index.worker).
    If watcher_handler is provided, marks indexed paths so the watcher skips them.
    If cache is provided, keeps the metadata cache in sync with write events.
    """
    from alaya.events import NoteEvent, EventType, on_note_change
    from alaya.index.store import get_store, upsert_note, delete_note_from_index
    from alaya.index.graph_store import get_graph_store, index_note_to_graph
    from alaya.index.embedder import chunk_note, embed_chunks
    from alaya.index.late_chunking import supports_late_chunking
    from alaya.index import health
    from typing import Never

    store = get_store(vault)
    graph_store = get_graph_store(vault)
    from alaya.index.worker import ensure_worker, submit
    ensure_worker()
    latest: dict[str, object] = {}  # path -> token of its newest queued upsert

    def _unreachable(x: object) -> Never:
        raise AssertionError(f"Unhandled EventType: {x!r}")

    def _upsert(rel: str) -> None:
        # Re-read now: if the file is gone, a later DELETED/MOVED event cleans up.
        try:
            content = (vault / rel).read_text()
        except FileNotFoundError:
            return
        chunks = chunk_note(rel, content)
        embeddings = embed_chunks(chunks, full_text=content) if supports_late_chunking() else embed_chunks(chunks)
        upsert_note(rel, chunks, embeddings, store)

    def _submit(event: NoteEvent, work) -> None:
        def job() -> None:
            try:
                work()
                health.record_success(event.path)
                logger.debug("Vector index updated for %s (%s)", event.path, event.event_type)
            except Exception as e:
                health.record_failure(event.path, str(e))
                logger.warning("Index update failed for %s (%s): %s", event.path, event.event_type, e)
        submit(job)

    def _submit_upsert(event: NoteEvent) -> None:
        token = latest[event.path] = object()

        def work() -> None:
            if latest.get(event.path) is token:  # else a newer upsert of this path is queued
                _upsert(event.path)
        _submit(event, work)

    def _submit_move(event: NoteEvent) -> None:
        token = latest[event.path] = object()

        def work() -> None:
            if event.old_path:
                delete_note_from_index(event.old_path, store)
            if latest.get(event.path) is token:  # rename_note queues MODIFIED for dest right after
                _upsert(event.path)
        _submit(event, work)

    def _handle(event: NoteEvent) -> None:
        try:
            match event.event_type:
                case EventType.CREATED | EventType.MODIFIED:
                    _submit_upsert(event)
                    content = (vault / event.path).read_text()
                    try:
                        index_note_to_graph(event.path, content, graph_store)
                    except Exception as ge:
                        logger.debug("Graph update skipped for %s: %s", event.path, ge)
                    if watcher_handler:
                        watcher_handler.mark_indexed(event.path)
                    if cache:
                        cache.invalidate(event.path)
                case EventType.DELETED:
                    _submit(event, lambda: delete_note_from_index(event.path, store))
                    try:
                        graph_store.delete_note(event.path)
                    except Exception as ge:
                        logger.debug("Graph delete skipped for %s: %s", event.path, ge)
                    if watcher_handler:
                        watcher_handler.mark_indexed(event.path)
                    if cache:
                        cache.remove(event.path)
                case EventType.MOVED:
                    _submit_move(event)
                    if event.old_path:
                        try:
                            graph_store.delete_note(event.old_path)
                        except Exception as ge:
                            logger.debug("Graph delete skipped for %s: %s", event.old_path, ge)
                    dest_file = vault / event.path
                    if dest_file.exists():
                        content = dest_file.read_text()
                        try:
                            index_note_to_graph(event.path, content, graph_store)
                        except Exception as ge:
                            logger.debug("Graph update skipped for %s: %s", event.path, ge)
                    if watcher_handler:
                        watcher_handler.mark_indexed(event.path)
                        if event.old_path:
                            watcher_handler.mark_indexed(event.old_path)
                    if cache:
                        if event.old_path:
                            cache.remove(event.old_path)
                        cache.invalidate(event.path)
                case _ as unhandled:
                    _unreachable(unhandled)
        except Exception as e:
            health.record_failure(event.path, str(e))
            logger.warning("Index update failed for %s (%s): %s", event.path, event.event_type, e)

    on_note_change(_handle)


def _register_health_tool(vault: Path, store=None) -> None:
    """Register a vault_health tool that exposes index sync status."""
    from alaya.index import health
    from alaya.index.store import get_store

    if store is None:
        store = get_store(vault)

    @mcp.tool()
    def vault_health() -> str:
        """Check index health: lag behind vault edits, reindex in progress, embedder, failed paths.

        Call this if search results seem stale or incomplete.
        """
        return health.report(vault, store)


def _maybe_start_reembed(vault_root, store, state_path: Path | None = None) -> None:
    """Start background re-embed if the active embedding model differs from the index."""
    from alaya.index.store import get_index_model
    from alaya.index.models import get_active_model
    from alaya.index.reindex import reembed_background

    stored = get_index_model(store)
    active = get_active_model().key
    if stored is None or stored == active:
        return

    logger.warning(
        "Embedding model changed: %s -> %s. Starting background re-embed.", stored, active
    )
    t = threading.Thread(
        target=reembed_background,
        args=(vault_root, stored, active, store),
        kwargs={"state_path": state_path},
        daemon=True,
        name="alaya-reembed",
    )
    t.start()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="alaya",
        description="FastMCP server for personal knowledge vaults (zk and Obsidian).",
    )
    parser.add_argument(
        "--profile",
        metavar="NAME",
        default=None,
        help=(
            "Tool profile limiting which tools are exposed "
            "(built-ins: librarian, orchestrator, readonly). "
            "Overrides ALAYA_TOOL_PROFILE."
        ),
    )
    parser.add_argument(
        "--http",
        metavar="HOST:PORT",
        type=_http_address,
        default=None,
        help=(
            "Serve MCP over Streamable HTTP on HOST:PORT (e.g. 127.0.0.1:7400) "
            "instead of stdio, so many clients share one server. "
            "Set ALAYA_HTTP_TOKEN to require a bearer token."
        ),
    )
    return parser.parse_args(argv)


def _http_address(value: str) -> tuple[str, int]:
    host, _, port = value.rpartition(":")
    host = host.strip("[]")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise argparse.ArgumentTypeError(f"expected HOST:PORT, got {value!r}")
    return host, int(port)


def _configure_http_auth(host: str) -> None:
    """Require ALAYA_HTTP_TOKEN as a bearer token when it is set, and always check Host/Origin."""
    import fastmcp

    # Blocks DNS rebinding: a web page that points its domain at this server
    # gets 421/403. Extra hosts (e.g. a reverse proxy) go in FASTMCP_HTTP_ALLOWED_HOSTS.
    fastmcp.settings.http_host_origin_protection = True
    token = os.environ.get("ALAYA_HTTP_TOKEN", "").strip()
    if token:
        from fastmcp.server.auth import StaticTokenVerifier
        mcp.auth = StaticTokenVerifier({token: {"client_id": "alaya-http", "scopes": []}})
        return
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if not loopback:
        logger.warning(
            "Serving on %s with no ALAYA_HTTP_TOKEN: anyone who can reach this "
            "address can read and change the vault.", host,
        )


_held_watcher_locks: list = []  # watcher.lock fds, kept open so the flock lasts the process lifetime


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.http:
        _configure_http_auth(args.http[0])

    try:
        vault_root = get_vault_root()
    except ConfigError as e:
        logger.error("Configuration error: %s", e)
        raise SystemExit(1)

    # Detect backend and verify prerequisites
    from alaya.backend.config import get_backend
    try:
        backend = get_backend(vault_root)
        backend.check_available()
    except (ConfigError, RuntimeError) as e:
        logger.error("Backend error: %s", e)
        raise SystemExit(1)

    logger.info("alaya starting -- vault root: %s (backend: %s)", vault_root, backend.config.vault_type)

    # Initialize vector and graph stores with the backend's data_dir FIRST so
    # Obsidian vaults always store indexes under .obsidian/ (never creating .zk/).
    from alaya.index.graph_store import get_graph_store
    from alaya.index.store import get_store
    from alaya.watcher import CacheOnlyHandler, VaultEventHandler, try_lock_watcher
    from watchdog.observers import Observer

    store = get_store(vault_root, data_dir=backend.config.vectors_dir)
    get_graph_store(vault_root, data_dir=backend.config.data_dir)

    # Build metadata cache for Obsidian backends (pure-Python vault scans)
    from alaya.cache import VaultMetadataCache
    cache = VaultMetadataCache(vault_root, skip_dirs=backend.config.skip_dirs)
    if backend.config.vault_type == "obsidian":
        backend.cache = cache

    _register_all(vault_root, backend=backend, cache=cache)
    _register_health_tool(vault_root, store=store)

    # Trim to the active profile before instrumenting, so removed tools are
    # never wrapped and never reach a client's schema list.
    from alaya.profiles import ProfileError, apply_profile, get_profile_name
    profile_name = get_profile_name(args.profile)
    import asyncio
    try:
        asyncio.run(apply_profile(mcp, profile_name, vault_root))
    except ProfileError as e:
        logger.error("Tool profile error: %s", e)
        raise SystemExit(1)

    _instrument_tools(vault_root, backend=backend)

    # Force table init now so schema-mismatch reindex starts before serving requests
    store._get_table()
    if store.take_needs_reindex():
        import threading
        from alaya.index.reindex import reindex_all
        logger.warning("Schema mismatch detected -- starting background full reindex")
        threading.Thread(
            target=reindex_all, args=(vault_root, store), daemon=True, name="alaya-schema-reindex"
        ).start()

    # Every process indexes its own tool writes; only the watcher.lock holder
    # watches for external edits, so each edit is embedded once (#257).
    handler = VaultEventHandler(vault=vault_root, store=store, cache=cache, archives_dir=backend.config.archives_dir)
    _register_index_listener(vault_root, watcher_handler=handler, cache=cache)
    observer = Observer()
    watcher_lock = try_lock_watcher(backend.config.data_dir)
    if watcher_lock is not None:
        _held_watcher_locks.append(watcher_lock)
        observer.schedule(handler, str(vault_root), recursive=True)
        logger.info("File watcher started")
    else:
        logger.info("Another alaya process is watching %s; will take over if it exits", vault_root)
        cache_handler = CacheOnlyHandler(vault=vault_root, cache=cache)
        watch = observer.schedule(cache_handler, str(vault_root), recursive=True)

        def _take_over_watcher() -> None:
            while (lock := try_lock_watcher(backend.config.data_dir)) is None:
                time.sleep(30)
            _held_watcher_locks.append(lock)  # held for the process lifetime
            observer.add_handler_for_watch(handler, watch)
            observer.remove_handler_for_watch(cache_handler, watch)
            logger.info("File watcher started (took over from exited process)")

        threading.Thread(target=_take_over_watcher, daemon=True, name="alaya-watcher-lock").start()
    observer.start()

    _maybe_start_reembed(vault_root, store, state_path=backend.config.index_state_path)

    try:
        if args.http:
            # One process for every client: one watcher, one index, one cache.
            host, port = args.http
            mcp.run(transport="http", host=host, port=port)
        else:
            mcp.run()
    finally:
        from alaya.index.worker import wait_for_index
        if not wait_for_index(timeout=10):
            logger.warning("Exiting with index work still queued; vault_health will show the lag")
        observer.stop()
        observer.join()
        handler.stop()
        logger.info("File watcher stopped")


if __name__ == "__main__":
    main()
