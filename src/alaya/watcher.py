"""Watchdog file watcher: debounce external vault edits and emit NoteEvents."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import IO

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None

from watchdog.events import FileSystemEventHandler

from alaya.events import EventType, NoteEvent, emit
from alaya.index.store import VaultStore
from alaya.tools.ingest import ingest
from alaya.vault import _INGESTIBLE_SUFFIXES, _SKIP_DIRS

logger = logging.getLogger(__name__)

_DEBOUNCE_SECONDS = 2.0


class VaultEventHandler(FileSystemEventHandler):
    """Translate filesystem events into unified ``NoteEvent`` emissions.

    - ``.md`` created/modified -> debounced ``EventType.MODIFIED``
    - ``.md`` deleted -> ``EventType.DELETED``
    - ``.md`` moved/renamed (or atomic temp-file save) -> ``EventType.MOVED`` / ``MODIFIED``
    - file created in ``raw/`` -> background ``ingest``
    - protected directories (``_SKIP_DIRS``) and non-text files -> ignored

    Uses file ``mtime_ns`` comparison (not a wall-clock skip window) so tool
    writes are not re-indexed while human edits made moments later are always
    picked up.
    """

    def __init__(
        self,
        vault: Path,
        store: VaultStore | None = None,
        debounce_seconds: float = _DEBOUNCE_SECONDS,
        cache=None,
        archives_dir: str = "archives",
    ) -> None:
        super().__init__()
        self.vault = vault.resolve()
        self.store = store
        self._debounce_seconds = debounce_seconds
        # src_path -> monotonic deadline; one daemon thread drains it (no thread per file).
        self._pending: dict[str, float] = {}
        self._stopped = False
        self._debounce_thread: threading.Thread | None = None
        # Maps relative_path -> mtime_ns recorded at index time, or None if deleted.
        self._indexed_mtimes: dict[str, int | None] = {}
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._ingest_threads: list[threading.Thread] = []
        self._cache = cache
        self._archives_parts = Path(archives_dir).parts

    def mark_indexed(self, relative_path: str) -> None:
        """Record the file's current mtime_ns (or None if deleted) after indexing."""
        full = self.vault / relative_path
        try:
            mtime_ns: int | None = full.stat().st_mtime_ns
        except OSError:
            mtime_ns = None
        with self._lock:
            self._indexed_mtimes[relative_path] = mtime_ns

    def _was_recently_indexed(self, relative_path: str) -> bool:
        """Return True if *relative_path* on disk still matches its indexed mtime_ns."""
        return self._is_already_indexed(relative_path, self.vault / relative_path)

    def _is_already_indexed(self, relative_path: str, path: Path) -> bool:
        """Return True only when *path* still has the exact mtime_ns already indexed."""
        try:
            current_mtime = path.stat().st_mtime_ns
        except OSError:
            return False
        with self._lock:
            recorded = self._indexed_mtimes.get(relative_path, -1)
        return recorded == current_mtime

    def _consume_deleted_marker(self, relative_path: str) -> bool:
        """Return True if *relative_path* was already marked deleted by a tool event."""
        with self._lock:
            if relative_path in self._indexed_mtimes and self._indexed_mtimes[relative_path] is None:
                del self._indexed_mtimes[relative_path]
                return True
        return False

    def _is_ignored(self, path: str) -> bool:
        try:
            rel = Path(path).resolve().relative_to(self.vault)
        except ValueError:
            return True
        n = len(self._archives_parts)
        if n and rel.parts[:n] == self._archives_parts:
            return True  # archived (soft-deleted) notes are never indexed
        return any(d in rel.parts for d in _SKIP_DIRS)

    def _relative(self, path: str) -> str:
        return str(Path(path).resolve().relative_to(self.vault))

    def _is_raw_ingestible(self, path: str) -> bool:
        return "raw" in Path(self._relative(path)).parts and Path(path).suffix.lower() in _INGESTIBLE_SUFFIXES

    def _debounced_upsert(self, src_path: str) -> None:
        """Schedule a debounced NoteEvent emission — resets on rapid saves."""
        if "raw" in Path(self._relative(src_path)).parts:
            return
        self._schedule(src_path)

    def _schedule(self, src_path: str) -> None:
        with self._cond:
            if self._stopped:
                return
            self._pending[src_path] = time.monotonic() + self._debounce_seconds
            if self._debounce_thread is None:
                self._debounce_thread = threading.Thread(target=self._debounce_loop, daemon=True)
                self._debounce_thread.start()
            self._cond.notify()

    def _debounce_loop(self) -> None:
        while True:
            with self._cond:
                while True:
                    if self._stopped:
                        return
                    now = time.monotonic()
                    due = [p for p, d in self._pending.items() if d <= now]
                    if due:
                        for p in due:
                            del self._pending[p]
                        break
                    self._cond.wait(min(self._pending.values()) - now if self._pending else None)
            for p in due:
                if self._is_raw_ingestible(p):
                    self._trigger_ingest(p)
                else:
                    self._do_upsert(p)

    def _do_upsert(self, src_path: str) -> None:
        try:
            path = Path(src_path)
            if not path.exists():
                return
            rel = self._relative(src_path)
            if self._is_already_indexed(rel, path):
                logger.debug("Skipping watcher emit for %s (mtime matches indexed version)", rel)
                return
            if self._cache:
                self._cache.invalidate(rel)
            emit(NoteEvent(EventType.MODIFIED, rel))
        except Exception as e:
            logger.warning("Failed to dispatch watcher update for %s: %s", src_path, e)

    def on_created(self, event) -> None:
        if event.is_directory:
            return
        src = event.src_path
        if self._is_ignored(src):
            return

        # raw/ drop-in: ingest once the file has been quiet (copy may still be in progress)
        if self._is_raw_ingestible(src):
            self._schedule(src)
            return

        if Path(src).suffix.lower() == ".md":
            self._debounced_upsert(src)

    def on_modified(self, event) -> None:
        if event.is_directory:
            return
        src = event.src_path
        if self._is_ignored(src):
            return
        if self._is_raw_ingestible(src):
            self._schedule(src)
        elif Path(src).suffix.lower() == ".md":
            self._debounced_upsert(src)

    def on_deleted(self, event) -> None:
        if event.is_directory:
            return
        src = event.src_path
        if self._is_ignored(src):
            return
        if Path(src).suffix.lower() == ".md":
            if Path(src).exists():
                # macOS FSEvents reports the file an atomic save replaced as deleted (#412)
                self._debounced_upsert(src)
                return
            rel = self._relative(src)
            if self._cache:
                self._cache.remove(rel)
            if not self._consume_deleted_marker(rel):
                emit(NoteEvent(EventType.DELETED, rel))

    def on_moved(self, event) -> None:
        """Handle renames in Obsidian/Finder and atomic temp-file saves."""
        if event.is_directory:
            return
        src = event.src_path
        dest = event.dest_path

        src_md = not self._is_ignored(src) and Path(src).suffix.lower() == ".md"
        dest_md = not self._is_ignored(dest) and Path(dest).suffix.lower() == ".md"

        if not self._is_ignored(dest) and self._is_raw_ingestible(dest):
            self._schedule(dest)  # moved into raw/: ingest after quiet; src .md handling below still applies
            dest_md = False

        if src_md and dest_md:
            old_rel = self._relative(src)
            new_rel = self._relative(dest)
            dest_path = Path(dest)
            if self._is_already_indexed(new_rel, dest_path) and self._consume_deleted_marker(old_rel):
                return
            if self._cache:
                self._cache.remove(old_rel)
                self._cache.invalidate(new_rel)
            emit(NoteEvent(EventType.MOVED, new_rel, old_path=old_rel))
        elif src_md:
            old_rel = self._relative(src)
            if self._cache:
                self._cache.remove(old_rel)
            if not self._consume_deleted_marker(old_rel):
                emit(NoteEvent(EventType.DELETED, old_rel))
        elif dest_md:
            # Atomic editor save (e.g. .tmp -> note.md) or moved into vault
            self._debounced_upsert(dest)

    def _trigger_ingest(self, src_path: str) -> None:
        """Spawn an ingest thread for a file dropped into raw/."""
        def _run():
            try:
                ingest(src_path, vault=self.vault)
            except Exception as e:
                logger.warning("Failed to ingest %s: %s", src_path, e)

        with self._lock:
            self._ingest_threads = [t for t in self._ingest_threads if t.is_alive()]

        thread = threading.Thread(target=_run, daemon=True)
        with self._lock:
            self._ingest_threads.append(thread)
        thread.start()

    def stop(self, timeout: float = 30.0) -> None:
        """Wait for all in-flight ingest threads and cancel pending debounce timers."""
        with self._cond:
            self._stopped = True
            self._pending.clear()
            self._cond.notify_all()
            threads = list(self._ingest_threads)
        if self._debounce_thread is not None:
            self._debounce_thread.join(timeout=timeout)
        for thread in threads:
            thread.join(timeout=timeout)
            if thread.is_alive():
                logger.warning("Ingest thread did not finish within %ss during shutdown", timeout)


class CacheOnlyHandler(VaultEventHandler):
    """For a process that does not hold watcher.lock: keep its in-memory metadata
    cache fresh on external edits; indexing and raw/ ingest stay with the holder."""

    def dispatch(self, event) -> None:
        if event.is_directory or self._cache is None:
            return
        for p in (event.src_path, getattr(event, "dest_path", "")):
            if p and Path(p).suffix.lower() == ".md" and not self._is_ignored(p):
                self._cache.invalidate(self._relative(p))  # drops the entry if the file is gone


def try_lock_watcher(data_dir: Path) -> IO[str] | None:
    """Take a non-blocking flock on ``data_dir/watcher.lock``; one watcher per vault.

    Returns the open lock file (keep it open: closing it releases the lock), or
    None when another process holds it.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    fh = open(data_dir / "watcher.lock", "a")
    if _fcntl is None:  # pragma: no cover - no flock: every process watches, as before
        return fh
    try:
        _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh
