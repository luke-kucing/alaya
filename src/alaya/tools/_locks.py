"""Per-path file locks for atomic read-modify-write operations.

All vault file writes acquire a per-path lock so concurrent MCP tool calls —
both across threads within one HTTP server process and across separate stdio
server processes sharing the same vault — cannot interleave reads and writes
on the same file.
"""
import hashlib
import os
import stat
import tempfile
import threading
from pathlib import Path
from typing import IO

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None

_registry_lock = threading.Lock()


def _lock_dir() -> Path:
    uid = getattr(os, "getuid", lambda: 0)()
    d = Path(tempfile.gettempdir()) / f"alaya-locks-{uid}"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d


def _lock_file_for(resolved: Path) -> Path:
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:32]
    return _lock_dir() / f"{digest}.lock"


class _ReentrantPathLock:
    """Thread-reentrant and cross-process (POSIX flock) per-path lock.

    Uses an in-process ``threading.RLock`` so the same thread can re-enter
    (e.g. ``extract_section -> create_note``) and pairs it with an advisory
    ``fcntl.flock`` on a per-path lockfile outside the vault so multiple stdio
    server processes writing to the same note serialize cleanly without
    polluting the vault or self-deadlocking on nested locks.
    """

    def __init__(self, resolved: Path) -> None:
        self._resolved = resolved
        self._rlock = threading.RLock()
        self._depth = 0
        self._fh: IO[str] | None = None

    def acquire(self) -> bool:
        self._rlock.acquire()
        try:
            if self._depth == 0 and _fcntl is not None:
                fh: IO[str] | None = None
                try:
                    fh = open(_lock_file_for(self._resolved), "a")
                    _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX)
                    self._fh = fh
                except OSError:
                    if fh is not None:
                        fh.close()
                    # If the OS temp dir is unavailable, fall back to in-process lock.
                    self._fh = None
        except BaseException:
            self._rlock.release()
            raise
        self._depth += 1
        return True

    def release(self) -> None:
        try:
            self._depth -= 1
            if self._depth == 0 and self._fh is not None:
                fh = self._fh
                self._fh = None
                try:
                    if _fcntl is not None:
                        _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
                finally:
                    fh.close()
        finally:
            self._rlock.release()

    def __enter__(self) -> "_ReentrantPathLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


_path_locks: dict[Path, _ReentrantPathLock] = {}


def get_path_lock(path: Path) -> _ReentrantPathLock:
    """Return the reentrant cross-process lock for *path*, creating it if needed.

    Uses path.resolve() so that relative and absolute references to the
    same file share a single lock. Reentrant for the same thread (e.g.
    ``extract_section -> create_note``) and cross-process via ``fcntl.flock``.
    """
    resolved = path.resolve()
    with _registry_lock:
        if resolved not in _path_locks:
            _path_locks[resolved] = _ReentrantPathLock(resolved)
        return _path_locks[resolved]


def atomic_write(path: Path, content: str) -> None:
    """Write *content* to *path* atomically via a sibling temp file.

    On POSIX, os.replace() is guaranteed atomic when src and dst are on the
    same filesystem (which is always true for a sibling temp file).

    Keeps the existing file's line endings: ``read_text`` turns CRLF into LF, so
    without this every edit would rewrite a CRLF note as LF (#401).
    """
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        os.close(fd)
        nl = "\n"
        if path.exists():
            os.chmod(tmp_name, stat.S_IMODE(path.stat().st_mode))
            old = path.read_bytes()
            crlf = old.count(b"\r\n")
            if crlf > old.count(b"\n") - crlf:  # mostly CRLF
                nl = "\r\n"
        tmp.write_text(content.replace("\r\n", "\n").replace("\n", nl) if nl != "\n" else content, newline="")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
