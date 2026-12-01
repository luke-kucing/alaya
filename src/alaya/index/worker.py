"""One background worker per process that embeds and upserts off the tool thread (#259).

FIFO order keeps MOVED-then-MODIFIED ordered. Jobs are closures, so each carries its own vault and store.
"""
from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable

from alaya.index import health

logger = logging.getLogger(__name__)

_queue: queue.Queue[Callable[[], None]] = queue.Queue()
_worker: threading.Thread | None = None
_worker_lock = threading.Lock()


def _loop() -> None:
    while True:
        job = _queue.get()
        try:
            job()
        except Exception:
            logger.exception("Index worker job failed")
        finally:
            health.index_job_done()
            _queue.task_done()


def ensure_worker() -> None:
    global _worker
    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_loop, daemon=True, name="alaya-index-worker")
            _worker.start()


def submit(job: Callable[[], None]) -> None:
    health.index_job_queued()
    _queue.put(job)


def wait_for_index(timeout: float | None = None) -> bool:
    """Block until queued index work is done. Returns False if *timeout* expires first."""
    with _queue.all_tasks_done:
        return _queue.all_tasks_done.wait_for(lambda: not _queue.unfinished_tasks, timeout)
