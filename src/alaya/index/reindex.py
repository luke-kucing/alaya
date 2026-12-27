"""Vault reindex: full rebuild and incremental (skip unchanged files)."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from alaya.backend.config import load_vault_config
from alaya.index import health
from alaya.index.embedder import chunk_note, embed_chunks
from alaya.index.graph_store import get_graph_store, index_note_to_graph
from alaya.index.late_chunking import supports_late_chunking
from alaya.index.store import delete_note_from_index, get_store, upsert_note
from alaya.tools._locks import atomic_write
from alaya.vault import iter_vault_md as _iter_vault_md

logger = logging.getLogger(__name__)


@dataclass
class ReindexResult:
    notes_indexed: int
    chunks_created: int
    duration_seconds: float
    notes_skipped: int = 0
    notes_deleted: int = 0


def _iter_indexable_md(vault_root: Path):
    """Yield vault .md notes, excluding raw/ staging files and archived (soft-deleted) notes."""
    try:
        archives = Path(load_vault_config(vault_root).archives_dir).parts
    except Exception:
        archives = ("archives",)
    for md_file in _iter_vault_md(vault_root):
        parts = md_file.relative_to(vault_root).parts
        if "raw" in parts or parts[: len(archives)] == archives:
            continue
        yield md_file


def _bytes_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def reindex_all(vault_root: Path, store=None) -> ReindexResult:
    """Rebuild the full LanceDB index for the vault.

    Enumerates all .md files, chunks each one, embeds in batches, writes to store.
    Removes stale entries for files that no longer exist.
    """
    if store is None:
        store = get_store(vault_root)
    graph_store = get_graph_store(vault_root)

    start = time.monotonic()
    notes_indexed = 0
    chunks_created = 0
    notes_skipped = 0
    seen_paths: set[str] = set()

    for md_file in _iter_indexable_md(vault_root):
        rel = str(md_file.relative_to(vault_root))
        seen_paths.add(rel)  # a failed note keeps its old index entries rather than being purged as stale
        try:
            content = md_file.read_text()
            try:
                index_note_to_graph(rel, content, graph_store)
            except Exception as e:
                logger.debug("Graph index skipped for %s: %s", rel, e)
            chunks = chunk_note(rel, content)
            if not chunks:
                continue
            embeddings = embed_chunks(chunks, full_text=content) if supports_late_chunking() else embed_chunks(chunks)
            upsert_note(rel, chunks, embeddings, store)
        except Exception as e:
            # one bad note (e.g. not UTF-8) must not abort the whole rebuild
            logger.warning("Reindex skipped %s: %s", rel, e)
            health.record_failure(rel, str(e))
            notes_skipped += 1
            continue
        notes_indexed += 1
        chunks_created += len(chunks)

    # Remove stale entries for files no longer in the vault
    notes_deleted = 0
    cleanup_ok = True
    try:
        all_paths = store.get_indexed_paths()
        for stale_path in all_paths - seen_paths:
            delete_note_from_index(stale_path, store)
            graph_store.delete_note(stale_path)
            notes_deleted += 1
    except Exception as e:
        logger.warning("Failed to clean up stale index entries: %s", e)
        cleanup_ok = False

    # Merge the per-note write fragments before the first query pays for them (#387).
    if (chunks_created or notes_deleted) and hasattr(store, "compact"):
        store.compact()

    # Build FTS index up front so the first search query doesn't pay index build latency.
    if chunks_created > 0:
        store.ensure_fts_index()

    # A skipped note means the index isn't fully current: leave it flagged for the next rebuild.
    if cleanup_ok and not notes_skipped:
        store.mark_index_current()

    duration = time.monotonic() - start
    return ReindexResult(
        notes_indexed=notes_indexed,
        chunks_created=chunks_created,
        duration_seconds=round(duration, 2),
        notes_skipped=notes_skipped,
        notes_deleted=notes_deleted,
    )


def reindex_incremental(vault_root: Path, store=None, state_path: Path | None = None) -> ReindexResult:
    """Reindex only files that have changed since the last run.

    Uses a JSON state file to track mtime, content hash, and active embedding
    model per file. state_path overrides the default location; when None, falls
    back to .zk/index_state.json for backward compatibility.
    """
    from alaya.index.models import get_active_model
    active_model = get_active_model().key

    if store is None:
        store = get_store(vault_root)
    graph_store = get_graph_store(vault_root)

    from alaya.backend.config import resolve_data_dir

    state_file = state_path if state_path else resolve_data_dir(vault_root) / "index_state.json"
    raw_state: dict = json.loads(state_file.read_text()) if state_file.exists() else {}

    # State file format: {"_model": "...", "files": {rel_path: {mtime, hash}}}
    # Legacy format (flat dict of paths) is also accepted.
    stored_model = raw_state.get("_model")
    prev_files: dict = raw_state.get("files", raw_state if "_model" not in raw_state else {})
    model_changed = stored_model is not None and stored_model != active_model
    prev_state = {} if model_changed else prev_files

    new_state: dict = {}
    notes_indexed = 0
    chunks_created = 0
    notes_skipped = 0
    start = time.monotonic()

    for md_file in _iter_indexable_md(vault_root):
        rel = str(md_file.relative_to(vault_root))
        try:
            mtime = md_file.stat().st_mtime
        except OSError:
            continue

        prev = prev_state.get(rel)

        # Fast path: mtime unchanged — definitely not modified
        if prev and prev.get("mtime") == mtime:
            new_state[rel] = prev
            notes_skipped += 1
            continue

        # Read file once for both hash check and embedding
        raw_bytes = md_file.read_bytes()
        file_hash = _bytes_hash(raw_bytes)

        # Slow path: mtime changed — check hash before paying embedding cost
        if prev and prev.get("hash") == file_hash:
            new_state[rel] = {"mtime": mtime, "hash": file_hash}
            notes_skipped += 1
            continue

        # Content changed — re-embed
        try:
            content = raw_bytes.decode()
        except UnicodeDecodeError:
            logger.warning("Skipping non-UTF8 file: %s", rel)
            new_state[rel] = {"mtime": mtime, "hash": file_hash}
            continue
        try:
            index_note_to_graph(rel, content, graph_store)
        except Exception as e:
            logger.debug("Graph index skipped for %s: %s", rel, e)
        chunks = chunk_note(rel, content)
        if chunks:
            embeddings = embed_chunks(chunks, full_text=content) if supports_late_chunking() else embed_chunks(chunks)
            upsert_note(rel, chunks, embeddings, store)
            chunks_created += len(chunks)
            notes_indexed += 1

        new_state[rel] = {"mtime": mtime, "hash": file_hash}

    # Remove index entries for files no longer in the vault
    # Compare against prev_files (not prev_state, which is empty on model change)
    deleted = set(prev_files) - set(new_state)
    for old_path in deleted:
        delete_note_from_index(old_path, store)
        graph_store.delete_note(old_path)

    state_file.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(state_file, json.dumps({"_model": active_model, "files": new_state}, indent=2))

    duration = time.monotonic() - start
    return ReindexResult(
        notes_indexed=notes_indexed,
        chunks_created=chunks_created,
        duration_seconds=round(duration, 2),
        notes_skipped=notes_skipped,
        notes_deleted=len(deleted),
    )


_REEMBED_BATCH = 20      # notes per batch
_REEMBED_SLEEP = 0.5     # seconds between batches


def reembed_background(vault_root: Path, from_model: str, to_model: str, store=None, state_path: Path | None = None) -> None:
    """Re-embed all notes in batches as a background migration.

    Called in a daemon thread when the active embedding model changes.
    Updates health.py migration progress so vault_health can report it.
    On completion writes an updated state file so incremental reindex
    knows everything is current.
    """

    logger = logging.getLogger(__name__)

    if store is None:
        store = get_store(vault_root)

    md_files = list(_iter_indexable_md(vault_root))
    total = len(md_files)
    health.start_migration(from_model, to_model, total)
    logger.info("Background re-embed started: %s -> %s (%d notes)", from_model, to_model, total)

    done = 0
    new_state: dict = {}

    for i in range(0, total, _REEMBED_BATCH):
        batch = md_files[i:i + _REEMBED_BATCH]
        for md_file in batch:
            rel = str(md_file.relative_to(vault_root))
            try:
                mtime = md_file.stat().st_mtime
                raw_bytes = md_file.read_bytes()
                content = raw_bytes.decode()
                chunks = chunk_note(rel, content)
                if chunks:
                    embeddings = embed_chunks(chunks, full_text=content) if supports_late_chunking() else embed_chunks(chunks)
                    upsert_note(rel, chunks, embeddings, store)
                new_state[rel] = {"mtime": mtime, "hash": _bytes_hash(raw_bytes)}
                done += 1
            except Exception as e:
                logger.warning("Re-embed failed for %s: %s", rel, e)

        health.update_migration_progress(done)
        if i + _REEMBED_BATCH < total:
            time.sleep(_REEMBED_SLEEP)

    # Write updated state file
    from alaya.backend.config import resolve_data_dir

    state_file = state_path if state_path else resolve_data_dir(vault_root) / "index_state.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(state_file, json.dumps({"_model": to_model, "files": new_state}, indent=2))

    health.finish_migration()
    logger.info("Background re-embed complete: %d/%d notes", done, total)
