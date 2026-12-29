"""Unit tests for the file watcher — filesystem events are simulated."""
import os
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from alaya.events import EventType
from alaya.watcher import CacheOnlyHandler, VaultEventHandler, try_lock_watcher


class TestVaultEventHandler:
    def _make_handler(self, vault: Path) -> VaultEventHandler:
        return VaultEventHandler(vault=vault, store=MagicMock())

    def test_md_file_created_emits_modified_event(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        src_path = str(vault / "projects/new-note.md")
        (vault / "projects/new-note.md").write_text("---\ntitle: new-note\ndate: 2026-02-28\n---\n\nContent.\n")

        with patch("alaya.watcher.emit") as mock_emit:
            handler._do_upsert(src_path)
            mock_emit.assert_called_once()
            ev = mock_emit.call_args.args[0]
            assert ev.event_type == EventType.MODIFIED
            assert ev.path == "projects/new-note.md"

    def test_md_file_modified_emits_modified_event(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        src_path = str(vault / "projects/second-brain.md")

        with patch("alaya.watcher.emit") as mock_emit:
            handler._do_upsert(src_path)
            mock_emit.assert_called_once()
            ev = mock_emit.call_args.args[0]
            assert ev.event_type == EventType.MODIFIED
            assert ev.path == "projects/second-brain.md"

    def test_md_file_deleted_emits_deleted_event(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        event = MagicMock()
        event.is_directory = False
        event.src_path = str(vault / "projects/second-brain.md")
        (vault / "projects/second-brain.md").unlink()

        with patch("alaya.watcher.emit") as mock_emit:
            handler.on_deleted(event)
            mock_emit.assert_called_once()
            ev = mock_emit.call_args.args[0]
            assert ev.event_type == EventType.DELETED
            assert ev.path == "projects/second-brain.md"

    def test_deleted_event_for_a_file_that_still_exists_is_not_a_delete(self, vault: Path) -> None:
        # macOS FSEvents: an atomic save (tmp -> note.md) reports the replaced note as deleted (#412)
        handler = self._make_handler(vault)
        event = MagicMock()
        event.is_directory = False
        event.src_path = str(vault / "projects/second-brain.md")

        with patch("alaya.watcher.emit") as mock_emit, patch.object(handler, "_debounced_upsert") as upsert:
            handler.on_deleted(event)
            mock_emit.assert_not_called()
            upsert.assert_called_once_with(event.src_path)

    def test_md_file_moved_emits_moved_event(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        event = MagicMock()
        event.is_directory = False
        event.src_path = str(vault / "projects/second-brain.md")
        event.dest_path = str(vault / "projects/renamed.md")

        with patch("alaya.watcher.emit") as mock_emit:
            handler.on_moved(event)
            mock_emit.assert_called_once()
            ev = mock_emit.call_args.args[0]
            assert ev.event_type == EventType.MOVED
            assert ev.old_path == "projects/second-brain.md"
            assert ev.path == "projects/renamed.md"

    def test_atomic_temp_rename_to_md_triggers_upsert(self, vault: Path, wait_until) -> None:
        handler = VaultEventHandler(vault=vault, store=MagicMock(), debounce_seconds=0.02)
        event = MagicMock()
        event.is_directory = False
        event.src_path = str(vault / "projects/second-brain.md.tmp")
        event.dest_path = str(vault / "projects/second-brain.md")

        with patch("alaya.watcher.emit") as mock_emit:
            handler.on_moved(event)
            wait_until(lambda: mock_emit.called, settle=0.05)
            ev = mock_emit.call_args.args[0]
            assert ev.event_type == EventType.MODIFIED
            assert ev.path == "projects/second-brain.md"

    def test_non_md_file_ignored(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        event = MagicMock()
        event.is_directory = False
        event.src_path = str(vault / "raw/image.png")

        with patch("alaya.watcher.emit") as mock_emit:
            handler.on_created(event)
            mock_emit.assert_not_called()

    def test_zk_dir_ignored(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        event = MagicMock()
        event.is_directory = False
        event.src_path = str(vault / ".zk/notebook.db")

        with patch("alaya.watcher.emit") as mock_emit:
            handler.on_modified(event)
            mock_emit.assert_not_called()

    def test_pdf_in_raw_triggers_ingest(self, vault: Path, wait_until) -> None:
        handler = self._make_handler(vault)
        src_path = str(vault / "raw/paper.pdf")
        (vault / "raw").mkdir(exist_ok=True)
        (vault / "raw/paper.pdf").write_bytes(b"%PDF-1.4 fake")

        with patch("alaya.watcher.ingest") as mock_ingest:
            handler._trigger_ingest(src_path)
            wait_until(lambda: mock_ingest.called, settle=0.05)
            mock_ingest.assert_called_once()

    def test_stop_waits_for_ingest_threads(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        completed = []

        def slow_ingest(src, vault):
            time.sleep(0.05)
            completed.append(src)

        src_path = str(vault / "raw/paper.pdf")
        (vault / "raw").mkdir(exist_ok=True)
        (vault / "raw/paper.pdf").write_bytes(b"%PDF-1.4 fake")

        with patch("alaya.watcher.ingest", side_effect=slow_ingest):
            handler._trigger_ingest(src_path)
            assert completed == []
            handler.stop(timeout=5.0)
            assert completed == [src_path]

    def test_stop_warns_on_slow_thread(self, vault: Path) -> None:
        handler = self._make_handler(vault)

        def hung_ingest(src, vault):
            time.sleep(10)

        src_path = str(vault / "raw/hung.pdf")
        (vault / "raw").mkdir(exist_ok=True)
        (vault / "raw/hung.pdf").write_bytes(b"%PDF-1.4 fake")

        with patch("alaya.watcher.ingest", side_effect=hung_ingest), \
             patch("alaya.watcher.logger") as mock_log:
            handler._trigger_ingest(src_path)
            handler.stop(timeout=0.05)
            mock_log.warning.assert_called_once()

    def test_directory_events_ignored(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        event = MagicMock()
        event.is_directory = True
        event.src_path = str(vault / "projects/new-dir")

        with patch("alaya.watcher.emit") as mock_emit:
            handler.on_created(event)
            mock_emit.assert_not_called()

    def test_emit_error_is_logged_not_raised(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        src_path = str(vault / "projects/second-brain.md")

        with patch("alaya.watcher.emit", side_effect=RuntimeError("dispatch failed")), \
             patch("alaya.watcher.logger") as mock_log:
            handler._do_upsert(src_path)
            mock_log.warning.assert_called_once()

    def test_ingest_error_is_logged_not_raised(self, vault: Path, wait_until) -> None:
        handler = self._make_handler(vault)
        src_path = str(vault / "raw/broken.pdf")
        (vault / "raw").mkdir(exist_ok=True)
        (vault / "raw/broken.pdf").write_bytes(b"bad")

        with patch("alaya.watcher.ingest", side_effect=RuntimeError("parse failed")), \
             patch("alaya.watcher.logger") as mock_log:
            handler._trigger_ingest(src_path)
            wait_until(lambda: mock_log.warning.called, settle=0.05)
            mock_log.warning.assert_called_once()


class TestDebounce:
    def _make_handler(self, vault: Path) -> VaultEventHandler:
        return VaultEventHandler(vault=vault, store=MagicMock(), debounce_seconds=0.05)

    def test_single_event_fires_once(self, vault: Path, wait_until) -> None:
        handler = self._make_handler(vault)
        src_path = str(vault / "projects/second-brain.md")

        with patch("alaya.watcher.emit") as mock_emit:
            handler._debounced_upsert(src_path)
            wait_until(lambda: mock_emit.called, settle=0.1)
            mock_emit.assert_called_once()

    def test_rapid_events_fire_once(self, vault: Path, wait_until) -> None:
        handler = self._make_handler(vault)
        src_path = str(vault / "projects/second-brain.md")

        with patch("alaya.watcher.emit") as mock_emit:
            for _ in range(5):
                handler._debounced_upsert(src_path)
            wait_until(lambda: mock_emit.called, settle=0.1)
            mock_emit.assert_called_once()

    def test_different_files_have_independent_debounce(self, vault: Path, wait_until) -> None:
        handler = self._make_handler(vault)
        path_a = str(vault / "projects/second-brain.md")
        path_b = str(vault / "resources/kubernetes-notes.md")

        with patch("alaya.watcher.emit") as mock_emit:
            handler._debounced_upsert(path_a)
            handler._debounced_upsert(path_b)
            wait_until(lambda: mock_emit.call_count >= 2, settle=0.1)
            assert mock_emit.call_count == 2

    def test_pending_cleaned_up_after_firing(self, vault: Path, wait_until) -> None:
        handler = self._make_handler(vault)
        src_path = str(vault / "projects/second-brain.md")

        with patch("alaya.watcher.emit"):
            handler._debounced_upsert(src_path)
            assert src_path in handler._pending
            assert wait_until(lambda: src_path not in handler._pending)

    def test_many_files_use_one_debounce_thread(self, vault: Path) -> None:
        handler = VaultEventHandler(vault=vault, store=MagicMock(), debounce_seconds=0.01)
        baseline = threading.active_count()
        done = threading.Event()
        calls: list[str] = []

        def fake(path: str) -> None:
            calls.append(path)
            if len(calls) == 500:
                done.set()

        with patch.object(handler, "_do_upsert", side_effect=fake):
            for i in range(500):
                handler._debounced_upsert(str(vault / f"ideas/bulk-{i}.md"))
            assert threading.active_count() <= baseline + 2
            assert done.wait(10)
        handler.stop()
        assert len(set(calls)) == 500

    def test_rapid_saves_of_one_path_upsert_once(self, vault: Path) -> None:
        handler = VaultEventHandler(vault=vault, store=MagicMock(), debounce_seconds=0.1)
        fired = threading.Event()
        src = str(vault / "projects/second-brain.md")
        with patch.object(handler, "_do_upsert", side_effect=lambda p: fired.set()) as up:
            for _ in range(10):
                handler._debounced_upsert(src)
            assert fired.wait(5)
            time.sleep(0.3)  # bounded grace to catch a (buggy) second call
            up.assert_called_once_with(src)
        handler.stop()

    def test_stop_stops_thread_and_drops_pending(self, vault: Path) -> None:
        handler = VaultEventHandler(vault=vault, store=MagicMock(), debounce_seconds=0.3)
        with patch.object(handler, "_do_upsert") as up:
            handler._debounced_upsert(str(vault / "projects/second-brain.md"))
            thread = handler._debounce_thread
            assert thread is not None and thread.is_alive()
            handler.stop()
            assert not thread.is_alive()
            assert handler._pending == {}
            time.sleep(0.5)
            up.assert_not_called()


class TestMtimeDedup:
    """Tests for mtime-based watcher deduplication."""

    def _make_handler(self, vault: Path) -> VaultEventHandler:
        return VaultEventHandler(vault=vault, store=MagicMock())

    def test_mark_then_check_returns_true_while_mtime_unchanged(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        handler.mark_indexed("projects/second-brain.md")
        assert handler._was_recently_indexed("projects/second-brain.md") is True

    def test_human_edit_changes_mtime_and_is_not_skipped(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        note = vault / "projects/second-brain.md"
        handler.mark_indexed("projects/second-brain.md")
        assert handler._was_recently_indexed("projects/second-brain.md") is True

        # Simulate a human editing the file right after Claude's tool write
        note.write_text(note.read_text() + "\nHuman edit!\n")
        st = note.stat()
        os.utime(note, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        assert handler._was_recently_indexed("projects/second-brain.md") is False

        with patch("alaya.watcher.emit") as mock_emit:
            handler._do_upsert(str(note))
            mock_emit.assert_called_once()

    def test_unknown_path_returns_false(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        assert handler._was_recently_indexed("projects/unknown.md") is False

    def test_concurrent_mark_and_check_no_lost_update(self, vault: Path) -> None:
        handler = self._make_handler(vault)
        handler.mark_indexed("projects/second-brain.md")

        results = []
        barrier = threading.Barrier(2)

        def checker():
            barrier.wait()
            results.append(handler._was_recently_indexed("projects/second-brain.md"))

        def re_marker():
            barrier.wait()
            handler.mark_indexed("projects/second-brain.md")

        t1 = threading.Thread(target=checker)
        t2 = threading.Thread(target=re_marker)
        t1.start(); t2.start()
        t1.join(); t2.join()

        assert handler._was_recently_indexed("projects/second-brain.md") is True


class TestArchivesNotIndexed:
    def test_delete_note_move_into_archives_is_not_reindexed(self, vault: Path) -> None:
        from watchdog.events import FileMovedEvent

        from alaya.events import NoteEvent, clear_listeners, on_note_change
        from alaya.tools.structure import delete_note

        handler = VaultEventHandler(vault=vault, store=MagicMock(), debounce_seconds=0)
        seen: list[NoteEvent] = []

        def listener(ev: NoteEvent) -> None:  # mirrors server._register_index_listener
            seen.append(ev)
            handler.mark_indexed(ev.path)

        src = vault / "projects/second-brain.md"
        on_note_change(listener)
        try:
            archive_rel = delete_note("projects/second-brain.md", vault)
            handler.on_moved(FileMovedEvent(str(src), str(vault / archive_rel)))
            time.sleep(0.1)
        finally:
            clear_listeners()

        assert not any(
            ev.event_type in (EventType.MOVED, EventType.MODIFIED) and ev.path.startswith("archives/")
            for ev in seen
        )
        assert [ev.event_type for ev in seen].count(EventType.DELETED) == 1


class TestRawDebounce:
    def _make(self, vault: Path) -> VaultEventHandler:
        (vault / "raw").mkdir(exist_ok=True)
        return VaultEventHandler(vault=vault, store=MagicMock(), debounce_seconds=0.2)

    def test_create_then_append_ingests_once_with_full_content(self, vault: Path, wait_until) -> None:
        handler = self._make(vault)
        f = vault / "raw/big.txt"
        seen: list[str] = []
        done = threading.Event()

        def fake_ingest(src, vault):
            seen.append(Path(src).read_text())
            done.set()

        with patch("alaya.watcher.ingest", side_effect=fake_ingest), \
             patch("alaya.watcher.emit") as mock_emit, \
             patch.object(handler, "_do_upsert") as mock_upsert:
            f.write_text("part1 ")
            ev = MagicMock(is_directory=False, src_path=str(f))
            handler.on_created(ev)
            time.sleep(0.05)
            assert seen == []  # not ingested at the first byte
            with f.open("a") as fh:
                fh.write("part2")
            handler.on_modified(ev)
            assert done.wait(5.0)
            time.sleep(0.4)
            handler.stop(timeout=5.0)
            assert seen == ["part1 part2"]
            mock_upsert.assert_not_called()
            mock_emit.assert_not_called()

    def test_move_into_raw_triggers_one_ingest(self, vault: Path) -> None:
        handler = self._make(vault)
        dest = vault / "raw/moved.pdf"
        dest.write_bytes(b"%PDF-1.4 fake")
        done = threading.Event()
        calls: list[str] = []

        def fake_ingest(src, vault):
            calls.append(src)
            done.set()

        with patch("alaya.watcher.ingest", side_effect=fake_ingest):
            ev = MagicMock(is_directory=False, src_path=str(vault / "elsewhere.pdf"), dest_path=str(dest))
            handler.on_moved(ev)
            assert done.wait(5.0)
            time.sleep(0.4)
            handler.stop(timeout=5.0)
        assert calls == [str(dest)]


def _child_can_lock_watcher(data_dir: str) -> None:
    import sys
    sys.exit(0 if try_lock_watcher(Path(data_dir)) is not None else 1)


def test_watcher_lock_is_held_by_one_process_at_a_time(tmp_path: Path) -> None:
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    data_dir = tmp_path / ".zk"

    def child_exitcode() -> int | None:
        p = ctx.Process(target=_child_can_lock_watcher, args=(str(data_dir),))
        p.start()
        p.join(timeout=60)
        return p.exitcode

    held = try_lock_watcher(data_dir)
    assert held is not None
    assert child_exitcode() == 1  # another process holds it
    held.close()
    assert child_exitcode() == 0  # released: the next process can take over


def test_cache_only_handler_refreshes_cache_without_indexing(vault: Path) -> None:
    from watchdog.events import FileModifiedEvent, FileMovedEvent

    cache = MagicMock()
    handler = CacheOnlyHandler(vault=vault, cache=cache)
    note = vault / "ideas" / "x.md"
    with patch("alaya.watcher.emit") as emit:
        handler.dispatch(FileModifiedEvent(str(note)))
        handler.dispatch(FileMovedEvent(str(note), str(vault / "ideas" / "y.md")))
        handler.dispatch(FileModifiedEvent(str(vault / ".obsidian" / "a.md")))
        handler.dispatch(FileModifiedEvent(str(vault / "ideas" / "img.png")))
    emit.assert_not_called()
    assert [c.args[0] for c in cache.invalidate.call_args_list] == ["ideas/x.md", "ideas/x.md", "ideas/y.md"]
