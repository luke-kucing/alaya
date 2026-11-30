"""Regression tests for security, Obsidian startup, sync, YAML tags, and durability fixes."""
from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest

from alaya.backend.config import detect_vault_type, get_backend, resolve_data_dir
from alaya.events import EventType, NoteEvent, clear_listeners, emit, on_note_change
from alaya.index.embedder import Chunk
from alaya.index.graph_store import get_graph_store, reset_graph_store
from alaya.index.store import VaultStore, get_store, reset_store, upsert_note
from alaya.vault import parse_note, resolve_note_path


class TestObsidianNeverFlipsToZk:
    def teardown_method(self) -> None:
        reset_store()
        reset_graph_store()

    def test_obsidian_vault_uses_obsidian_dir_across_two_starts(self, tmp_path: Path) -> None:
        vault = tmp_path / "obs_vault"
        (vault / ".obsidian").mkdir(parents=True)
        (vault / "hello.md").write_text("---\ntitle: Hello\n---\nBody\n")

        # Launch 1: initialize backend, store, graph_store (as server.main does)
        backend1 = get_backend(vault)
        assert backend1.config.vault_type == "obsidian"
        store1 = get_store(vault, data_dir=backend1.config.vectors_dir)
        graph1 = get_graph_store(vault, data_dir=backend1.config.data_dir)
        store1._get_table()
        graph1.stats()

        assert (vault / ".obsidian" / "vectors").is_dir()
        assert (vault / ".obsidian" / "graph.db").is_file()
        assert not (vault / ".zk").exists()

        # Launch 2: reset singletons and re-detect
        reset_store()
        reset_graph_store()
        assert detect_vault_type(vault) == "obsidian"
        assert resolve_data_dir(vault) == vault / ".obsidian"
        # Even bare get_store(vault) without data_dir resolves to .obsidian/vectors
        store2 = get_store(vault)
        assert store2.db_path == vault / ".obsidian" / "vectors"
        assert not (vault / ".zk").exists()


class TestResolveNotePathHardening:
    def test_blocks_git_config_and_protected_dirs(self, tmp_path: Path) -> None:
        vault = tmp_path / "v"
        (vault / ".git").mkdir(parents=True)
        (vault / ".git" / "config").write_text("[core]\n")
        (vault / ".obsidian").mkdir()
        (vault / ".zk").mkdir()

        for bad in (
            ".git/config",
            ".git/hooks/pre-commit.md",
            ".obsidian/workspace.json",
            ".obsidian/note.md",
            ".zk/config.toml",
            "alaya.toml",
            "script.sh",
        ):
            with pytest.raises(ValueError):
                resolve_note_path(bad, vault)

    def test_allows_normal_markdown_notes_and_dirs_when_opted_in(self, tmp_path: Path) -> None:
        vault = tmp_path / "v"
        (vault / "projects").mkdir(parents=True)
        assert resolve_note_path("projects/note.md", vault) == (vault / "projects/note.md").resolve()
        assert resolve_note_path("projects", vault, allow_dir=True) == (vault / "projects").resolve()
        with pytest.raises(ValueError):
            resolve_note_path(".git", vault, allow_dir=True)


class TestNormalizedEventPaths:
    def teardown_method(self) -> None:
        clear_listeners()

    def test_append_update_tags_move_delete_emit_normalized_paths(self, tmp_path: Path) -> None:
        from alaya.tools.structure import delete_note, move_note
        from alaya.tools.write import append_to_note, update_tags

        vault = tmp_path / "norm_vault"
        (vault / "ideas").mkdir(parents=True)
        (vault / "projects").mkdir(parents=True)
        (vault / "ideas" / "x.md").write_text("---\ntitle: X\ndate: 2026-01-01\n---\n\nHello.\n")

        seen: list[NoteEvent] = []
        on_note_change(seen.append)

        append_to_note("./ideas/x.md", "More", vault)
        assert seen[-1].path == "ideas/x.md"

        update_tags("./ideas/x.md", ["alpha"], [], vault)
        assert seen[-1].path == "ideas/x.md"

        move_note("./ideas/x.md", "projects", vault)
        assert seen[-1].event_type == EventType.MOVED
        assert seen[-1].old_path == "ideas/x.md"
        assert seen[-1].path == "projects/x.md"

        delete_note("./projects/x.md", vault)
        assert seen[-1].event_type == EventType.DELETED
        assert seen[-1].path == "projects/x.md"


class TestObsidianYamlTagsParsed:
    def test_block_and_flow_yaml_lists_and_inline_tags(self) -> None:
        block_md = "---\ntitle: Block\ndate: 2026-01-01\ntags:\n  - kubernetes\n  - infra\n---\n\nBody.\n"
        flow_md = "---\ntitle: Flow\ndate: 2026-01-01\ntags: [kubernetes, '#infra']\n---\n\nBody.\n"
        space_md = "---\ntitle: Space\ndate: 2026-01-01\ntags: kubernetes infra\n---\n\nBody.\n"

        assert parse_note(block_md).tags == ["kubernetes", "infra"]
        assert parse_note(flow_md).tags == ["kubernetes", "infra"]
        assert parse_note(space_md).tags == ["kubernetes", "infra"]


class TestIngestDurabilityAndSsrfRedirects:
    def teardown_method(self) -> None:
        reset_store()
        reset_graph_store()

    def test_ssrf_redirect_blocked_before_fetching_internal_target(self) -> None:
        from alaya.tools.ingest import _fetch_url

        redirect_resp = MagicMock()
        redirect_resp.status_code = 302
        redirect_resp.headers = {"location": "http://169.254.169.254/latest/meta-data/"}
        redirect_resp.url = httpx.URL("https://public.example.com/start")

        called_urls: list[str] = []

        def fake_get(url, **kwargs):
            assert kwargs.get("follow_redirects") is False
            called_urls.append(url)
            return redirect_resp

        with patch("httpx.get", side_effect=fake_get):
            with pytest.raises(ValueError, match="Blocked"):
                _fetch_url("https://public.example.com/start", _retries=1, _backoff=0)

        # Internal metadata endpoint must NEVER have been requested
        assert called_urls == ["https://public.example.com/start"]

    def test_ingested_url_persists_markdown_and_survives_reindex(self, tmp_path: Path) -> None:
        from alaya.index.reindex import reindex_all
        from alaya.tools.ingest import _index_content

        vault = tmp_path / "ingest_vault"
        (vault / ".obsidian").mkdir(parents=True)
        store = get_store(vault)

        fake_vec = np.ones(768, dtype=np.float32)
        with patch("alaya.index.embedder.embed_chunks", side_effect=lambda cs, **kw: [fake_vec for _ in cs]), \
             patch("alaya.index.reindex.embed_chunks", side_effect=lambda cs, **kw: [fake_vec for _ in cs]):
            n = _index_content(
                "https://example.com/article",
                "Zero Trust Guide",
                ["security"],
                "Zero trust networking assumes breach by default and verifies every request.",
                vault,
            )
            assert n >= 1
            saved_md = vault / "projects" / "zero-trust-guide.md"
            assert saved_md.is_file()
            assert "https://example.com/article" in saved_md.read_text()

            res = reindex_all(vault, store)
            assert res.notes_indexed == 1
            assert res.notes_deleted == 0
            assert "projects/zero-trust-guide.md" in store.get_indexed_paths()


class TestConcurrentUpsertAndMovedGraphSync:
    def teardown_method(self) -> None:
        clear_listeners()
        reset_store()
        reset_graph_store()

    def test_concurrent_upsert_note_produces_no_duplicate_chunks(self, tmp_path: Path) -> None:
        store = VaultStore(db_path=tmp_path / "vectors")
        chunk = Chunk("daily/2026-11-30.md", "Daily", [], "daily", "2026-11-30", 0, "hello world")
        vec = np.ones(768, dtype=np.float32)
        barrier = threading.Barrier(4)
        errors: list[Exception] = []

        def worker():
            try:
                barrier.wait()
                for _ in range(5):
                    upsert_note("daily/2026-11-30.md", [chunk], [vec], store)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert store.count() == 1

    def test_moved_event_updates_both_vector_and_graph_stores(self, tmp_path: Path) -> None:
        from alaya.server import _register_index_listener

        vault = tmp_path / "move_vault"
        (vault / "ideas").mkdir(parents=True)
        (vault / "projects").mkdir(parents=True)
        content = "---\ntitle: Idea One\ndate: 2026-01-01\n---\nLinks to [[Target]].\n"
        (vault / "ideas" / "one.md").write_text(content)

        store = get_store(vault)
        graph = get_graph_store(vault)
        vec = np.ones(768, dtype=np.float32)

        with patch("alaya.index.embedder.embed_chunks", side_effect=lambda cs, **kw: [vec for _ in cs]):
            _register_index_listener(vault)
            emit(NoteEvent(EventType.CREATED, "ideas/one.md"))
            assert "ideas/one.md" in store.get_indexed_paths()
            assert graph.neighbors("note:ideas/one.md")

            (vault / "ideas" / "one.md").rename(vault / "projects" / "one.md")
            emit(NoteEvent(EventType.MOVED, "projects/one.md", old_path="ideas/one.md"))

            assert "ideas/one.md" not in store.get_indexed_paths()
            assert "projects/one.md" in store.get_indexed_paths()
            assert not graph.neighbors("note:ideas/one.md")
            assert graph.neighbors("note:projects/one.md")
