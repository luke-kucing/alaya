"""Regression tests for security, Obsidian startup, sync, YAML tags, and durability fixes."""
from __future__ import annotations

import threading
import time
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

        called: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            called.append(request)
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})

        real_client = httpx.Client
        public = [(2, 1, 6, "", ("93.184.216.34", 0))]
        with patch("socket.getaddrinfo", return_value=public), \
             patch("httpx.Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)):
            with pytest.raises(ValueError, match="Blocked"):
                _fetch_url("https://public.example.com/start", _retries=1, _backoff=0)

        # Internal metadata endpoint must NEVER have been requested
        assert [(str(r.url), r.headers["host"]) for r in called] == [
            ("https://93.184.216.34/start", "public.example.com"),
        ]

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
        from alaya.index.worker import wait_for_index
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
            assert graph.neighbors("note:ideas/one.md")  # graph is synchronous
            assert wait_for_index(timeout=30)
            assert "ideas/one.md" in store.get_indexed_paths()

            (vault / "ideas" / "one.md").rename(vault / "projects" / "one.md")
            emit(NoteEvent(EventType.MOVED, "projects/one.md", old_path="ideas/one.md"))

            assert not graph.neighbors("note:ideas/one.md")
            assert graph.neighbors("note:projects/one.md")
            assert wait_for_index(timeout=30)
            assert "ideas/one.md" not in store.get_indexed_paths()
            assert "projects/one.md" in store.get_indexed_paths()

    def test_write_returns_before_embedding_finishes(self, tmp_path: Path) -> None:
        from alaya.index.worker import wait_for_index
        from alaya.server import _register_index_listener

        vault = tmp_path / "slow_vault"
        vault.mkdir()
        (vault / "a.md").write_text("---\ntitle: A\n---\nBody.\n")
        store = get_store(vault)
        vec = np.ones(768, dtype=np.float32)
        started, release = threading.Event(), threading.Event()

        def slow_embed(chunks, **kw):
            started.set()
            release.wait(30)
            return [vec for _ in chunks]

        with patch("alaya.index.embedder.embed_chunks", side_effect=slow_embed):
            _register_index_listener(vault)
            try:
                emit(NoteEvent(EventType.MODIFIED, "a.md"))  # returns while embed is blocked
                assert started.wait(30)
                assert "a.md" not in store.get_indexed_paths()
            finally:
                release.set()
            assert wait_for_index(timeout=30)
        assert "a.md" in store.get_indexed_paths()

    def test_worker_survives_a_failed_job(self, tmp_path: Path) -> None:
        from alaya.index import health
        from alaya.index.worker import wait_for_index
        from alaya.server import _register_index_listener

        vault = tmp_path / "flaky_vault"
        vault.mkdir()
        for name in ("bad", "good"):
            (vault / f"{name}.md").write_text(f"---\ntitle: {name}\n---\nBody.\n")
        store = get_store(vault)
        vec = np.ones(768, dtype=np.float32)

        def embed(chunks, **kw):
            if chunks and chunks[0].path == "bad.md":
                raise RuntimeError("embedder down")
            return [vec for _ in chunks]

        with patch("alaya.index.embedder.embed_chunks", side_effect=embed):
            _register_index_listener(vault)
            emit(NoteEvent(EventType.CREATED, "bad.md"))
            emit(NoteEvent(EventType.CREATED, "good.md"))
            assert wait_for_index(timeout=30)
        assert "good.md" in store.get_indexed_paths()
        assert "bad.md" not in store.get_indexed_paths()
        assert "bad.md" in health.get_status()["failed_paths"]


# =========================================================================
# Audit round 2 (v0.6.3 hardening) — findings #1–#16
# =========================================================================


class TestRound2FrontmatterSafety:
    """Findings #1, #2, #13: surgical frontmatter updates never wipe or corrupt YAML."""

    def test_consolidate_stamp_preserves_malformed_frontmatter(self, tmp_path: Path) -> None:
        from alaya.tools.consolidate import _stamp_consolidated

        note = tmp_path / "ideas" / "meeting.md"
        note.parent.mkdir(parents=True)
        note.write_text(
            "---\n"
            "title: Meeting: Q3 plan\n"
            "tags: [work, planning]\n"
            "status: active\n"
            "---\n\n"
            "Notes about Q3.\n"
        )

        assert _stamp_consolidated(tmp_path, "ideas/meeting.md", "2026-04-01T00:00:00+00:00")
        updated = note.read_text()
        assert "title: Meeting: Q3 plan" in updated
        assert "tags: [work, planning]" in updated
        assert "status: active" in updated
        assert 'consolidated_at: "2026-04-01T00:00:00+00:00"' in updated

    def test_delete_note_reason_with_colon_and_newline_stays_valid_yaml(self, tmp_path: Path) -> None:
        import yaml

        from alaya.tools.structure import delete_note

        note = tmp_path / "ideas" / "old.md"
        note.parent.mkdir(parents=True)
        note.write_text("---\ntitle: Old Note\n---\n\nBody.\n")

        archived = delete_note(
            "ideas/old.md",
            tmp_path,
            reason="duplicate: see B\ninjected: bad\n---\nbody",
        )
        content = (tmp_path / archived).read_text()
        fm_block = content.split("---\n", 2)[1]
        parsed = yaml.safe_load(fm_block)
        assert parsed["title"] == "Old Note"
        assert parsed["archived_reason"] == "duplicate: see B\ninjected: bad\n---\nbody"
        assert "injected" not in parsed

    def test_graph_add_relations_preserves_malformed_frontmatter(self, tmp_path: Path) -> None:
        from alaya.tools.graph import graph_add_relations

        (tmp_path / ".obsidian").mkdir()
        note = tmp_path / "ideas" / "rel.md"
        note.parent.mkdir(parents=True)
        note.write_text("---\ntitle: Meeting: Q3 plan\n---\n\nBody.\n")

        graph_add_relations(
            "ideas/rel.md",
            [{"src": "Alice", "relation": "leads", "dst": "Q3"}],
            tmp_path,
        )
        updated = note.read_text()
        assert "title: Meeting: Q3 plan" in updated
        assert '"relation": "leads"' in updated


class TestRound2RenameAndWikilinks:
    """Findings #3, #6, #7, #14: aliased/heading links, empty slugs, shortest-path stem."""

    def test_rename_updates_exact_aliased_and_heading_links(self, tmp_path: Path) -> None:
        from alaya.tools.structure import find_references, preview_rename, rename_note

        (tmp_path / "ideas").mkdir()
        (tmp_path / "ideas" / "old.md").write_text("---\ntitle: Old\n---\n\nTarget.\n")
        linker = tmp_path / "ideas" / "linker.md"
        linker.write_text(
            "---\ntitle: Linker\n---\n\n"
            "See [[Old]], [[Old|my alias]], [[Old#Sec]], [[Old#Sec|sec alias]], and [[Oldest]].\n"
        )

        refs = find_references("Old", tmp_path)
        assert [r["path"] for r in refs] == ["ideas/linker.md"]

        preview = preview_rename("ideas/old.md", "New", tmp_path)
        assert "4 links" in preview

        rename_note("ideas/old.md", "New", tmp_path)
        updated = linker.read_text()
        assert "[[New]]" in updated
        assert "[[New|my alias]]" in updated
        assert "[[New#Sec]]" in updated
        assert "[[New#Sec|sec alias]]" in updated
        assert "[[Oldest]]" in updated
        assert "[[Old]" not in updated and "[[Old|" not in updated and "[[Old#" not in updated

    def test_rename_rejects_punctuation_only_title(self, tmp_path: Path) -> None:
        from alaya.tools.structure import preview_rename, rename_note

        note = tmp_path / "a.md"
        note.write_text("---\ntitle: A\n---\n\nBody.\n")

        with pytest.raises(ValueError, match="alphanumeric"):
            preview_rename("a.md", "???", tmp_path)
        with pytest.raises(ValueError, match="alphanumeric"):
            rename_note("a.md", "???", tmp_path)
        assert note.exists()
        assert not (tmp_path / ".md").exists()

    def test_obsidian_backlinks_match_heading_and_folder_links_and_shortest_path(
        self, tmp_path: Path
    ) -> None:
        from alaya.backend.config import load_vault_config
        from alaya.backend.obsidian import ObsidianBackend
        from alaya.cache import VaultMetadataCache

        vault_dir = tmp_path / "obs_vault"
        (vault_dir / ".obsidian").mkdir(parents=True)
        (vault_dir / "target.md").write_text("---\ntitle: Target\n---\n\nRoot.\n")
        (vault_dir / "deep" / "nested").mkdir(parents=True)
        (vault_dir / "deep" / "nested" / "target.md").write_text("---\ntitle: Deep Target\n---\n\nDeep.\n")
        (vault_dir / "linker.md").write_text(
            "---\ntitle: Linker\n---\n\nSee [[target#Section]] and [[deep/nested/target#Intro|alias]].\n"
        )

        cache = VaultMetadataCache(vault_dir)
        cache.warm()
        # Shortest path wins on stem collision (Obsidian rule)
        assert cache.stem_to_path("target") == "target.md"
        assert "linker.md" in cache.get_inlinks("target.md")

        cfg = load_vault_config(vault_dir)
        backend_uncached = ObsidianBackend(cfg, cache=None)
        backend_cached = ObsidianBackend(cfg, cache=cache)

        assert [e.path for e in backend_uncached.get_backlinks("target.md")] == ["linker.md"]
        assert [e.path for e in backend_cached.get_backlinks("target.md")] == ["linker.md"]
        assert backend_uncached.resolve_wikilink("target#Section") == vault_dir / "target.md"
        assert backend_cached.resolve_wikilink("target#Section") == vault_dir / "target.md"


class TestRound2UpdateTagsAndSlugify:
    """Findings #4 and #15: Obsidian YAML tags, horizontal rules, and 80-char slug cap."""

    def test_update_tags_edits_yaml_frontmatter_tags(self, tmp_path: Path) -> None:
        from alaya.tools.write import update_tags
        from alaya.vault import parse_note

        note = tmp_path / "obs.md"
        note.write_text("---\ntitle: Obsidian Note\ntags: [x]\n---\n\nBody.\n")

        update_tags("obs.md", add=["y"], remove=[], vault=tmp_path)
        assert parse_note(note.read_text()).tags == ["x", "y"]

        update_tags("obs.md", add=[], remove=["x"], vault=tmp_path)
        assert parse_note(note.read_text()).tags == ["y"]

    def test_update_tags_ignores_mid_body_horizontal_rules(self, tmp_path: Path) -> None:
        from alaya.tools.write import update_tags

        note = tmp_path / "plain.md"
        note.write_text("# Heading\n\n---\nMiddle section\n---\n\nEnd.\n")

        update_tags("plain.md", add=["alpha"], remove=[], vault=tmp_path)
        lines = note.read_text().splitlines()
        assert lines[0] == "#alpha"
        assert lines[1] == "# Heading"

    def test_long_title_slug_is_capped_at_80_chars(self, tmp_path: Path) -> None:
        from alaya.tools.write import create_note

        long_title = "very long title word " * 20
        rel = create_note(long_title, "ideas", [], "Body", tmp_path)
        stem = Path(rel).stem
        assert 1 <= len(stem) <= 80
        assert (tmp_path / rel).exists()


class TestRound2SecurityConfirmAndWatcher:
    """Findings #5, #8, #9, #11, #12, #16."""

    def test_push_external_tool_requires_confirmation(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import asyncio
        from unittest.mock import patch

        from fastmcp import FastMCP

        from alaya.tools import external

        monkeypatch.delenv("ALAYA_CONFIRM_MODE", raising=False)
        note = tmp_path / "projects" / "secret.md"
        note.parent.mkdir(parents=True)
        note.write_text("---\ntitle: Private Note\n---\n\nTop secret body.\n")

        mcp = FastMCP(name="alaya-test-external")
        external._register(mcp, tmp_path)
        push_tool = {t.name: t.fn for t in asyncio.run(mcp.list_tools())}["push_external"]

        with patch("alaya.tools.providers.github.GitHubProvider.create_item", return_value="https://github.com/o/r/issues/1") as mock_create:
            proposal = push_tool(note_path="projects/secret.md", target="github")
            assert "CONFIRM REQUIRED" in proposal
            assert "Private Note" in proposal
            mock_create.assert_not_called()

            token = proposal.split('confirm_token="')[1].split('"')[0]
            url = push_tool(note_path="projects/secret.md", target="github", confirm_token=token)
            assert url == "https://github.com/o/r/issues/1"
            mock_create.assert_called_once()

    def test_ssrf_blocks_tailscale_cgnat_range(self) -> None:
        from alaya.tools.ingest import _validate_url

        for url in (
            "http://100.64.0.1/secret",
            "http://100.100.100.100/magicdns",
            "http://100.127.255.254/",
            "http://[::ffff:100.64.0.1]/",
        ):
            with pytest.raises(ValueError, match="Blocked private/internal IP"):
                _validate_url(url)

    def test_raw_md_skipped_by_watcher_and_reindex(self, tmp_path: Path) -> None:

        from alaya.index.reindex import _iter_indexable_md
        from alaya.watcher import VaultEventHandler

        vault_dir = tmp_path / "raw_vault"
        (vault_dir / "raw").mkdir(parents=True)
        raw_md = vault_dir / "raw" / "dropped.md"
        raw_md.write_text("# Dropped\n")
        normal_md = vault_dir / "ideas" / "real.md"
        normal_md.parent.mkdir()
        normal_md.write_text("# Real\n")

        indexed = [str(p.relative_to(vault_dir)) for p in _iter_indexable_md(vault_dir)]
        assert indexed == ["ideas/real.md"]

        handler = VaultEventHandler(vault_dir, MagicMock(), debounce_seconds=0.05)
        event = MagicMock(is_directory=False, src_path=str(raw_md))
        with patch("alaya.watcher.ingest"), patch("alaya.watcher.emit") as mock_emit:
            handler.on_modified(event)  # raw/ is ingested (debounced), never indexed as a note
            time.sleep(0.2)
            handler.stop()
            mock_emit.assert_not_called()

    def test_path_lock_is_reentrant_and_supports_nested_distinct_paths(self, tmp_path: Path) -> None:
        import subprocess
        import sys

        from alaya.tools._locks import get_path_lock

        a = tmp_path / "a.md"
        b = tmp_path / "b.md"
        with get_path_lock(a):
            with get_path_lock(a):
                with get_path_lock(b):
                    a.write_text("ok")
        assert a.read_text() == "ok"

        # Cross-process exclusion: two processes appending concurrently lose zero lines
        shared = tmp_path / "shared.md"
        shared.write_text("---\ntitle: Shared\n---\n")
        script = (
            "from pathlib import Path; "
            "from alaya.tools.write import append_to_note; "
            f"v = Path({str(tmp_path)!r}); "
            "import sys; tag = sys.argv[1]; "
            "[append_to_note('shared.md', f'{tag}-{i}', v) for i in range(15)]"
        )
        p1 = subprocess.Popen([sys.executable, "-c", script, "p1"])
        p2 = subprocess.Popen([sys.executable, "-c", script, "p2"])
        assert p1.wait(timeout=30) == 0
        assert p2.wait(timeout=30) == 0
        lines = shared.read_text().splitlines()
        for i in range(15):
            assert f"p1-{i}" in lines
            assert f"p2-{i}" in lines

    def test_dead_config_shim_removed(self) -> None:
        import importlib.util

        assert importlib.util.find_spec("alaya.config") is None


class TestCheckpointLinks:
    """#277: every checkpoint is agents/<sid>/checkpoint.md, so links must be path-qualified."""

    @pytest.mark.parametrize("obsidian", [True, False])
    def test_supersede_links_point_at_the_right_session(self, tmp_path, obsidian):
        from alaya.backend.config import load_vault_config
        from alaya.backend.obsidian import ObsidianBackend
        from alaya.tools.memory import memory_checkpoint, memory_resume
        from alaya.vault import parse_frontmatter

        (tmp_path / ".obsidian").mkdir()
        backend = ObsidianBackend(load_vault_config(tmp_path)) if obsidian else None
        memory_checkpoint("s1", "a", "one", tmp_path, backend=backend)
        memory_checkpoint("s2", "a", "two", tmp_path, supersedes=["agents/s1/checkpoint.md"], backend=backend)

        s1 = parse_frontmatter((tmp_path / "agents/s1/checkpoint.md").read_text())[0]
        s2 = parse_frontmatter((tmp_path / "agents/s2/checkpoint.md").read_text())[0]
        assert s1["superseded_by"] == "[[agents/s2/checkpoint]]"
        assert s2["supersedes"] == ["[[agents/s1/checkpoint]]"]
        if obsidian:
            assert backend.resolve_wikilink("agents/s2/checkpoint") == tmp_path / "agents/s2/checkpoint.md"
        # resume follows the link to the other session, not back to itself
        assert "### `agents/s2/checkpoint.md`" in memory_resume("s1", tmp_path, backend=backend)


def test_linked_notes_without_backend_stays_in_vault(tmp_path: Path) -> None:
    from alaya.tools.memory import _linked_notes

    vault = tmp_path / "vault"
    vault.mkdir()
    (tmp_path / "secret.md").write_text("outside")
    (vault / "inside.md").write_text("inside")
    found = _linked_notes("[[../secret]] [[inside]]", vault)
    assert [p for p, _ in found] == ["inside.md"]

def test_enrich_waits_for_queued_index_work(tmp_path: Path) -> None:
    """#259: enrichment must not race a queued upsert of the same note."""
    from alaya.index import worker
    from alaya.tools.enrich import enrich_chunk_context

    worker.ensure_worker()
    release, ran = threading.Event(), []
    worker.submit(lambda: (release.wait(5), ran.append(1)))
    threading.Timer(0.2, release.set).start()
    enrich_chunk_context("notes/a.md", 0, "ctx", tmp_path)
    assert ran == [1]
