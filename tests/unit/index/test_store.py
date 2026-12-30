"""Unit tests for LanceDB store — DB operations use a real in-memory/tmp table."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from alaya.index.embedder import Chunk
from alaya.index.store import (
    VaultStore,
    _sq,
    _sq_like,
    delete_note_from_index,
    get_store,
    hybrid_search,
    reset_store,
    upsert_note,
)


def _make_chunks(path: str, text: str = "Some content about kubernetes and helm.") -> list[Chunk]:
    return [
        Chunk(
            path=path,
            title=path.split("/")[-1].replace(".md", ""),
            tags=["test"],
            directory=path.split("/")[0],
            modified_date="2026-02-01",
            chunk_index=0,
            text=text,
        )
    ]


def _fake_embeddings(chunks: list[Chunk]) -> list[np.ndarray]:
    return [np.random.rand(768).astype(np.float32) for _ in chunks]


class TestUpsertNote:
    def test_note_indexed_and_retrievable(self, vault: Path, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        chunks = _make_chunks("resources/kubernetes-notes.md")
        embeddings = _fake_embeddings(chunks)
        upsert_note("resources/kubernetes-notes.md", chunks, embeddings, store)
        assert store.count() == 1

    def test_upsert_replaces_existing_chunks(self, vault: Path, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        chunks_v1 = _make_chunks("resources/kubernetes-notes.md", "Version 1 content.")
        chunks_v2 = _make_chunks("resources/kubernetes-notes.md", "Version 2 content.")

        upsert_note("resources/kubernetes-notes.md", chunks_v1, _fake_embeddings(chunks_v1), store)
        upsert_note("resources/kubernetes-notes.md", chunks_v2, _fake_embeddings(chunks_v2), store)

        assert store.count() == 1  # replaced, not doubled

    def test_multiple_notes_indexed(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        for path in ["projects/second-brain.md", "resources/kubernetes-notes.md"]:
            chunks = _make_chunks(path)
            upsert_note(path, chunks, _fake_embeddings(chunks), store)
        assert store.count() == 2


class TestCompaction:
    """#387: LanceDB leaves one fragment per write; compaction keeps recall flat as the vault grows."""

    def _write(self, store: VaultStore, n: int) -> None:
        for i in range(n):
            path = f"notes/n{i}.md"
            chunks = _make_chunks(path, f"note {i} about kubernetes")
            upsert_note(path, chunks, _fake_embeddings(chunks), store)

    def test_compact_merges_fragments_and_keeps_rows(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        with patch("alaya.index.store._COMPACT_EVERY", 10**9):
            self._write(store, 6)
        table = store._get_table()
        assert table.stats()["fragment_stats"]["num_fragments"] == 6
        store.compact()
        assert table.stats()["fragment_stats"]["num_fragments"] == 1
        assert store.count() == 6

    def test_writes_trigger_compaction_every_n(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        with patch("alaya.index.store._COMPACT_EVERY", 3), patch.object(store, "compact", wraps=store.compact) as spy:
            self._write(store, 7)
            delete_note_from_index("notes/n0.md", store)
            delete_note_from_index("notes/n1.md", store)
        assert spy.call_count == 3  # after writes 3, 6 and 9 (7 upserts + 2 deletes)

    def test_failed_compaction_does_not_break_writes(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        store._get_table()
        with patch("alaya.index.store._COMPACT_EVERY", 1), \
             patch.object(type(store._table), "optimize", side_effect=OSError("disk full")):
            self._write(store, 2)
        assert store.count() == 2


class TestDeleteNoteFromIndex:
    def test_removes_chunks_for_path(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        chunks = _make_chunks("ideas/voice-capture.md")
        upsert_note("ideas/voice-capture.md", chunks, _fake_embeddings(chunks), store)
        assert store.count() == 1

        delete_note_from_index("ideas/voice-capture.md", store)
        assert store.count() == 0

    def test_delete_nonexistent_is_noop(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        # should not raise
        delete_note_from_index("ideas/ghost.md", store)

    def test_path_with_single_quote_does_not_crash(self, tmp_path: Path) -> None:
        # Single quotes in paths must be escaped to avoid malformed filter expressions.
        store = VaultStore(tmp_path / "lance")
        path = "ideas/it's-complicated.md"
        chunks = _make_chunks(path)
        upsert_note(path, chunks, _fake_embeddings(chunks), store)
        assert store.count() == 1
        # Must not raise or leave ghost entries
        delete_note_from_index(path, store)
        assert store.count() == 0


class TestHybridSearch:
    def test_returns_results(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        chunks = _make_chunks("resources/kubernetes-notes.md", "kubernetes helm charts argocd")
        embeddings = _fake_embeddings(chunks)
        upsert_note("resources/kubernetes-notes.md", chunks, embeddings, store)

        query_embedding = np.random.rand(768).astype(np.float32)
        results = hybrid_search("kubernetes", query_embedding, store, limit=5)
        assert isinstance(results, list)

    def test_keyword_side_of_hybrid_runs(self, tmp_path: Path) -> None:
        """Native hybrid search must not silently fall back to vector-only: with identical
        vectors, only the BM25 side can put the keyword match first."""
        store = VaultStore(tmp_path / "lance")
        vec = np.ones(768, dtype=np.float32)
        for path, text in [("a/other.md", "notes about gardening and soil"),
                           ("a/target.md", "brewing notes on zymurgy and yeast")]:
            upsert_note(path, _make_chunks(path, text), [vec], store)
        with patch("alaya.index.store._vector_search", side_effect=AssertionError("fell back")):
            results = hybrid_search("zymurgy", vec, store, limit=2)
        assert results[0]["path"] == "a/target.md"

    def test_empty_index_returns_empty(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        query_embedding = np.random.rand(768).astype(np.float32)
        results = hybrid_search("anything", query_embedding, store, limit=5)
        assert results == []

    def test_directory_filter_applied(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        for path, text in [
            ("resources/kubernetes-notes.md", "kubernetes content"),
            ("projects/second-brain.md", "project content"),
        ]:
            chunks = _make_chunks(path, text)
            upsert_note(path, chunks, _fake_embeddings(chunks), store)

        query_embedding = np.random.rand(768).astype(np.float32)
        results = hybrid_search("content", query_embedding, store, directory="resources", limit=5)
        for r in results:
            assert r["directory"] == "resources"

    def test_nested_directory_filter_matches_the_subtree(self, tmp_path: Path) -> None:
        # the directory column holds only the top-level folder (#413)
        store = VaultStore(tmp_path / "lance")
        for path in ["conf/search/deep.md", "conf/top.md", "conf/search_other/x.md", "other/search/y.md"]:
            chunks = _make_chunks(path, "content")
            upsert_note(path, chunks, _fake_embeddings(chunks), store)

        query_embedding = np.random.rand(768).astype(np.float32)
        nested = hybrid_search("content", query_embedding, store, directory="conf/search", limit=5)
        assert [r["path"] for r in nested] == ["conf/search/deep.md"]
        top = hybrid_search("content", query_embedding, store, directory="conf/", limit=5)
        assert {r["path"] for r in top} == {"conf/search/deep.md", "conf/top.md", "conf/search_other/x.md"}

    def test_tags_filter_excludes_non_matching(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        # kubernetes note has tag 'kubernetes'; project note has tag 'project'
        k_chunks = [Chunk(
            path="resources/kubernetes-notes.md",
            title="kubernetes-notes",
            tags=["kubernetes", "reference"],
            directory="resources",
            modified_date="2026-02-01",
            chunk_index=0,
            text="kubernetes helm charts",
        )]
        p_chunks = [Chunk(
            path="projects/second-brain.md",
            title="second-brain",
            tags=["project"],
            directory="projects",
            modified_date="2026-02-23",
            chunk_index=0,
            text="project planning content",
        )]
        upsert_note("resources/kubernetes-notes.md", k_chunks, _fake_embeddings(k_chunks), store)
        upsert_note("projects/second-brain.md", p_chunks, _fake_embeddings(p_chunks), store)

        query_embedding = np.random.rand(768).astype(np.float32)
        results = hybrid_search("content", query_embedding, store, tags=["kubernetes"], limit=5)
        # every result should come from the kubernetes note (tag filter applied)
        for r in results:
            assert "kubernetes" in r["path"]


class TestGetStore:
    def test_returns_same_instance_for_same_vault(self, tmp_path: Path) -> None:
        reset_store()
        s1 = get_store(tmp_path)
        s2 = get_store(tmp_path)
        assert s1 is s2

    def test_returns_different_instance_for_different_vault(self, tmp_path: Path) -> None:
        reset_store()
        vault_a = tmp_path / "vault_a"
        vault_b = tmp_path / "vault_b"
        vault_a.mkdir()
        vault_b.mkdir()
        s1 = get_store(vault_a)
        s2 = get_store(vault_b)
        assert s1 is not s2

    def test_reset_store_clears_cache(self, tmp_path: Path) -> None:
        reset_store()
        s1 = get_store(tmp_path)
        reset_store()
        s2 = get_store(tmp_path)
        assert s1 is not s2


class TestSqlEscape:
    """Verify _sq centralises SQL filter escaping correctly."""

    def test_plain_string_unchanged(self):
        assert _sq("projects/foo.md") == "projects/foo.md"

    def test_single_quote_doubled(self):
        assert _sq("it's/note.md") == "it''s/note.md"

    def test_multiple_single_quotes(self):
        assert _sq("a'b'c") == "a''b''c"

    def test_double_quote_untouched(self):
        # double quotes are not special in SQL string literals
        assert _sq('say "hello"') == 'say "hello"'

    def test_unicode_apostrophe_not_confused(self):
        # U+2019 RIGHT SINGLE QUOTATION MARK — not the same as ASCII '
        assert _sq("it\u2019s") == "it\u2019s"

    def test_empty_string(self):
        assert _sq("") == ""

    def test_backslash_untouched(self):
        assert _sq("path\\to\\file") == "path\\to\\file"


class TestSqlLikeEscape:
    """_sq_like must escape LIKE wildcards in addition to single quotes."""

    def test_plain_string_unchanged(self):
        assert _sq_like("kubernetes") == "kubernetes"

    def test_percent_escaped(self):
        assert _sq_like("%") == "\\%"

    def test_underscore_escaped(self):
        assert _sq_like("_") == "\\_"

    def test_single_quote_doubled(self):
        assert _sq_like("it's") == "it''s"

    def test_combined_wildcards_and_quote(self):
        assert _sq_like("%_it's_%") == "\\%\\_it''s\\_\\%"

    def test_empty_string(self):
        assert _sq_like("") == ""

    def test_normal_tag_unchanged(self):
        assert _sq_like("kubernetes") == "kubernetes"


class TestSchemaMigration:
    """VaultStore drops and recreates the table on schema mismatch, then sets needs_reindex."""

    def test_schema_mismatch_raises_value_error_drops_and_recreates(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        fake_table = MagicMock()
        fake_db = MagicMock()

        call_count = {"n": 0}

        def create_table_side_effect(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise ValueError("Schema mismatch")
            return fake_table

        fake_db.create_table.side_effect = create_table_side_effect

        with patch.object(store, "_connect", return_value=fake_db):
            table = store._get_table()

        fake_db.drop_table.assert_called_once_with("notes")
        assert call_count["n"] == 2
        assert table is fake_table
        assert store.take_needs_reindex() is True

    def test_take_needs_reindex_clears_flag(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        fake_table = MagicMock()
        fake_db = MagicMock()

        call_count = {"n": 0}

        def create_table_side_effect(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise ValueError("Schema mismatch")
            return fake_table

        fake_db.create_table.side_effect = create_table_side_effect

        with patch.object(store, "_connect", return_value=fake_db):
            store._get_table()

        assert store.take_needs_reindex() is True
        assert store.take_needs_reindex() is False

    def test_no_mismatch_needs_reindex_false(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        fake_table = MagicMock()
        fake_table.count_rows.return_value = 0
        fake_db = MagicMock()
        fake_db.create_table.return_value = fake_table

        with patch.object(store, "_connect", return_value=fake_db):
            store._get_table()

        assert store.take_needs_reindex() is False


class TestGetStoreConcurrency:
    """get_store() must return the same instance under concurrent first-time calls."""

    def test_concurrent_get_store_returns_same_instance(self, tmp_path):
        import threading

        from alaya.index.store import get_store, reset_store

        reset_store()
        results = []
        errors = []
        barrier = threading.Barrier(10)

        def fetch():
            try:
                barrier.wait()
                results.append(get_store(tmp_path))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=fetch) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        # All threads must have received the exact same instance
        assert len(results) == 10
        assert all(s is results[0] for s in results), "Multiple VaultStore instances created"


class TestIndexFormat:
    """#189: indexes written before note_type was kept get one full reindex."""

    def _populated(self, tmp_path: Path) -> Path:
        store = VaultStore(tmp_path / "lance")
        chunks = _make_chunks("ideas/a.md")
        upsert_note("ideas/a.md", chunks, _fake_embeddings(chunks), store)
        return tmp_path / "lance"

    def test_old_populated_index_is_reindexed_once(self, tmp_path: Path) -> None:
        db = self._populated(tmp_path)
        (db / "index_format").unlink()  # as written by a pre-#189 alaya

        store = VaultStore(db)
        store._get_table()
        assert store.take_needs_reindex() is True

        again = VaultStore(db)  # reindex hasn't finished: still flagged
        again._get_table()
        assert again.take_needs_reindex() is True

        again.mark_index_current()  # what a successful reindex_all does
        done = VaultStore(db)
        done._get_table()
        assert done.take_needs_reindex() is False

    def test_sparse_model_change_clears_postings_and_reindexes_once(self, tmp_path: Path, monkeypatch) -> None:
        # #284: turning a sparse model on (or switching it) must not leave old/missing postings
        db = self._populated(tmp_path)
        monkeypatch.setenv("ALAYA_SPARSE_MODEL", "model-a")
        store = VaultStore(db)
        with patch.object(type(store.sparse_index), "clear") as clear:
            store._get_table()
        assert clear.called and store.take_needs_reindex() is True

        store.mark_index_current()  # successful backfill records the model
        same = VaultStore(db)
        same._get_table()
        assert same.take_needs_reindex() is False

        monkeypatch.setenv("ALAYA_SPARSE_MODEL", "model-b")
        switched = VaultStore(db)
        switched._get_table()
        assert switched.take_needs_reindex() is True

        # off then back on to the recorded model still rebuilds: postings went stale while off
        monkeypatch.setenv("ALAYA_SPARSE_MODEL", "off")
        VaultStore(db)._get_table()
        monkeypatch.setenv("ALAYA_SPARSE_MODEL", "model-b")
        back = VaultStore(db)
        back._get_table()
        assert back.take_needs_reindex() is True

    def test_failed_reindex_leaves_marker_old(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from alaya.index.reindex import reindex_all

        db = self._populated(tmp_path)
        (db / "index_format").unlink()
        vault = tmp_path / "vault"
        (vault / "ideas").mkdir(parents=True)
        (vault / "ideas/a.md").write_text("# A\n\nbody text\n")  # failed notes keep their old rows

        store = VaultStore(db)
        store._get_table()
        with patch("alaya.index.reindex.embed_chunks", side_effect=RuntimeError("killed")):
            assert reindex_all(vault, store).notes_skipped == 1  # per-note failure no longer aborts (#272)

        again = VaultStore(db)
        again._get_table()
        assert again.take_needs_reindex() is True

    def test_new_index_needs_no_reindex(self, tmp_path: Path) -> None:
        db = self._populated(tmp_path)  # created by this version, marker written
        assert (db / "index_format").read_text() == "3"
        store = VaultStore(db)
        store._get_table()
        assert store.take_needs_reindex() is False


class TestCrossEncoderRerank:
    def test_logits_become_probabilities_in_order(self, monkeypatch):
        # #190: raw negative logits fell under the corrective cutoff and emptied results.
        from alaya.index import store

        class FakeModel:
            def predict(self, pairs):
                return [-3.0, 2.0, -8.0]

        monkeypatch.setattr(store, "_get_cross_encoder", lambda: FakeModel())
        results = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
        out = store._cross_encoder_rerank("q", results, limit=2)
        assert [r["text"] for r in out] == ["b", "a"]
        assert all(0.0 < r["score"] < 1.0 for r in out)
        assert out[0]["score"] == 0.881  # sigmoid(2.0)

    def test_preserves_order_for_deeply_negative_logits(self, monkeypatch):
        from alaya.index import store

        class FakeModel:
            def predict(self, pairs):
                return [-12.0, -8.5, -10.0]

        monkeypatch.setattr(store, "_get_cross_encoder", lambda: FakeModel())
        results = [{"text": "worst"}, {"text": "best"}, {"text": "mid"}]
        out = store._cross_encoder_rerank("q", results, limit=3)
        assert [r["text"] for r in out] == ["best", "mid", "worst"]
        assert out[0]["_logit"] == -8.5

    def test_multi_chunk_rerank_applies_rank_penalty_diversity(self, monkeypatch):
        from alaya.index import store

        class FakeModel:
            def predict(self, pairs):
                # a.md has 3 top-logit chunks, b/c/d have lower logits
                return [5.0, 4.5, 4.0, 2.0, 1.5, 1.0]

        monkeypatch.setattr(store, "_get_cross_encoder", lambda: FakeModel())
        results = [
            {"path": "a.md", "chunk_index": 0, "text": "a0"},
            {"path": "a.md", "chunk_index": 1, "text": "a1"},
            {"path": "a.md", "chunk_index": 2, "text": "a2"},
            {"path": "b.md", "chunk_index": 0, "text": "b0"},
            {"path": "c.md", "chunk_index": 0, "text": "c0"},
            {"path": "d.md", "chunk_index": 0, "text": "d0"},
        ]
        out = store._cross_encoder_rerank("q", results, limit=6, max_chunks_per_note=3, rank_penalty=2)
        # Top 3 distinct notes lead before a.md's 2nd chunk interleaves.
        assert [(r["path"], r["chunk_index"]) for r in out[:4]] == [
            ("a.md", 0), ("b.md", 0), ("c.md", 0), ("a.md", 1),
        ]
        assert out[0]["_logit"] == 5.0


class TestRetrievalContracts:
    """Unmocked LanceDB contract tests for scoring, metrics, and deduplication."""

    def test_dedup_by_path_preserves_highest_raw_rrf_score(self) -> None:
        from alaya.index.store import _dedup_by_path

        rows = [
            {"path": "a.md", "title": "A", "directory": "s", "_relevance_score": 0.01639, "text": "rank 1"},
            {"path": "b.md", "title": "B", "directory": "s", "_relevance_score": 0.01613, "text": "rank 2"},
            {"path": "a.md", "title": "A", "directory": "s", "_relevance_score": 0.01601, "text": "worse chunk"},
            {"path": "c.md", "title": "C", "directory": "s", "_relevance_score": 0.01587, "text": "rank 4"},
        ]
        out = _dedup_by_path(rows, limit=10)
        assert [r["path"] for r in out] == ["a.md", "b.md", "c.md"]
        assert out[0]["text"] == "rank 1"
        assert out[0]["score"] > out[1]["score"] > out[2]["score"]

    def test_keyword_search_reads_lancedb_fts_score(self, tmp_path: Path) -> None:
        from alaya.index.store import keyword_search

        store = VaultStore(tmp_path / "lance")
        vec = np.ones(768, dtype=np.float32) / np.sqrt(768)
        upsert_note("a/high.md", _make_chunks("a/high.md", "kubernetes kubernetes kubernetes"), [vec], store)
        upsert_note("a/low.md", _make_chunks("a/low.md", "kubernetes once in a long unrelated gardening note"), [vec], store)
        results = keyword_search("kubernetes", store, limit=5)
        assert len(results) == 2
        assert results[0]["path"] == "a/high.md"
        assert results[0]["score"] > results[1]["score"] > 0.0

    def test_vector_search_uses_cosine_similarity(self, tmp_path: Path) -> None:
        from alaya.index.store import vector_search

        store = VaultStore(tmp_path / "lance")
        v_same = np.zeros(768, dtype=np.float32)
        v_same[0] = 1.0
        v_45 = np.zeros(768, dtype=np.float32)
        v_45[0] = np.sqrt(0.5)
        v_45[1] = np.sqrt(0.5)
        v_ortho = np.zeros(768, dtype=np.float32)
        v_ortho[1] = 1.0

        upsert_note("a/same.md", _make_chunks("a/same.md", "same"), [v_same], store)
        upsert_note("a/deg45.md", _make_chunks("a/deg45.md", "45 deg"), [v_45], store)
        upsert_note("a/ortho.md", _make_chunks("a/ortho.md", "ortho"), [v_ortho], store)

        results = vector_search(v_same, store, limit=5)
        by_path = {r["path"]: r["score"] for r in results}
        assert by_path["a/same.md"] == pytest.approx(1.0, abs=1e-4)
        assert by_path["a/deg45.md"] == pytest.approx(np.sqrt(0.5), abs=1e-3)
        assert by_path["a/ortho.md"] == pytest.approx(0.0, abs=1e-4)

    def test_hybrid_search_supports_linear_combination_weight(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        v1 = np.zeros(768, dtype=np.float32)
        v1[0] = 1.0
        v2 = np.zeros(768, dtype=np.float32)
        v2[1] = 1.0
        upsert_note("a/vec.md", _make_chunks("a/vec.md", "container orchestration"), [v1], store)
        upsert_note("a/kw.md", _make_chunks("a/kw.md", "zymurgy fermentation"), [v2], store)

        results = hybrid_search("zymurgy", v1, store, limit=2, vector_weight=0.8)
        assert len(results) == 2
        assert results[0]["path"] == "a/vec.md"

    def test_dedup_by_path_multi_chunk_decays_sibling_scores(self) -> None:
        from alaya.index.store import _dedup_by_path

        # A note's k-th chunk (0-based) ranks by score * 0.8**k (#365): a strong sibling
        # beats a weak distinct note, a weak sibling falls behind it, and a.md's 4th chunk
        # is dropped (> max_chunks_per_note=3).
        rows = [
            {"path": "a.md", "title": "A", "directory": "s", "chunk_index": 2, "_relevance_score": 0.95, "text": "a2"},
            {"path": "a.md", "title": "A", "directory": "s", "chunk_index": 0, "_relevance_score": 0.90, "text": "a0"},
            {"path": "a.md", "title": "A", "directory": "s", "chunk_index": 1, "_relevance_score": 0.50, "text": "a1"},
            {"path": "a.md", "title": "A", "directory": "s", "chunk_index": 3, "_relevance_score": 0.45, "text": "a3"},
            {"path": "b.md", "title": "B", "directory": "s", "chunk_index": 0, "_relevance_score": 0.80, "text": "b0"},
            {"path": "c.md", "title": "C", "directory": "s", "chunk_index": 0, "_relevance_score": 0.45, "text": "c0"},
        ]
        # keys: a2=.95, b0=.80, a0=.90*.8=.72, c0=.45, a1=.50*.64=.32; a3 dropped.
        out = _dedup_by_path(rows, limit=10, max_chunks_per_note=3)
        assert [(r["path"], r["chunk_index"]) for r in out] == [
            ("a.md", 2), ("b.md", 0), ("a.md", 0), ("c.md", 0), ("a.md", 1),
        ]
        # Displayed scores remain true raw relevance scores.
        assert [r["score"] for r in out] == [0.95, 0.80, 0.90, 0.45, 0.50]

    def test_hybrid_search_multi_chunk_per_note(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        v = np.zeros(768, dtype=np.float32)
        v[0] = 1.0
        chunks = [
            Chunk("a/multi.md", "multi", ["t"], "a", "2026-02-01", 0, "kubernetes cluster setup"),
            Chunk("a/multi.md", "multi", ["t"], "a", "2026-02-01", 1, "kubernetes ingress helm"),
            Chunk("a/multi.md", "multi", ["t"], "a", "2026-02-01", 2, "kubernetes pod security"),
        ]
        upsert_note("a/multi.md", chunks, [v, v, v], store)

        single = hybrid_search("kubernetes", v, store, limit=5, max_chunks_per_note=1)
        multi = hybrid_search("kubernetes", v, store, limit=5, max_chunks_per_note=2)
        assert len(single) == 1
        assert len(multi) == 2
        assert len({r["chunk_index"] for r in multi}) == 2

    def test_resolve_hybrid_weight_uses_model_default_and_honors_rrf_override(self, monkeypatch) -> None:
        from alaya.index.store import _resolve_hybrid_weight

        monkeypatch.delenv("ALAYA_HYBRID_WEIGHT", raising=False)
        monkeypatch.setenv("ALAYA_EMBEDDING_MODEL", "embeddinggemma-300m")
        assert _resolve_hybrid_weight(None) == 0.7
        assert _resolve_hybrid_weight("rrf") is None
        assert _resolve_hybrid_weight(0.85) == 0.85

        monkeypatch.setenv("ALAYA_HYBRID_WEIGHT", "rrf")
        assert _resolve_hybrid_weight(None) is None

        monkeypatch.delenv("ALAYA_HYBRID_WEIGHT", raising=False)
        monkeypatch.setenv("ALAYA_EMBEDDING_MODEL", "nomic-v1.5")
        assert _resolve_hybrid_weight(None) is None


def _upsert_same_path_repeatedly(db_path: str, barrier, n: int) -> None:
    import time
    import alaya.index.sparse as sparse

    # Widen the window between upsert_note's delete and add so an unlocked run interleaves.
    sparse.get_sparse_encoder = lambda: time.sleep(0.05)
    store = VaultStore(Path(db_path))
    path = "ideas/shared.md"
    barrier.wait()
    for i in range(n):
        chunks = _make_chunks(path, f"v{i}") + [
            Chunk(path=path, title="shared", tags=[], directory="ideas",
                  modified_date="2026-02-01", chunk_index=1, text=f"second {i}")
        ]
        upsert_note(path, chunks, _fake_embeddings(chunks), store)


class TestCrossProcessUpsert:
    def test_two_processes_upserting_same_path_leave_one_set_of_chunks(self, tmp_path: Path) -> None:
        import multiprocessing

        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(2)
        procs = [
            ctx.Process(target=_upsert_same_path_repeatedly, args=(str(tmp_path / "lance"), barrier, 20))
            for _ in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=120)
        assert [p.exitcode for p in procs] == [0, 0]

        rows = VaultStore(tmp_path / "lance")._get_table().to_arrow().to_pylist()
        assert sorted(r["chunk_index"] for r in rows) == [0, 1]
