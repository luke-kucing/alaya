"""Unit tests for modular index protocols, swappable backends, and learned sparse index."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from alaya.index.embedder import Chunk
from alaya.index.protocols import VectorStore
from alaya.index.qdrant_store import QdrantLocalStore
from alaya.index.sparse import SparseIndex, fuse_rrf, resolve_sparse_model
from alaya.index.store import (
    VaultStore,
    get_store,
    hybrid_search,
    register_store_backend,
    reset_store,
    upsert_note,
)


class TestVectorStoreProtocol:
    def test_lancedb_vault_store_implements_protocol(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        assert isinstance(store, VectorStore)

    def test_qdrant_local_store_implements_protocol(self, tmp_path: Path) -> None:
        store = QdrantLocalStore(tmp_path / "qdrant")
        assert isinstance(store, VectorStore)

    def test_custom_registered_store_backend_is_dispatched(self, tmp_path: Path, monkeypatch) -> None:
        reset_store()
        fake_store = MagicMock()
        fake_store.hybrid_search.return_value = [{"path": "a.md", "score": 0.9, "text": "hit"}]
        register_store_backend("custom-test", lambda p: fake_store)
        monkeypatch.setenv("ALAYA_INDEX_BACKEND", "custom-test")
        try:
            store = get_store(tmp_path)
            assert store is fake_store
            out = hybrid_search("q", np.zeros(4, dtype=np.float32), store, limit=5)
            assert out == [{"path": "a.md", "score": 0.9, "text": "hit"}]
        finally:
            reset_store()
            from alaya.index import store as store_mod
            store_mod._store_backends.pop("custom-test", None)

    def test_unknown_backend_raises(self, tmp_path: Path, monkeypatch) -> None:
        reset_store()
        monkeypatch.setenv("ALAYA_INDEX_BACKEND", "does-not-exist")
        try:
            with pytest.raises(ValueError, match="Unknown ALAYA_INDEX_BACKEND"):
                get_store(tmp_path)
        finally:
            reset_store()


class TestSparseIndexAndTriModalFusion:
    def test_resolve_sparse_model_aliases_and_disable(self, monkeypatch) -> None:
        monkeypatch.delenv("ALAYA_SPARSE_MODEL", raising=False)
        assert resolve_sparse_model() is None
        assert resolve_sparse_model("minicoil") == "Qdrant/minicoil-v1"
        assert resolve_sparse_model("splade") == "prithivida/Splade_PP_en_v1"
        assert resolve_sparse_model("off") is None

    def test_sparse_index_upsert_search_filter_and_delete(self, tmp_path: Path) -> None:
        idx = SparseIndex(tmp_path / "sparse.db")
        c1 = Chunk("ideas/a.md", "A", ["ml"], "ideas", "2026-02-01", 0, "neural sparse retrieval")
        c2 = Chunk("projects/b.md", "B", ["ops"], "projects", "2025-01-01", 0, "kubernetes deploy")
        idx.upsert_note("ideas/a.md", [c1], [{10: 0.8, 20: 0.5}])
        idx.upsert_note("projects/b.md", [c2], [{10: 0.2, 30: 0.9}])

        hits = idx.search({10: 1.0, 20: 1.0})
        assert [h["path"] for h in hits] == ["ideas/a.md", "projects/b.md"]
        assert hits[0]["score"] == pytest.approx(1.3, abs=1e-5)

        filtered = idx.search({10: 1.0}, directory="projects")
        assert [h["path"] for h in filtered] == ["projects/b.md"]
        assert idx.search({10: 1.0}, directory="projects/sub") == []  # nested prefix, not the top-level column (#413)

        idx.delete_note("ideas/a.md")
        after = idx.search({10: 1.0, 20: 1.0})
        assert [h["path"] for h in after] == ["projects/b.md"]

    def test_fuse_rrf_boosts_chunk_present_in_both_lists(self) -> None:
        primary = [
            {"path": "a.md", "chunk_index": 0, "title": "A", "directory": "s", "text": "a"},
            {"path": "b.md", "chunk_index": 0, "title": "B", "directory": "s", "text": "b"},
        ]
        secondary = [
            {"path": "b.md", "chunk_index": 0, "title": "B", "directory": "s", "text": "b"},
            {"path": "c.md", "chunk_index": 0, "title": "C", "directory": "s", "text": "c"},
        ]
        fused = fuse_rrf(primary, secondary, secondary_weight=0.8)
        assert fused[0]["path"] == "b.md"
        assert {r["path"] for r in fused} == {"a.md", "b.md", "c.md"}

    def test_trimodal_hybrid_search_fuses_sparse_signal(self, tmp_path: Path) -> None:
        store = VaultStore(tmp_path / "lance")
        vec = np.ones(768, dtype=np.float32) / np.sqrt(768)
        c1 = [Chunk("a/one.md", "One", [], "a", "2026-02-01", 0, "generic note alpha")]
        c2 = [Chunk("a/two.md", "Two", [], "a", "2026-02-01", 0, "generic note beta")]

        fake_sparse = MagicMock()
        # Give two.md strong learned-sparse synonym weight for term 42 (not in BM25 query)
        fake_sparse.encode_documents.side_effect = [[{99: 0.1}], [{42: 2.0}]]
        fake_sparse.encode_query.return_value = {42: 2.0}

        with patch("alaya.index.sparse.get_sparse_encoder", return_value=fake_sparse):
            upsert_note("a/one.md", c1, [vec], store)
            upsert_note("a/two.md", c2, [vec], store)
            results = hybrid_search("automobile", vec, store, limit=2)

        assert results[0]["path"] == "a/two.md"
