"""Tests for enrichment tools: LLM-powered chunk enhancement."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from alaya.tools.enrich import enrich_chunk_context, store_propositions, store_summary


class TestStorePropositions:
    def test_rejects_empty_propositions(self, vault: Path) -> None:
        result = store_propositions("test.md", [], vault)
        assert "ERROR" in result

    def test_stores_propositions_in_index(self, tmp_path: Path) -> None:
        from alaya.index.store import VaultStore

        store = VaultStore(tmp_path / "lance")
        # Set up a note in the store first
        from alaya.index.embedder import Chunk
        from alaya.index.store import upsert_note
        chunks = [Chunk(
            path="resources/k8s.md", title="k8s", tags=["devops"],
            directory="resources", modified_date="2026-03-01",
            chunk_index=0, text="Kubernetes content.",
        )]
        embeddings = [np.random.rand(768).astype(np.float32)]
        upsert_note("resources/k8s.md", chunks, embeddings, store)

        with patch("alaya.index.store.get_store", return_value=store), \
             patch("alaya.index.embedder.embed_chunks", return_value=[
                 np.random.rand(768).astype(np.float32),
                 np.random.rand(768).astype(np.float32),
             ]):
            result = store_propositions("resources/k8s.md", [
                "Kubernetes is a container orchestration platform.",
                "Kubernetes uses pods as the smallest deployable unit.",
            ], tmp_path)

        assert "2 propositions" in result
        # Original chunk should still be there
        assert store.count() == 3  # 1 original + 2 propositions


class TestStoreSummary:
    def test_rejects_empty_summary(self, vault: Path) -> None:
        result = store_summary(["a.md"], "", "Test Summary", vault)
        assert "ERROR" in result

    def test_stores_summary_in_index(self, tmp_path: Path) -> None:
        from alaya.index.store import VaultStore

        store = VaultStore(tmp_path / "lance")

        with patch("alaya.index.store.get_store", return_value=store), \
             patch("alaya.index.embedder.embed_chunks", return_value=[
                 np.random.rand(768).astype(np.float32),
             ]):
            result = store_summary(
                ["resources/k8s.md", "resources/helm.md"],
                "Both Kubernetes and Helm are used for container deployment.",
                "Container Deployment Overview",
                tmp_path,
            )

        assert "Container Deployment Overview" in result
        assert "2 notes" in result
        assert store.count() == 1


class TestEnrichChunkContext:
    def test_enriches_existing_chunk(self, tmp_path: Path) -> None:
        from alaya.index.embedder import Chunk
        from alaya.index.store import VaultStore, upsert_note

        store = VaultStore(tmp_path / "lance")
        chunks = [Chunk(
            path="resources/k8s.md", title="k8s", tags=[],
            directory="resources", modified_date="2026-03-01",
            chunk_index=0, text="Pods are the smallest unit.",
        )]
        embeddings = [np.random.rand(768).astype(np.float32)]
        upsert_note("resources/k8s.md", chunks, embeddings, store)

        with patch("alaya.index.store.get_store", return_value=store), \
             patch("alaya.index.embedder.embed_chunks", return_value=[
                 np.random.rand(768).astype(np.float32),
             ]):
            result = enrich_chunk_context(
                "resources/k8s.md", 0,
                "This chunk explains Kubernetes pod architecture.",
                tmp_path,
            )

        assert "Enriched" in result

    def test_rejects_missing_chunk(self, tmp_path: Path) -> None:
        from alaya.index.store import VaultStore

        store = VaultStore(tmp_path / "lance")

        with patch("alaya.index.store.get_store", return_value=store):
            result = enrich_chunk_context("ghost.md", 99, "context", tmp_path)

        assert "ERROR" in result


class TestEnrichSearchVisibility:
    """Enriched propositions and summaries must not have NULL note_type (excluded by NOT IN)."""

    def test_propositions_and_summary_visible_to_default_search(self, tmp_path: Path) -> None:
        from alaya.index.embedder import Chunk
        from alaya.index.store import VaultStore, hybrid_search, upsert_note

        store = VaultStore(tmp_path / "lance")
        vec = np.zeros(768, dtype=np.float32)
        vec[0] = 1.0
        upsert_note("resources/k8s.md", [Chunk(
            path="resources/k8s.md", title="k8s", tags=[], directory="resources",
            modified_date="2026-03-01", chunk_index=0, text="k8s base",
        )], [vec], store)

        with patch("alaya.index.store.get_store", return_value=store), \
             patch("alaya.index.embedder.embed_chunks", return_value=[vec]):
            store_propositions("resources/k8s.md", ["Pods run containers."], tmp_path)
            store_summary(["resources/k8s.md"], "Cluster deployment overview.", "K8s Overview", tmp_path)

        hits = hybrid_search("deployment overview", vec, store, limit=10, exclude_types=["agent-memory"])
        paths = {h["path"] for h in hits}
        assert "_summaries/k8s-overview.md" in paths
        assert "resources/k8s.md" in paths

    def test_reindex_all_preserves_synthetic_summaries(self, tmp_path: Path) -> None:
        from alaya.index.reindex import reindex_all
        from alaya.index.store import VaultStore

        vault = tmp_path / "vault"
        vault.mkdir()
        (vault / "note.md").write_text("---\ntitle: Note\n---\n\nhello world\n")
        store = VaultStore(tmp_path / "lance")
        vec = np.zeros(768, dtype=np.float32)
        vec[0] = 1.0

        with patch("alaya.index.store.get_store", return_value=store), \
             patch("alaya.index.embedder.embed_chunks", return_value=[vec]), \
             patch("alaya.index.reindex.embed_chunks", return_value=[vec]):
            store_summary(["note.md"], "Synthetic overview.", "Overview", vault)
            reindex_all(vault, store)

        all_paths = {r["path"] for r in store._get_table().search().select(["path"]).limit(100).to_list()}
        assert "_summaries/overview.md" in all_paths
        assert "note.md" in all_paths
