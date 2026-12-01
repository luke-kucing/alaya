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
        (tmp_path / "resources").mkdir()
        (tmp_path / "resources" / "k8s.md").write_text("Kubernetes content.")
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

    def test_rejects_missing_and_traversal_paths(self, tmp_path: Path) -> None:
        from alaya.index.store import VaultStore

        vault = tmp_path / "vault"
        vault.mkdir()
        (tmp_path / "outside.md").write_text("x")
        store = VaultStore(tmp_path / "lance")
        with patch("alaya.index.store.get_store", return_value=store):
            for bad in ("ghost.md", "../outside.md"):
                assert "ERROR" in store_propositions(bad, ["A fact."], vault)
        assert store.count() == 0

    def test_note_modification_drops_propositions(self, tmp_path: Path) -> None:
        """Propositions are index-only: re-upserting the note drops them (by design)."""
        from alaya.index.embedder import Chunk
        from alaya.index.store import VaultStore, upsert_note

        (tmp_path / "n.md").write_text("old text")
        store = VaultStore(tmp_path / "lance")
        vec = np.ones(768, dtype=np.float32)
        chunk = Chunk(path="n.md", title="n", tags=[], directory="", modified_date="",
                      chunk_index=0, text="old text")
        upsert_note("n.md", [chunk], [vec], store)
        with patch("alaya.index.store.get_store", return_value=store), \
             patch("alaya.index.embedder.embed_chunks", return_value=[vec]):
            store_propositions("n.md", ["A fact."], tmp_path)
        assert store.count() == 2

        upsert_note("n.md", [chunk], [vec], store)  # what a watcher/reindex does after an edit
        assert store.count() == 1


class TestStoreSummary:
    def test_rejects_empty_summary(self, vault: Path) -> None:
        result = store_summary(["a.md"], "", "Test Summary", vault)
        assert "ERROR" in result

    def test_writes_summary_note_and_overwrites(self, tmp_path: Path) -> None:
        result = store_summary(["resources/k8s.md", "resources/helm.md"],
                               "First text.", "Container Deployment Overview", tmp_path)
        note = tmp_path / "memory" / "summaries" / "container-deployment-overview.md"
        assert "memory/summaries/container-deployment-overview.md" in result
        assert "2 notes" in result
        text = note.read_text()
        assert "type: summary" in text and "First text." in text
        assert "[[k8s]]" in text and "[[helm]]" in text

        store_summary(["resources/k8s.md"], "Second text.", "Container Deployment Overview", tmp_path)
        text = note.read_text()
        assert "Second text." in text and "First text." not in text
        assert len(list(note.parent.glob("*.md"))) == 1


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
    """Enriched propositions must not have NULL note_type (excluded by NOT IN)."""

    def test_propositions_visible_to_default_search(self, tmp_path: Path) -> None:
        from alaya.index.embedder import Chunk
        from alaya.index.store import VaultStore, hybrid_search, upsert_note

        (tmp_path / "resources").mkdir()
        (tmp_path / "resources" / "k8s.md").write_text("k8s base")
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

        hits = hybrid_search("deployment overview", vec, store, limit=10, exclude_types=["agent-memory"])
        paths = {h["path"] for h in hits}
        assert "resources/k8s.md" in paths

    def test_reindex_all_indexes_summary_note(self, tmp_path: Path) -> None:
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
        assert (vault / "memory/summaries/overview.md").is_file()
        assert "memory/summaries/overview.md" in all_paths
        assert "note.md" in all_paths
