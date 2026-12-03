"""#282: Qdrant date filter, cosine scores from vector_search, visible lock failure."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from alaya.index.embedder import Chunk
from alaya.index.qdrant_store import QdrantLocalStore

pytest.importorskip("qdrant_client")


def _store(tmp_path: Path, monkeypatch, sparse: bool = False) -> QdrantLocalStore:
    from alaya.index import qdrant_store

    enc = MagicMock()
    enc.encode_documents.side_effect = lambda texts: [{1: 1.0} for _ in texts]
    enc.encode_query.return_value = {1: 1.0}
    monkeypatch.setattr(qdrant_store, "get_sparse_encoder", lambda: enc if sparse else None)
    store = QdrantLocalStore(tmp_path / "qdrant")
    for path, date, vec in (("a.md", "2026-03-01", [1.0, 0.0]), ("b.md", "2025-01-01", [0.0, 1.0])):
        chunk = Chunk(path, path, [], "d", date, 0, "text " + path)
        store.upsert_note(path, [chunk], [np.array(vec, dtype=np.float32)])
    return store


def test_since_filter_does_not_raise_and_filters(tmp_path: Path, monkeypatch) -> None:
    store = _store(tmp_path, monkeypatch)
    q = np.array([0.5, 0.5], dtype=np.float32)
    assert [h["path"] for h in store.hybrid_search("x", q, since="2026-01-01")] == ["a.md"]
    assert {h["path"] for h in store.hybrid_search("x", q)} == {"a.md", "b.md"}


def test_vector_search_scores_are_cosine_with_sparse_on(tmp_path: Path, monkeypatch) -> None:
    store = _store(tmp_path, monkeypatch, sparse=True)
    hits = store.vector_search(np.array([1.0, 0.0], dtype=np.float32))
    assert hits[0]["path"] == "a.md"
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-4)
    assert hits[1]["score"] == pytest.approx(0.0, abs=1e-4)


def test_lock_failure_records_health_and_raises(tmp_path: Path) -> None:
    from alaya.index import health

    health.reset()
    first = QdrantLocalStore(tmp_path / "qdrant")
    first._get_client()  # keep a reference: the lock drops when the client is collected
    second = QdrantLocalStore(tmp_path / "qdrant")
    with pytest.raises(RuntimeError, match="already accessed"):
        second.count()
    assert "locked by another process" in health.get_status()["failed_paths"]["qdrant"]
    health.reset()
