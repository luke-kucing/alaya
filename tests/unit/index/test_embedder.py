"""Unit tests for the embedder — model is mocked to avoid loading weights in unit tests."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from alaya.index.embedder import chunk_note, embed_chunks, Chunk, reset_model


class TestChunkNote:
    def test_single_chunk_for_note_without_sections(self, vault: Path) -> None:
        path = "ideas/voice-capture.md"
        content = (vault / path).read_text()
        chunks = chunk_note(path, content)
        assert len(chunks) >= 1

    def test_multi_section_note_produces_multiple_chunks(self, vault: Path) -> None:
        path = "projects/second-brain.md"
        content = (vault / path).read_text()
        chunks = chunk_note(path, content)
        # second-brain has Goal, Tasks, Notes, Links sections
        assert len(chunks) >= 4

    def test_chunk_has_required_fields(self, vault: Path) -> None:
        content = (vault / "projects/second-brain.md").read_text()
        chunks = chunk_note("projects/second-brain.md", content)
        for chunk in chunks:
            assert isinstance(chunk, Chunk)
            assert chunk.path
            assert chunk.text
            assert isinstance(chunk.chunk_index, int)

    def test_chunk_metadata_populated(self, vault: Path) -> None:
        content = (vault / "projects/second-brain.md").read_text()
        chunks = chunk_note("projects/second-brain.md", content)
        first = chunks[0]
        assert first.title == "second-brain"
        assert first.directory == "projects"
        assert "project" in first.tags or "python" in first.tags

    def test_chunk_text_contains_section_content(self, vault: Path) -> None:
        content = (vault / "projects/second-brain.md").read_text()
        chunks = chunk_note("projects/second-brain.md", content)
        all_text = " ".join(c.text for c in chunks)
        assert "FastMCP" in all_text

    def test_empty_sections_skipped(self) -> None:
        content = "---\ntitle: test\ndate: 2026-01-01\n---\n\n## Empty\n\n## HasContent\n\nSome content here.\n"
        chunks = chunk_note("test.md", content)
        texts = [c.text for c in chunks]
        assert any("Some content here." in t for t in texts)


class TestEmbedChunks:
    def _mock_get_model(self, n: int):
        """Return a (mock_model, mock_cfg) tuple matching the get_model() API."""
        from alaya.index.models import MODELS, DEFAULT_MODEL_KEY
        mock_model = MagicMock()
        vecs = np.random.rand(n, 768).astype(np.float64)
        mock_model.embed.return_value = iter(vecs)
        cfg = MODELS[DEFAULT_MODEL_KEY]
        return (mock_model, cfg)

    def test_returns_array_per_chunk(self, vault: Path) -> None:
        content = (vault / "projects/second-brain.md").read_text()
        chunks = chunk_note("projects/second-brain.md", content)

        with patch("alaya.index.embedder.get_model", return_value=self._mock_get_model(len(chunks))):
            embeddings = embed_chunks(chunks)

        assert len(embeddings) == len(chunks)
        assert all(isinstance(e, np.ndarray) for e in embeddings)

    def test_embedding_dimension_matches_model(self, vault: Path) -> None:
        content = (vault / "projects/second-brain.md").read_text()
        chunks = chunk_note("projects/second-brain.md", content)[:2]

        with patch("alaya.index.embedder.get_model", return_value=self._mock_get_model(2)):
            embeddings = embed_chunks(chunks)

        assert embeddings[0].shape == (768,)

    def test_embeddings_are_float32(self, vault: Path) -> None:
        content = (vault / "projects/second-brain.md").read_text()
        chunks = chunk_note("projects/second-brain.md", content)[:1]

        with patch("alaya.index.embedder.get_model", return_value=self._mock_get_model(1)):
            embeddings = embed_chunks(chunks)

        assert embeddings[0].dtype == np.float32

    def test_embeddings_are_normalized(self, vault: Path) -> None:
        content = (vault / "projects/second-brain.md").read_text()
        chunks = chunk_note("projects/second-brain.md", content)[:1]

        with patch("alaya.index.embedder.get_model", return_value=self._mock_get_model(1)):
            embeddings = embed_chunks(chunks)

        norm = np.linalg.norm(embeddings[0])
        assert abs(norm - 1.0) < 1e-5


class TestGetModelThreadSafety:
    def setup_method(self):
        reset_model()

    def teardown_method(self):
        reset_model()

    def test_concurrent_get_model_loads_once(self):
        """Two threads calling get_model simultaneously must not double-load the model."""
        import threading
        from alaya.index import embedder as embedder_mod

        load_count = []
        original_embedding_cls = None

        mock_model = MagicMock()
        mock_model.embed.return_value = iter([])

        barrier = threading.Barrier(2)

        def patched_load(name, **kwargs):
            load_count.append(1)
            return mock_model

        with patch("fastembed.TextEmbedding", side_effect=patched_load):
            def call_get_model():
                barrier.wait()
                embedder_mod.get_model()

            t1 = threading.Thread(target=call_get_model)
            t2 = threading.Thread(target=call_get_model)
            t1.start(); t2.start()
            t1.join(); t2.join()

        assert len(load_count) == 1, f"Model loaded {len(load_count)} times, expected 1"

    def test_reset_model_clears_cache(self):
        """reset_model must allow the model to be reloaded on next call."""
        mock_model = MagicMock()
        mock_model.embed.return_value = iter([])

        with patch("fastembed.TextEmbedding", return_value=mock_model) as mock_cls:
            from alaya.index.embedder import get_model
            get_model()
            reset_model()
            get_model()
            assert mock_cls.call_count == 2


def test_embed_chunks_bounds_batches_by_length() -> None:
    # #212 / CI OOM: batches pad to their longest text, so an outlier must not share a batch.
    from alaya.index.embedder import Chunk
    from alaya.index.models import DEFAULT_MODEL_KEY, MODELS
    texts = ["short " * 60] * 20 + ["huge " * 4000] + ["mid " * 120]
    chunks = [Chunk("p.md", "t", [], "", "", i, t) for i, t in enumerate(texts)]
    model = MagicMock()
    # embed each text to a vector whose first value is its length, to check output order
    model.embed.side_effect = lambda batch, batch_size: iter(
        [np.r_[len(t), np.ones(767)] for t in batch])
    cfg = MODELS[DEFAULT_MODEL_KEY]
    with patch("alaya.index.embedder.get_model", return_value=(model, cfg)):
        out = embed_chunks(chunks)
    sizes = [len(c.args[0]) for c in model.embed.call_args_list]
    assert max(sizes) <= 16 and sum(sizes) == len(texts)
    assert [len(c.args[0][-1]) for c in model.embed.call_args_list if len(c.args[0]) == 1][-1] > 15000
    lengths = [len(cfg.document_prefix + t) for t in texts]
    assert np.allclose([v[0] / v[1] for v in out], lengths)  # normalizing keeps the ratio
