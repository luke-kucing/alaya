"""Tests for late chunking module (pure ONNX + PyTorch fallback)."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from alaya.index.embedder import Chunk
from alaya.index.late_chunking import (
    embed_chunks_late,
    pool_token_spans,
    supports_late_chunking,
)


class TestSupportsLateChunking:
    def test_nomic_does_not_support(self, monkeypatch):
        monkeypatch.delenv("ALAYA_LATE_CHUNKING", raising=False)
        assert supports_late_chunking() is False

    def test_jina_v3_supports(self, monkeypatch):
        from alaya.index.models import MODELS
        monkeypatch.delenv("ALAYA_LATE_CHUNKING", raising=False)
        with patch("alaya.index.late_chunking.get_active_model", return_value=MODELS["jina-v3"]):
            assert supports_late_chunking() is True

    def test_env_override_forces_on_or_off(self, monkeypatch):
        monkeypatch.setenv("ALAYA_LATE_CHUNKING", "1")
        assert supports_late_chunking() is True
        monkeypatch.setenv("ALAYA_LATE_CHUNKING", "0")
        assert supports_late_chunking() is False


class TestOnnxLateChunking:
    def test_pool_token_spans_averages_distinct_chunk_spans(self):
        full_text = "Alpha beta. Gamma delta."
        # 4 tokens corresponding to the 4 words
        offsets = [(0, 5), (6, 11), (12, 17), (18, 24)]
        tok_embs = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ], dtype=np.float32)
        c1 = Chunk("a.md", "A", [], "s", "", 0, "From note: A\n\nAlpha beta.")
        c2 = Chunk("a.md", "A", [], "s", "", 1, "From note: A\n\nGamma delta.")
        vecs = pool_token_spans(tok_embs, offsets, full_text, [c1, c2])
        assert len(vecs) == 2
        assert vecs[0].tolist() == pytest.approx([1.0, 0.0], abs=1e-5)
        assert vecs[1].tolist() == pytest.approx([0.0, 1.0], abs=1e-5)

    def test_onnx_path_runs_without_torch(self, monkeypatch):
        from alaya.index.models import MODELS

        monkeypatch.setenv("ALAYA_LATE_CHUNKING", "1")
        full_text = "First part. Second part."
        fake_encoding = SimpleNamespace(
            ids=[10, 11, 12, 13],
            offsets=[(0, 5), (6, 11), (12, 18), (19, 24)],
            type_ids=[0, 0, 0, 0],
        )
        fake_tokenizer = MagicMock()
        fake_tokenizer.encode.return_value = fake_encoding

        fake_session = MagicMock()
        fake_session.get_inputs.return_value = [
            SimpleNamespace(name="input_ids"),
            SimpleNamespace(name="attention_mask"),
        ]
        # 3D [1, 4, 2] token hidden states
        fake_session.run.return_value = [
            np.array([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]], dtype=np.float32)
        ]
        fake_wrapper = SimpleNamespace(model=SimpleNamespace(model=fake_session, tokenizer=fake_tokenizer))

        c1 = Chunk("n.md", "N", [], "s", "", 0, "First part.")
        c2 = Chunk("n.md", "N", [], "s", "", 1, "Second part.")
        cfg = MODELS["qwen3-0.6b-q"]
        with patch("alaya.index.late_chunking.get_active_model", return_value=cfg), \
             patch("alaya.index.embedder.get_model", return_value=(fake_wrapper, cfg)):
            vecs = embed_chunks_late(full_text, [c1, c2])

        assert vecs is not None
        assert len(vecs) == 2
        assert vecs[0].tolist() == pytest.approx([1.0, 0.0], abs=1e-5)
        assert vecs[1].tolist() == pytest.approx([0.0, 1.0], abs=1e-5)
