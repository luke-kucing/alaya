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


def _pool_real_chunks(path: str, content: str, regions: list[str], config=None):
    """Chunk *content* like the indexer, then pool one-hot token embeddings.

    Each whitespace token gets basis vector k, where k = how many of *regions*
    (marker substrings, in file order) start at or before it.
    """
    import re

    from alaya.index.chunking import ChunkConfig, select_strategy
    from alaya.index.contextual import add_chunk_context

    chunks = add_chunk_context(select_strategy(path, content).chunk(path, content, config or ChunkConfig()))
    starts = [content.index(r) for r in regions]
    offsets = [m.span() for m in re.finditer(r"\S+", content)]
    tok = np.zeros((len(offsets), len(regions) + 1), dtype=np.float32)
    for i, (s, _) in enumerate(offsets):
        tok[i, sum(s >= r for r in starts)] = 1.0
    doc_mean = tok.mean(axis=0) / np.linalg.norm(tok.mean(axis=0))
    return chunks, pool_token_spans(tok, offsets, content, chunks), doc_mean


class TestChunkSpansMatchSource:
    """#281: chunk text is rebuilt by the chunker, so it never matched the file verbatim."""

    def test_section_note_with_frontmatter(self):
        content = "---\ntitle: Meeting: Q3 plan\ntags: [a, b]\n---\n\n## A\n\nalpha body one\n\n## B\n\nbeta body two\n"
        chunks, vecs, doc_mean = _pool_real_chunks("ideas/n.md", content, ["## A", "## B"])
        assert [c.section for c in chunks] == ["A", "B"]
        assert vecs[0].tolist() == pytest.approx([0, 1, 0], abs=1e-6)
        assert vecs[1].tolist() == pytest.approx([0, 0, 1], abs=1e-6)
        for v in vecs:
            assert not np.allclose(v, doc_mean)

    def test_daily_note_sections(self):
        content = "---\ndate: 2026-12-03\n---\n# Thursday\n\n### 09:00\n\nstandup notes\n\n### 14:00\n\n## not a split\nreview notes\n"
        chunks, vecs, doc_mean = _pool_real_chunks("daily/2026-12-03.md", content, ["### 09:00", "### 14:00"])
        assert len(chunks) == 3  # preamble, 09:00, 14:00
        assert vecs[1].tolist() == pytest.approx([0, 1, 0], abs=1e-6)
        assert vecs[2].tolist() == pytest.approx([0, 0, 1], abs=1e-6)
        assert not any(np.allclose(v, doc_mean) for v in vecs)

    def test_note_without_headings(self):
        content = "---\ntitle: Plain\n---\nfirst   paragraph\nwraps here\n\n\n\nsecond paragraph\n"
        chunks, vecs, doc_mean = _pool_real_chunks("ideas/p.md", content, ["first"])
        assert len(chunks) == 1
        assert vecs[0].tolist() == pytest.approx([0, 1], abs=1e-6)
        assert not np.allclose(vecs[0], doc_mean)

    def test_sub_split_section_ends_at_its_own_text(self):
        from alaya.index.chunking import ChunkConfig

        para = " ".join(["word"] * 20)
        content = f"## A\n\nfirst {para}\n\n\n\nsecond {para}\n\n## B\n\nbeta body\n"
        chunks, vecs, _ = _pool_real_chunks(
            "ideas/s.md", content, ["first", "second", "## B"], ChunkConfig(max_tokens=30),
        )
        assert len(chunks) == 3
        expected = np.array([1, 21, 0, 0]) / np.linalg.norm([1, 21])  # header "A" + 21 tokens of "first ..."
        assert vecs[0].tolist() == pytest.approx(expected.tolist(), abs=1e-6)
        assert vecs[1].tolist() == pytest.approx([0, 0, 1, 0], abs=1e-6)
        assert vecs[2].tolist() == pytest.approx([0, 0, 0, 1], abs=1e-6)
