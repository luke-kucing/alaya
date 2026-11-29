"""Tests for LLM-backed HyDE with query-vector blending."""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from alaya.index.hyde import embed_with_hyde, generate_hypothetical_document


class TestGenerateHypotheticalDocument:
    def test_returns_none_without_llm_backend(self, monkeypatch) -> None:
        monkeypatch.delenv("ALAYA_LLM_URL", raising=False)
        from alaya.index.llm import reset_llm_backend

        reset_llm_backend()
        assert generate_hypothetical_document("what is kubernetes?") is None

    def test_returns_none_on_empty_query(self) -> None:
        fake_llm = MagicMock()
        assert generate_hypothetical_document("   ", llm=fake_llm) is None
        fake_llm.complete.assert_not_called()

    def test_calls_llm_backend_when_configured(self) -> None:
        fake_llm = MagicMock()
        fake_llm.complete.return_value = "Kubernetes orchestrates containerized workloads across nodes."
        doc = generate_hypothetical_document("what is kubernetes?", llm=fake_llm)
        assert doc == "Kubernetes orchestrates containerized workloads across nodes."
        fake_llm.complete.assert_called_once()

    def test_returns_none_gracefully_on_llm_error(self) -> None:
        fake_llm = MagicMock()
        fake_llm.complete.side_effect = RuntimeError("connection refused")
        assert generate_hypothetical_document("why use helm?", llm=fake_llm) is None


class TestEmbedWithHyde:
    def test_no_llm_returns_raw_query_embedding_unchanged(self, monkeypatch) -> None:
        monkeypatch.delenv("ALAYA_LLM_URL", raising=False)
        from alaya.index.llm import reset_llm_backend

        reset_llm_backend()
        raw_q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        with patch("alaya.index.embedder.embed_query", return_value=raw_q) as mock_eq:
            out = embed_with_hyde("kubernetes deployment")
        mock_eq.assert_called_once_with("kubernetes deployment")
        assert np.allclose(out, raw_q)

    def test_blends_and_normalizes_query_and_hypothetical_document(self) -> None:
        fake_llm = MagicMock()
        fake_llm.complete.return_value = "ArgoCD reconciles cluster state from Git manifests."
        raw_q = np.array([1.0, 0.0], dtype=np.float32)
        doc_v = np.array([0.0, 1.0], dtype=np.float32)

        with patch("alaya.index.embedder.embed_query", return_value=raw_q), patch(
            "alaya.index.embedder.embed_chunks", return_value=[doc_v]
        ) as mock_ec:
            out = embed_with_hyde("how to deploy with argocd?", llm=fake_llm, blend_weight=0.5)

        mock_ec.assert_called_once()
        # 50/50 blend of [1, 0] and [0, 1], L2-normalized -> [sqrt(0.5), sqrt(0.5)]
        expected = np.array([np.sqrt(0.5), np.sqrt(0.5)], dtype=np.float32)
        assert np.allclose(out, expected, atol=1e-5)
        assert float(np.linalg.norm(out)) == pytest.approx(1.0, abs=1e-5)
