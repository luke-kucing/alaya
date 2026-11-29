"""Unit tests for the swappable Reranker protocol and implementations."""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from alaya.index.reranker import (
    DEFAULT_RERANKER_MODEL,
    LateInteractionReranker,
    RemoteReranker,
    Reranker,
    can_rerank,
    get_reranker,
    maxsim_score,
    reset_reranker,
    resolve_reranker_name,
)


class TestRerankerResolution:
    def test_resolves_short_aliases(self) -> None:
        assert resolve_reranker_name("lateon") == "lightonai/LateOn"
        assert resolve_reranker_name("colbert-small") == "answerdotai/answerai-colbert-small-v1"
        assert resolve_reranker_name("bge-v2-m3-int8") == "BAAI/bge-reranker-v2-m3-int8"
        assert resolve_reranker_name("jina-v2") == "jinaai/jina-reranker-v2-base-multilingual"

    def test_defaults_when_env_unset(self, monkeypatch) -> None:
        monkeypatch.delenv("ALAYA_RERANKER_MODEL", raising=False)
        assert resolve_reranker_name() == DEFAULT_RERANKER_MODEL

    def test_respects_env_alias(self, monkeypatch) -> None:
        monkeypatch.setenv("ALAYA_RERANKER_MODEL", "lateon")
        assert resolve_reranker_name() == "lightonai/LateOn"


class TestMaxSimAndLateInteraction:
    def test_identical_token_matrices_score_one(self) -> None:
        q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        d = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)
        assert maxsim_score(q, d) == pytest.approx(1.0, abs=1e-6)

    def test_orthogonal_token_matrices_score_zero(self) -> None:
        q = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        d = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        assert maxsim_score(q, d) == pytest.approx(0.0, abs=1e-6)

    def test_empty_matrix_returns_zero(self) -> None:
        assert maxsim_score(np.zeros((0, 4)), np.ones((2, 4))) == 0.0

    def test_late_interaction_reranker_ranks_best_token_match_first(self) -> None:
        fake_backend = MagicMock()
        fake_backend.query_embed.return_value = iter([np.array([[1.0, 0.0], [0.0, 1.0]])])
        fake_backend.passage_embed.return_value = iter([
            np.array([[0.0, 1.0]]),               # matches 1 of 2 query tokens -> avg 0.5
            np.array([[1.0, 0.0], [0.0, 1.0]]),   # matches 2 of 2 query tokens -> avg 1.0
        ])
        with patch("fastembed.LateInteractionTextEmbedding", return_value=fake_backend):
            reranker = LateInteractionReranker("lightonai/LateOn")
        assert isinstance(reranker, Reranker)
        scores = reranker.predict([["q", "partial"], ["q", "exact"]])
        assert scores[1] > scores[0]
        assert scores[1] == pytest.approx(5.0, abs=1e-5)
        assert scores[0] == pytest.approx(0.0, abs=1e-5)


class TestRemoteReranker:
    def test_posts_standard_rerank_payload_and_converts_probs_to_logits(self) -> None:
        fake_resp = MagicMock()
        fake_resp.json.return_value = {
            "results": [
                {"index": 1, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.2},
            ]
        }
        with patch("httpx.post", return_value=fake_resp) as mock_post:
            r = RemoteReranker("http://localhost:8000/v1", "jina-reranker-v3", api_key="tok")
            scores = r.score("my query", ["doc0", "doc1"])

        assert mock_post.call_args.args[0] == "http://localhost:8000/v1/rerank"
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer tok"
        # sigmoid(scores[1]) == 0.9, sigmoid(scores[0]) == 0.2
        assert 1.0 / (1.0 + np.exp(-scores[1])) == pytest.approx(0.9, abs=1e-5)
        assert 1.0 / (1.0 + np.exp(-scores[0])) == pytest.approx(0.2, abs=1e-5)


class TestGetRerankerFactory:
    def teardown_method(self) -> None:
        reset_reranker()

    def test_selects_remote_when_url_configured(self, monkeypatch) -> None:
        monkeypatch.setenv("ALAYA_RERANKER_URL", "http://local:9000/v1")
        monkeypatch.setenv("ALAYA_RERANKER_MODEL", "jina-reranker-v3")
        r = get_reranker()
        assert isinstance(r, RemoteReranker)
        assert can_rerank() is True

    def test_selects_late_interaction_for_lateon_alias(self, monkeypatch) -> None:
        monkeypatch.delenv("ALAYA_RERANKER_URL", raising=False)
        monkeypatch.setenv("ALAYA_RERANKER_MODEL", "lateon")
        with patch(
            "alaya.index.reranker.fastembed_late_interaction_models",
            return_value={"lightonai/LateOn"},
        ), patch("fastembed.LateInteractionTextEmbedding", return_value=MagicMock()):
            r = get_reranker()
            assert can_rerank("lateon") is True
        assert isinstance(r, LateInteractionReranker)
        assert r.model_name == "lightonai/LateOn"
