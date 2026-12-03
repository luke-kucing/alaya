"""Unit tests for the swappable Reranker protocol and implementations."""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from alaya.index.reranker import (
    DEFAULT_RERANKER_MODEL,
    LateInteractionReranker,
    LateVectorCache,
    RemoteReranker,
    Reranker,
    can_rerank,
    get_reranker,
    hash_passage,
    is_late_interaction_active,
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


    @staticmethod
    def _resp(scores):
        fake = MagicMock()
        fake.json.return_value = {"results": [{"index": i, "relevance_score": v} for i, v in enumerate(scores)]}
        return fake

    def test_raw_logits_keep_their_order(self) -> None:
        # [1.5, 0.9] are logits; converting 0.9 alone would put it above 1.5 (#283)
        with patch("httpx.post", return_value=self._resp([1.5, 0.9, -2.0])):
            scores = RemoteReranker("http://x/v1", "m").score("q", ["a", "b", "c"])
        assert scores == [1.5, 0.9, -2.0]

    def test_probabilities_with_exact_zero_and_one_stay_finite(self) -> None:
        with patch("httpx.post", return_value=self._resp([1.0, 0.5, 0.0])):
            scores = RemoteReranker("http://x/v1", "m").score("q", ["a", "b", "c"])
        assert all(np.isfinite(scores)) and scores[0] > scores[1] > scores[2]

    def test_predict_mixed_queries_decides_over_all_pairs(self) -> None:
        with patch("httpx.post", side_effect=[self._resp([1.5]), self._resp([0.9])]):
            scores = RemoteReranker("http://x/v1", "m").predict([["q1", "a"], ["q2", "b"]])
        assert scores == [1.5, 0.9]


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


class TestLateVectorCache:
    def test_roundtrip_float16_and_persistence(self, tmp_path) -> None:
        db = tmp_path / "late_vectors.db"
        cache = LateVectorCache(db)
        mat_a = np.array([[0.25, -0.5, 0.75], [1.0, 0.0, -0.25]], dtype=np.float32)
        mat_b = np.array([[0.125, 0.5, 0.25]], dtype=np.float32)
        h_a = hash_passage("alpha")
        h_b = hash_passage("beta")

        cache.put_many("lightonai/LateOn", {h_a: mat_a, h_b: mat_b})
        assert cache.count() == 2
        assert cache.count("lightonai/LateOn") == 2
        assert cache.count("other/model") == 0
        cache.close()

        reopened = LateVectorCache(db)
        loaded = reopened.get_many("lightonai/LateOn", [h_a, h_b, hash_passage("missing")])
        assert set(loaded.keys()) == {h_a, h_b}
        assert np.allclose(loaded[h_a], mat_a, atol=1e-3)
        assert np.allclose(loaded[h_b], mat_b, atol=1e-3)
        reopened.close()

    def test_late_reranker_uses_cache_and_only_encodes_misses(self, tmp_path) -> None:
        cache = LateVectorCache(tmp_path / "late_vectors.db")
        fake_backend = MagicMock()
        fake_backend.query_embed.side_effect = lambda q: iter([np.array([[1.0, 0.0], [0.0, 1.0]])])

        passage_calls: list[list[str]] = []

        def fake_passage_embed(docs):
            passage_calls.append(list(docs))
            for d in docs:
                if "exact" in d:
                    yield np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
                else:
                    yield np.array([[0.0, 1.0]], dtype=np.float32)

        fake_backend.passage_embed.side_effect = fake_passage_embed

        with patch("fastembed.LateInteractionTextEmbedding", return_value=fake_backend):
            reranker = LateInteractionReranker("lightonai/LateOn", cache=cache)

        # Precompute warms both memory and SQLite disk cache
        encoded_count = reranker.precompute_documents(["partial doc", "exact doc"])
        assert encoded_count == 2
        assert len(passage_calls) == 1
        assert cache.count("lightonai/LateOn") == 2

        # Scoring already-precomputed passages should NOT call passage_embed at all
        scores = reranker.score("q", ["partial doc", "exact doc"])
        assert len(passage_calls) == 1
        assert scores[1] > scores[0]

        # Fresh reranker with empty memory cache reads from SQLite disk cache (0 encodes)
        with patch("fastembed.LateInteractionTextEmbedding", return_value=fake_backend):
            reranker2 = LateInteractionReranker("lightonai/LateOn", cache=cache)
        scores2 = reranker2.score("q", ["partial doc", "exact doc", "new doc"])
        assert len(passage_calls) == 2
        assert passage_calls[-1] == ["new doc"]  # ONLY the uncached miss was encoded!
        assert scores2[1] == pytest.approx(scores[1], abs=1e-2)
        assert cache.count("lightonai/LateOn") == 3
        cache.close()

    def test_is_late_interaction_active_fast_paths(self, monkeypatch) -> None:
        monkeypatch.delenv("ALAYA_RERANKER_URL", raising=False)
        monkeypatch.delenv("ALAYA_RERANKER_MODEL", raising=False)
        assert is_late_interaction_active() is False

        monkeypatch.setenv("ALAYA_RERANKER_MODEL", "lateon")
        with patch(
            "alaya.index.reranker.fastembed_late_interaction_models",
            return_value={"lightonai/LateOn"},
        ):
            assert is_late_interaction_active() is True
            monkeypatch.setenv("ALAYA_RERANKER_URL", "http://local:8000/v1")
            assert is_late_interaction_active() is False

    def test_store_upsert_precomputes_and_rerank_attaches_cache(self, tmp_path, monkeypatch) -> None:
        from alaya.index.embedder import Chunk
        from alaya.index.store import VaultStore, _cross_encoder_rerank, upsert_note

        monkeypatch.delenv("ALAYA_RERANKER_URL", raising=False)
        monkeypatch.setenv("ALAYA_RERANKER_MODEL", "lateon")
        reset_reranker()

        fake_backend = MagicMock()
        fake_backend.query_embed.side_effect = lambda q: iter([np.array([[1.0, 0.0]])])
        passage_calls: list[list[str]] = []

        def fake_passage_embed(docs):
            passage_calls.append(list(docs))
            return iter([np.array([[1.0, 0.0]]) for _ in docs])

        fake_backend.passage_embed.side_effect = fake_passage_embed

        store = VaultStore(db_path=tmp_path / "vectors")
        chunk = Chunk("notes/a.md", "Alpha", [], "notes", "2026-11-29", 0, "cached passage text")
        emb = np.zeros(768, dtype=np.float32)

        with patch(
            "alaya.index.reranker.fastembed_late_interaction_models",
            return_value={"lightonai/LateOn"},
        ), patch("fastembed.LateInteractionTextEmbedding", return_value=fake_backend):
            upsert_note("notes/a.md", [chunk], [emb], store)
            assert store.late_vector_cache.count("lightonai/LateOn") == 1
            assert len(passage_calls) == 1

            # Reranking the indexed chunk hits the cache and makes zero passage_embed calls
            ranked = _cross_encoder_rerank(
                "query",
                [{"path": "notes/a.md", "text": "cached passage text", "score": 0.5}],
                limit=1,
                store=store,
            )
            assert len(ranked) == 1
            assert len(passage_calls) == 1
        reset_reranker()
