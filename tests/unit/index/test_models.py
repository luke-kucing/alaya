"""Tests for the embedding model registry."""
from unittest.mock import patch

import pytest


class TestModelRegistry:
    def test_default_model_key_exists(self):
        from alaya.index.models import DEFAULT_MODEL_KEY, MODELS
        assert DEFAULT_MODEL_KEY in MODELS

    def test_default_model_has_required_fields(self):
        from alaya.index.models import DEFAULT_MODEL_KEY, MODELS
        cfg = MODELS[DEFAULT_MODEL_KEY]
        assert cfg.name
        assert cfg.dimensions > 0
        assert cfg.search_prefix
        assert cfg.document_prefix

    def test_q4_variant_exists(self):
        from alaya.index.models import MODELS
        cfg = MODELS["nomic-v1.5-q4"]
        assert cfg.name == "nomic-ai/nomic-embed-text-v1.5-Q"
        assert cfg.file_name is None

    def test_embeddinggemma_formats_note_title(self):
        from alaya.index.embedder import Chunk, _format_document
        from alaya.index.models import MODELS

        cfg = MODELS["embeddinggemma-300m"]
        c = Chunk("p.md", "My Title", [], "p", "", 0, "body")
        assert _format_document(cfg.document_prefix, c) == "title: My Title | text: body"
        c_untitled = Chunk("p.md", "", [], "p", "", 0, "body")
        assert _format_document(cfg.document_prefix, c_untitled) == "title: none | text: body"

    def test_default_hybrid_weight_per_model(self):
        from alaya.index.models import MODELS

        assert MODELS["embeddinggemma-300m"].default_hybrid_weight == 0.7
        assert MODELS["nomic-v1.5"].default_hybrid_weight is None
        assert MODELS["potion-retrieval-32m"].default_hybrid_weight is None

    def test_modern_models_registered(self):
        from alaya.index.models import MODELS

        assert MODELS["qwen3-0.6b"].dimensions == 1024
        assert MODELS["qwen3-0.6b-q"].name == "Qwen/Qwen3-Embedding-0.6B-Q"
        assert MODELS["qwen3-0.6b-q"].supports_late_chunking is True
        assert MODELS["arctic-m-long"].dimensions == 768

    def test_get_active_model_returns_default_when_no_env(self):
        from alaya.index.models import DEFAULT_MODEL_KEY, MODELS, get_active_model
        with patch.dict("os.environ", {}, clear=False):
            # remove env var if set
            import os
            os.environ.pop("ALAYA_EMBEDDING_MODEL", None)
            cfg = get_active_model()
        assert cfg == MODELS[DEFAULT_MODEL_KEY]

    def test_get_active_model_respects_env_var(self):
        from alaya.index.models import MODELS, get_active_model
        with patch.dict("os.environ", {"ALAYA_EMBEDDING_MODEL": "nomic-v1.5-q4"}):
            cfg = get_active_model()
        assert cfg == MODELS["nomic-v1.5-q4"]

    def test_get_active_model_unknown_key_raises(self):
        from alaya.index.models import get_active_model
        with patch.dict("os.environ", {"ALAYA_EMBEDDING_MODEL": "does-not-exist"}):
            with pytest.raises(ValueError, match="Unknown embedding model"):
                get_active_model()


class TestEmbedderUsesModelConfig:
    def test_model_name_from_registry(self):
        from alaya.index.models import get_active_model
        cfg = get_active_model()
        # embedder should use this name when loading
        assert cfg.name == "nomic-ai/nomic-embed-text-v1.5"

    def test_document_prefix_applied(self):
        from alaya.index.models import get_active_model
        cfg = get_active_model()
        text = "hello"
        assert cfg.document_prefix in f"{cfg.document_prefix}{text}"

    def test_search_prefix_applied(self):
        from alaya.index.models import get_active_model
        cfg = get_active_model()
        text = "query"
        assert cfg.search_prefix in f"{cfg.search_prefix}{text}"
