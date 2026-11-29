"""Unit tests for the optional OpenAI-compatible LLM backend (Inkling 2 Mini / Ollama / oMLX)."""
from unittest.mock import MagicMock, patch

import httpx
import pytest

from alaya.index.llm import (
    DEFAULT_LLM_MODEL,
    OpenAICompatibleLLM,
    get_llm_backend,
    reset_llm_backend,
)
from alaya.index.protocols import LLMBackend


class TestOpenAICompatibleLLM:
    def teardown_method(self) -> None:
        reset_llm_backend()

    def test_returns_none_when_url_unset(self, monkeypatch) -> None:
        monkeypatch.delenv("ALAYA_LLM_URL", raising=False)
        assert get_llm_backend() is None

    def test_reads_env_and_implements_protocol(self, monkeypatch) -> None:
        monkeypatch.setenv("ALAYA_LLM_URL", "http://localhost:11434/v1")
        monkeypatch.delenv("ALAYA_LLM_MODEL", raising=False)
        monkeypatch.setenv("ALAYA_LLM_MAX_CONTEXT_TOKENS", "500000")
        llm = get_llm_backend()
        assert isinstance(llm, LLMBackend)
        assert llm.model == DEFAULT_LLM_MODEL
        assert llm.max_context_tokens == 500_000

    def test_complete_retries_without_json_mode_on_400(self) -> None:
        resp_400 = MagicMock(status_code=400)
        resp_200 = MagicMock(status_code=200)
        resp_200.json.return_value = {"choices": [{"message": {"content": '{"facts": []}'}}]}

        with patch("httpx.post", side_effect=[resp_400, resp_200]) as mock_post:
            llm = OpenAICompatibleLLM("http://localhost:8000/v1", model="inkling-2-mini")
            out = llm.complete("extract facts", system="json only", json_mode=True)

        assert out == '{"facts": []}'
        assert mock_post.call_count == 2
        assert "response_format" not in mock_post.call_args_list[1].kwargs["json"]

    def test_available_handles_connection_error(self) -> None:
        with patch("httpx.get", side_effect=httpx.ConnectError("refused")):
            llm = OpenAICompatibleLLM("http://localhost:9999/v1")
            assert llm.available() is False

    def test_complete_raises_on_empty_choices(self) -> None:
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"choices": []}
        with patch("httpx.post", return_value=resp):
            llm = OpenAICompatibleLLM("http://localhost:8000/v1", max_retries=0)
            with pytest.raises(RuntimeError, match="no choices"):
                llm.complete("hi")
