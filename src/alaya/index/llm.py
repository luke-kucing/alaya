"""Optional OpenAI-compatible LLM backend for local sleep-time consolidation ("dreaming").

Configured via environment variables (all optional — Alaya runs 100% zero-LLM
when ``ALAYA_LLM_URL`` is unset):

- ``ALAYA_LLM_URL``: OpenAI-compatible base URL (e.g. ``http://localhost:11434/v1``
  for Ollama, ``http://localhost:8000/v1`` for oMLX/vLLM/llama.cpp serving
  Thinking Machines Inkling 2 Mini, or any remote OpenAI-compatible endpoint).
- ``ALAYA_LLM_MODEL``: model identifier (default: ``inkling-2-mini``).
- ``ALAYA_LLM_API_KEY``: optional Bearer token.
- ``ALAYA_LLM_TIMEOUT``: request timeout in seconds (default: ``120``).
- ``ALAYA_LLM_MAX_CONTEXT_TOKENS``: prompt budget per consolidation batch
  (default: ``64000``; raise up to ``500000+`` for 1M-context models like Inkling 2 Mini).
"""
from __future__ import annotations

import logging
import os
import threading
import time

import httpx

logger = logging.getLogger(__name__)

DEFAULT_LLM_MODEL = "inkling-2-mini"
DEFAULT_LLM_TIMEOUT = 120.0
DEFAULT_LLM_MAX_CONTEXT = 64_000
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class OpenAICompatibleLLM:
    """Chat-completions client targeting any OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str = DEFAULT_LLM_MODEL,
        *,
        api_key: str | None = None,
        timeout: float = DEFAULT_LLM_TIMEOUT,
        max_context_tokens: int = DEFAULT_LLM_MAX_CONTEXT,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_context_tokens = max(2048, max_context_tokens)
        self.max_retries = max(0, max_retries)

    @property
    def _completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def available(self) -> bool:
        """Probe the endpoint's ``/models`` route (fast health check)."""
        models_url = self.base_url
        if models_url.endswith("/chat/completions"):
            models_url = models_url[: -len("/chat/completions")]
        models_url = f"{models_url}/models"
        try:
            resp = httpx.get(models_url, headers=self._headers(), timeout=5.0)
            return resp.status_code < 500
        except httpx.HTTPError:
            return False

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        max_tokens: int = 2048,
        temperature: float = 0.1,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = httpx.post(
                    self._completions_url,
                    json=payload,
                    headers=self._headers(),
                    timeout=self.timeout,
                )
                # Some local OpenAI-compatible servers reject response_format; retry once without it.
                if resp.status_code == 400 and "response_format" in payload:
                    payload.pop("response_format", None)
                    resp = httpx.post(
                        self._completions_url,
                        json=payload,
                        headers=self._headers(),
                        timeout=self.timeout,
                    )
                if resp.status_code in _RETRYABLE_STATUS and attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError("LLM response contained no choices")
                return str(choices[0]["message"]["content"])
            except httpx.HTTPError as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
        raise RuntimeError(f"LLM completion failed: {last_err}")


_llm_lock = threading.Lock()
_llm_instance: OpenAICompatibleLLM | None = None
_llm_cache_key: tuple[str, str, str, float, int] | None = None


def get_llm_backend() -> OpenAICompatibleLLM | None:
    """Return the configured LLMBackend, or None when ``ALAYA_LLM_URL`` is unset."""
    global _llm_instance, _llm_cache_key
    url = os.environ.get("ALAYA_LLM_URL", "").strip()
    if not url:
        return None
    model = os.environ.get("ALAYA_LLM_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
    api_key = os.environ.get("ALAYA_LLM_API_KEY", "").strip()
    try:
        timeout = float(os.environ.get("ALAYA_LLM_TIMEOUT", str(DEFAULT_LLM_TIMEOUT)))
    except ValueError:
        timeout = DEFAULT_LLM_TIMEOUT
    try:
        max_ctx = int(os.environ.get("ALAYA_LLM_MAX_CONTEXT_TOKENS", str(DEFAULT_LLM_MAX_CONTEXT)))
    except ValueError:
        max_ctx = DEFAULT_LLM_MAX_CONTEXT

    key = (url, model, api_key, timeout, max_ctx)
    if _llm_instance is not None and _llm_cache_key == key:
        return _llm_instance
    with _llm_lock:
        if _llm_instance is None or _llm_cache_key != key:
            _llm_instance = OpenAICompatibleLLM(
                url,
                model=model,
                api_key=api_key or None,
                timeout=timeout,
                max_context_tokens=max_ctx,
            )
            _llm_cache_key = key
    return _llm_instance


def reset_llm_backend() -> None:
    """Clear the cached LLM backend singleton. Intended for tests."""
    global _llm_instance, _llm_cache_key
    with _llm_lock:
        _llm_instance = None
        _llm_cache_key = None
