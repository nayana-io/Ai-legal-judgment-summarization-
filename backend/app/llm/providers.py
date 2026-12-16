"""Concrete LLM providers. All use plain HTTP (httpx): no vendor SDK is required.

* ``openai``    - any OpenAI-compatible /chat/completions endpoint (OpenAI, Gemini's OpenAI-compatible
                  endpoint, Groq, Together, OpenRouter, vLLM, LM Studio ...). Set LLM_BASE_URL.
* ``anthropic`` - Anthropic Messages API.
* ``ollama``    - a local model served by Ollama (no API key, no cost, runs on a laptop).
"""
from __future__ import annotations

import logging
import os
import time

import httpx

from app.llm.base import LLMError, LLMProvider

logger = logging.getLogger(__name__)
_RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}


def _post(url: str, headers: dict, payload: dict, timeout: float, retries: int = 3) -> dict:
    last: LLMError | None = None
    for attempt in range(retries):
        try:
            r = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last = LLMError(f"network error: {exc}", retryable=True)
        else:
            if r.status_code < 400:
                return r.json()
            last = LLMError(f"HTTP {r.status_code}: {r.text[:400]}", status=r.status_code, retryable=r.status_code in _RETRYABLE)
            if not last.retryable:
                raise last
        time.sleep(min(2**attempt, 8))
    assert last is not None
    raise last


class OpenAICompatibleProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str, api_key: str, base_url: str, timeout: float, temperature: float, max_tokens: int):
        self.model, self.api_key = model, api_key
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.timeout, self.temperature, self.max_tokens = timeout, temperature, max_tokens

    def complete(self, system, prompt, *, json_mode=False, max_tokens=None, temperature=None):
        payload: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        for _ in range(4):  # adapt to provider quirks (newer models reject some parameters)
            try:
                data = _post(f"{self.base_url}/chat/completions", headers, payload, self.timeout)
            except LLMError as exc:
                msg = str(exc).lower()
                if exc.status == 400 and "max_completion_tokens" in msg and "max_tokens" in payload:
                    payload["max_completion_tokens"] = payload.pop("max_tokens")
                elif exc.status == 400 and "temperature" in msg and "temperature" in payload:
                    payload.pop("temperature")
                elif exc.status == 400 and "response_format" in msg and "response_format" in payload:
                    payload.pop("response_format")
                else:
                    raise
                continue
            return data["choices"][0]["message"].get("content") or ""
        raise LLMError("provider rejected the request parameters")


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str, api_key: str, base_url: str, timeout: float, temperature: float, max_tokens: int):
        self.model, self.api_key = model, api_key
        self.base_url = (base_url or "https://api.anthropic.com").rstrip("/")
        self.timeout, self.temperature, self.max_tokens = timeout, temperature, max_tokens

    def complete(self, system, prompt, *, json_mode=False, max_tokens=None, temperature=None):
        payload: dict = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature if temperature is None else temperature,
        }
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        for _ in range(2):
            try:
                data = _post(f"{self.base_url}/v1/messages", headers, payload, self.timeout)
            except LLMError as exc:
                if exc.status == 400 and "temperature" in str(exc).lower() and "temperature" in payload:
                    payload.pop("temperature")
                    continue
                raise
            return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        raise LLMError("provider rejected the request parameters")


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, model: str, base_url: str, timeout: float, temperature: float, max_tokens: int, num_ctx: int):
        self.model = model
        self.base_url = (base_url or "http://localhost:11434").rstrip("/")
        self.timeout, self.temperature, self.max_tokens, self.num_ctx = timeout, temperature, max_tokens, num_ctx

    def complete(self, system, prompt, *, json_mode=False, max_tokens=None, temperature=None):
        payload: dict = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_predict": max_tokens or self.max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if json_mode:
            payload["format"] = "json"
        data = _post(f"{self.base_url}/api/chat", {"Content-Type": "application/json"}, payload, self.timeout)
        return data.get("message", {}).get("content", "")


def build_llm(settings) -> LLMProvider | None:
    provider = (settings.llm_provider or "none").lower()
    if provider in ("", "none"):
        return None
    env_key = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(provider, "")
    key = settings.llm_api_key or (os.environ.get(env_key, "") if env_key else "")
    common = dict(timeout=settings.llm_timeout_s, temperature=settings.llm_temperature, max_tokens=settings.llm_max_tokens)
    if provider in ("anthropic", "openai"):
        if not key or not settings.llm_model:
            raise RuntimeError(f"LLM_PROVIDER={provider} needs LLM_API_KEY (or {env_key}) and LLM_MODEL")
        cls = AnthropicProvider if provider == "anthropic" else OpenAICompatibleProvider
        return cls(settings.llm_model, key, settings.llm_base_url, **common)
    if provider == "ollama":
        if not settings.llm_model:
            raise RuntimeError("LLM_PROVIDER=ollama needs LLM_MODEL (for example: llama3.1:8b or qwen2.5:7b)")
        return OllamaProvider(settings.llm_model, settings.llm_base_url, num_ctx=settings.llm_num_ctx, **common)
    raise RuntimeError(f"Unknown LLM_PROVIDER '{provider}' (use none | anthropic | openai | ollama)")
