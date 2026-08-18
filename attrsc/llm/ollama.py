"""Ollama LLM backend.

Talks to a local Ollama server (default ``http://localhost:11434``) via its
OpenAI-compatible ``/v1/chat/completions`` endpoint.  This keeps a single
HTTP stack across ``OpenAICompat`` and ``OllamaLLM`` and means an Ollama
instance can be swapped in for the upstream DeepSeek / Qwen-Chat endpoint
without any other code changes — only the ``base_url`` differs.

The local Ollama daemon does not check API keys; ``api_key_env`` is held
for symmetry with ``OpenAICompat`` and is read lazily (an unset env var
is treated as the literal string ``"ollama"`` because the OpenAI client
rejects empty keys).
"""

from __future__ import annotations

import os
from typing import Any

from .base import LLMBackend, LLMResponse


def _resolve_key(api_key_env: str | None) -> str:
    """Pull an API key from ``api_key_env`` (fallback to ``"ollama"``).

    Ollama ignores the key value for local traffic but the OpenAI client
    refuses empty strings, so we always hand it a non-empty placeholder.
    """
    if api_key_env:
        v = os.environ.get(api_key_env)
        if v:
            return v
    return os.environ.get("OLLAMA_API_KEY", "ollama")


def _default_base_url() -> str:
    """Resolve the project's Ollama OpenAI-compat endpoint.

    Honours the ``OLLAMA_HOST`` env var (set by system-level Ollama
    installations to a non-default port — e.g. ``http://0.0.0.0:6388``)
    by deriving ``{scheme}://{host}/v1``.  Falls back to the upstream
    default ``http://localhost:11434/v1``.
    """
    host = os.environ.get("OLLAMA_HOST")
    if host:
        # OLLAMA_HOST may include a scheme or just be host:port; normalise
        # and append the OpenAI-compat path.
        if "://" not in host:
            host = f"http://{host}"
        return host.rstrip("/") + "/v1"
    return "http://localhost:11434/v1"


class OllamaLLM(LLMBackend):
    """LLMBackend that talks to a locally-running Ollama server.

    Parameters
    ----------
    model_id : str
        The Ollama model tag, e.g. ``"qwen3.5:9b"`` or ``"deepseek-r1:7b"``.
    base_url : str
        Root URL of the Ollama OpenAI-compatible endpoint.  Defaults to
        ``http://localhost:11434/v1``; override this to point at a remote
        Ollama host.
    api_key_env : str | None
        Name of an env var to read an API key from.  Ollama ignores the
        key, but the OpenAI client requires a non-empty value.
    temperature : float
        Sampling temperature passed straight through.
    max_new_tokens : int
        Upper bound on generated tokens (the OpenAI field name is
        ``max_tokens``; we expose the project's local vocabulary).
    timeout : float
        Per-request socket timeout, in seconds.
    """

    def __init__(
        self,
        model_id: str,
        base_url: str | None = None,
        api_key_env: str | None = None,
        temperature: float = 0.1,
        max_new_tokens: int = 512,
        timeout: float = 60.0,
    ) -> None:
        self.model_id = model_id
        self.base_url = (base_url if base_url else _default_base_url()).rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.timeout = timeout
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=_resolve_key(self.api_key_env),
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        **kw: Any,
    ) -> LLMResponse:
        from openai import OpenAI  # type: ignore  # noqa: F401  (re-export ok)

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        client = self._get_client()
        # OpenAI >= 1.0 uses pydantic models; pass keyword args directly.
        # ``response_format={"type": "json_object"}`` is supported by
        # Ollama's chat endpoint for any instruct-tuned model.
        create_kw: dict[str, Any] = dict(
            model=self.model_id,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
        )
        if json_mode:
            create_kw["response_format"] = {"type": "json_object"}
        create_kw.update(kw)

        resp = client.chat.completions.create(**create_kw)

        # Normalize OpenAI's ChatCompletion → LLMResponse.
        choice = resp.choices[0]
        message = choice.message
        content = getattr(message, "content", None) or ""

        # Some Ollama-served models are "thinking" / reasoning models and put
        # their full answer in ``message.reasoning`` while leaving
        # ``message.content`` empty.  Fall back to that field so the wrapper
        # never silently drops the response on a thinking-only generation.
        reasoning = (
            getattr(message, "reasoning", None)
            or getattr(message, "reasoning_content", None)
            or ""
        )
        if not content and reasoning:
            content = reasoning
        elif not content and reasoning == "":
            # Truly empty — preserve distinction downstream.
            content = ""

        usage = None
        if getattr(resp, "usage", None):
            u = resp.usage
            usage = {
                "prompt_tokens": getattr(u, "prompt_tokens", 0),
                "completion_tokens": getattr(u, "completion_tokens", 0),
                "total_tokens": getattr(u, "total_tokens", 0),
            }
        return LLMResponse(text=content, usage=usage, raw=resp)
