"""Ollama LLM backend (OpenAI-compatible API shape).

Works with any Ollama endpoint that exposes the v1/chat/completions route.
"""

from __future__ import annotations

import os

from .base import LLMBackend, LLMResponse


class OllamaLLM(LLMBackend):
    def __init__(
        self,
        model_id: str | None = None,
        base_url: str = "http://127.0.0.1:11434/v1",
        api_key_env: str = "OLLAMA_API_KEY",
        temperature: float = 0.1,
        max_new_tokens: int = 512,
    ) -> None:
        from openai import OpenAI

        api_key = os.environ.get(api_key_env, "ollama")
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_id = model_id or "deepseek-r1:7b"
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def generate(self, prompt: str, *, system: str | None = None, json_mode: bool = False, **kw) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        params: dict = {
            "model": self.model_id,
            "messages": messages,
            "temperature": kw.get("temperature", self.temperature),
            "max_tokens": kw.get("max_new_tokens", self.max_new_tokens),
        }
        if json_mode:
            params["response_format"] = {"type": "json_object"}
        resp = self._client.chat.completions.create(**params)
        text = resp.choices[0].message.content or ""
        usage = None
        if resp.usage:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            }
        return LLMResponse(text=text, usage=usage, raw=resp)
