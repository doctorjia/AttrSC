"""MiniMax backend using Anthropic-compatible API format."""

from __future__ import annotations

import os
from typing import Any

from .base import LLMBackend, LLMResponse


class Minimax(LLMBackend):
    """MiniMax API via Anthropic-compatible endpoint (api.minimaxi.com/anthropic/v1)."""

    def __init__(
        self,
        model_id: str = "MiniMax-M2.7",
        api_key_env: str = "ANTHROPIC_AUTH_TOKEN",
        base_url: str = "https://api.minimaxi.com/anthropic",
        temperature: float = 0.1,
        max_new_tokens: int = 1024,
        json_max_tokens: int = 2048,
    ) -> None:
        self.model_id = model_id
        self._api_key_env = api_key_env
        self._base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.json_max_tokens = json_max_tokens
        self._client = None

    def _get_client(self):
        if self._client is None:
            import httpx
            api_key = os.environ.get(self._api_key_env, "")
            self._client = httpx.Client(
                base_url=self._base_url,
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                timeout=300.0,
            )
        return self._client

    def generate(self, prompt: str, *, system: str | None = None, json_mode: bool = False, **kw) -> LLMResponse:
        client = self._get_client()
        system_msg = system or ""
        if json_mode:
            system_msg += "\n\nYou must respond with ONLY a valid JSON object. No markdown fences, no explanatory text, no thinking, no prepend-text. The response must start with '{'."
        messages: list[dict[str, Any]] = []
        if system_msg.strip():
            messages.append({"role": "user", "content": system_msg + "\n\n" + prompt})
        else:
            messages.append({"role": "user", "content": prompt})
        params: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": kw.get("temperature", self.temperature),
            "max_tokens": kw.get("max_new_tokens", self.json_max_tokens if json_mode else self.max_new_tokens),
            "thinking": {"type": "disabled"} if json_mode else {"type": "enabled"},
        }
        resp = client.post("/v1/messages", json=params)
        resp.raise_for_status()
        data = resp.json()
        text = ""
        for block in data.get("content", []):
            if block.get("type") == "text":
                text = block.get("text", "")
                break
        usage = data.get("usage", {})
        return LLMResponse(
            text=text,
            usage={
                "prompt_tokens": usage.get("input_tokens", 0),
                "completion_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            },
            raw=data,
        )
