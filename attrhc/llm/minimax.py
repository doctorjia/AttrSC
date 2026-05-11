"""Minimax backend using Anthropic-compatible /v1/messages endpoint via httpx."""

from __future__ import annotations

import os
from typing import Any

from .base import LLMBackend, LLMResponse


class Minimax(LLMBackend):
    def __init__(
        self,
        model_id: str,
        api_key_env: str = "ANTHROPIC_API_KEY",
        base_url: str = "https://api.minimaxi.com/anthropic",
        temperature: float = 0.1,
        max_new_tokens: int = 512,
    ) -> None:
        self.model_id = model_id
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def generate(self, prompt: str, *, system: str | None = None, json_mode: bool = False, **kw) -> LLMResponse:
        import httpx

        api_key = os.environ.get(self.api_key_env, "")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": kw.get("max_new_tokens", self.max_new_tokens),
        }
        temp = kw.get("temperature", self.temperature)
        if temp is not None:
            body["temperature"] = temp

        with httpx.Client(base_url=self.base_url, timeout=120.0) as client:
            for attempt in range(3):
                try:
                    resp = client.post("/v1/messages", headers=headers, json=body)
                    if resp.status_code == 529 and attempt < 2:
                        import time
                        time.sleep(2 ** attempt)
                        continue
                    resp.raise_for_status()
                    break
                except httpx.HTTPStatusError as exc:
                    if resp.status_code == 529 and attempt < 2:
                        import time
                        time.sleep(2 ** attempt)
                        continue
                    raise
            data = resp.json()

        # Anthropic response: { content: [{type, text}], usage: {...}, ... }
        content_blocks = data.get("content", [])
        text = ""
        for block in content_blocks:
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
