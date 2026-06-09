"""OpenAI-compatible / Anthropic-compatible HTTP backend.

Works for: OpenAI GPT-4o, DeepSeek-V3 (api.deepseek.com/v1), Qwen DashScope OpenAI-compat,
vLLM `--api-server`, plus Anthropic by setting base_url to a proxy that exposes Anthropic in OpenAI shape.
"""

from __future__ import annotations

import os

from .base import LLMBackend, LLMResponse


class OpenAICompat(LLMBackend):
    def __init__(
        self,
        model_id: str,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.1,
        max_new_tokens: int = 512,
        seed: int | None = None,
    ) -> None:
        from openai import OpenAI

        api_key = os.environ.get(api_key_env, "EMPTY")
        self._client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        self.model_id = model_id
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.seed = seed

    def generate(self, prompt: str, *, system: str | None = None, json_mode: bool = False, **kw) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        max_tok = kw.get("max_new_tokens", self.max_new_tokens)
        # Newer OpenAI models (gpt-5.x, o1, o3) require 'max_completion_tokens'
        # instead of the legacy 'max_tokens' parameter.
        is_new_family = (
            self.model_id.startswith(("gpt-5", "o1", "o3"))
            or "gpt-5" in self.model_id
        )
        max_param_key = "max_completion_tokens" if is_new_family else "max_tokens"
        # gpt-5.x and o1/o3 don't support custom temperature (only default=1).
        temp = kw.get("temperature", self.temperature)
        if is_new_family and temp != 1:
            temp = 1
        params: dict = {
            "model": self.model_id,
            "messages": messages,
            "temperature": temp,
            max_param_key: max_tok,
        }
        seed = kw.get("seed", self.seed)
        if seed is not None:
            params["seed"] = int(seed)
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
