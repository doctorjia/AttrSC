"""LLM backend abstraction.

Three concrete backends:
- qwen_local: HuggingFace transformers (Qwen2.5-7B-Instruct)
- openai_compat: any OpenAI-compatible HTTP endpoint (DeepSeek, Qwen-Chat, GPT-4o, vLLM serve, ...)
- anthropic_compat: Anthropic Messages API; we route through openai_compat with adapter prompt formatting

In addition, ``HashEchoLLM`` is a deterministic, zero-dependency backend
used for offline tests and smoke runs — it returns
``sha256(prompt.encode()).hexdigest()[:64]`` as the response text.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class LLMResponse:
    text: str
    usage: dict[str, int] | None = None
    raw: Any | None = None


class LLMBackend(ABC):
    @abstractmethod
    def generate(self, prompt: str, *, system: str | None = None, json_mode: bool = False, **kw) -> LLMResponse: ...

    def chat(self, messages: list[dict[str, str]], **kw) -> LLMResponse:
        # Default: flatten to single prompt
        sys = next((m["content"] for m in messages if m["role"] == "system"), None)
        usr = "\n".join(m["content"] for m in messages if m["role"] != "system")
        return self.generate(usr, system=sys, **kw)


class MockLLM(LLMBackend):
    """Deterministic stub used in tests / when no real backend is configured."""

    def generate(self, prompt: str, *, system=None, json_mode=False, **kw) -> LLMResponse:
        if json_mode:
            return LLMResponse(text='{"sub_goals": []}')
        return LLMResponse(text=f"[mock-llm] {prompt[:80]}")


class HashEchoLLM(LLMBackend):
    """Deterministic backend that echoes sha256(prompt).hexdigest()[:64].

    No API calls, no model weights, no network.  The same prompt always
    returns the same answer — useful for offline tests and reproducible
    smoke runs of the MISS-path pipeline.
    """

    def generate(self, prompt: str, *, system: str | None = None, json_mode: bool = False, **kw) -> LLMResponse:
        h = hashlib.sha256(prompt.encode()).hexdigest()[:64]
        return LLMResponse(text=h, usage={"prompt_tokens": len(prompt)})


def build_llm(cfg) -> LLMBackend:
    """Factory dispatching on cfg.backend."""
    backend = (cfg.backend or "mock").lower()
    if backend == "mock":
        return MockLLM()
    if backend == "hash_echo":
        return HashEchoLLM()
    if backend == "qwen_local":
        from .qwen_local import QwenLocal

        return QwenLocal(model_id=cfg.model_id, temperature=cfg.temperature, max_new_tokens=cfg.max_new_tokens)
    if backend == "openai_compat":
        from .openai_compat import OpenAICompat

        return OpenAICompat(
            model_id=cfg.model_id,
            base_url=cfg.base_url,
            api_key_env=cfg.api_key_env,
            temperature=cfg.temperature,
            max_new_tokens=cfg.max_new_tokens,
            seed=getattr(cfg, "seed", None),
        )
    if backend == "anthropic_compat":
        from .openai_compat import OpenAICompat

        return OpenAICompat(
            model_id=cfg.model_id,
            base_url=cfg.base_url,
            api_key_env=cfg.api_key_env,
            temperature=cfg.temperature,
            max_new_tokens=cfg.max_new_tokens,
            seed=getattr(cfg, "seed", None),
        )
    if backend == "minimax":
        from .minimax import Minimax

        return Minimax(
            model_id=cfg.model_id,
            api_key_env=cfg.api_key_env,
            base_url=cfg.base_url,
            temperature=cfg.temperature,
            max_new_tokens=cfg.max_new_tokens,
        )
    if backend == "ollama":
        from .ollama import OllamaLLM

        return OllamaLLM(
            model_id=cfg.model_id,
            base_url=cfg.base_url,
            api_key_env=cfg.api_key_env,
            temperature=cfg.temperature,
            max_new_tokens=cfg.max_new_tokens,
        )
    raise ValueError(f"Unknown LLM backend: {backend}")
