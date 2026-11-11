"""Live local services for P3. No model downloads, benchmark labels or hidden retries."""

from __future__ import annotations

from pathlib import Path

import httpx

from attrsc.llm.base import LLMResponse

from .scoring import GenerationEstimator


class LocalOllamaLLM:
    def __init__(self, *, base_url="http://127.0.0.1:6388", model="qwen3.5:9b", seed=42,
                 max_tokens=2048, timeout=120.0, usage_observer=None):
        self.base_url = base_url.rstrip("/")
        self.model_id = model
        self.seed = seed
        self.max_tokens = max_tokens
        self.usage_observer = usage_observer
        self.client = httpx.Client(timeout=timeout, trust_env=False)

    def generate(self, prompt, *, system=None, json_mode=False, **kwargs):
        messages = ([{"role": "system", "content": system}] if system else [])
        messages.append({"role": "user", "content": prompt})
        payload = {"model": self.model_id, "messages": messages, "stream": False, "think": False,
                   "options": {"temperature": kwargs.get("temperature", 0.0),
                               "num_predict": kwargs.get("max_tokens", self.max_tokens), "seed": self.seed}}
        if json_mode:
            payload["format"] = "json"
        response = self.client.post(f"{self.base_url}/api/chat", json=payload)
        response.raise_for_status()
        result = response.json()
        if self.usage_observer is not None:
            self.usage_observer(result.get("prompt_eval_count"), result.get("eval_count"))
        answer = result.get("message", {}).get("content", "")
        if not answer.strip():
            raise ValueError("local LLM returned an empty final answer")
        return LLMResponse(answer, usage={"prompt_tokens": result.get("prompt_eval_count"),
                                          "completion_tokens": result.get("eval_count")})

    def close(self):
        self.client.close()


def local_generation_estimator(tokenizer_dir: Path, *, model="qwen3.5:9b"):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    return GenerationEstimator(
        lambda prompt: len(tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                           tokenize=True, add_generation_prompt=True, enable_thinking=False)),
        lambda answer: len(tokenizer.encode(answer, add_special_tokens=False)),
        model=model, tokenizer=str(tokenizer_dir.resolve()),
    )
