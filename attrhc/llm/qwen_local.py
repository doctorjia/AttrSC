"""Local HuggingFace Qwen2.5-7B-Instruct backend (lazy load)."""

from __future__ import annotations

from .base import LLMBackend, LLMResponse


class QwenLocal(LLMBackend):
    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        temperature: float = 0.1,
        max_new_tokens: int = 512,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.device = device
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype="auto", device_map=dev
        )

    def generate(self, prompt: str, *, system: str | None = None, json_mode: bool = False, **kw) -> LLMResponse:
        self._load()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        if json_mode:
            messages.append(
                {
                    "role": "system",
                    "content": "Respond with a single JSON object. No markdown fences, no commentary.",
                }
            )
        messages.append({"role": "user", "content": prompt})
        text = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)
        out = self._model.generate(
            **inputs,
            max_new_tokens=kw.get("max_new_tokens", self.max_new_tokens),
            do_sample=self.temperature > 0,
            temperature=max(self.temperature, 1e-3),
            pad_token_id=self._tokenizer.eos_token_id,
        )
        gen = out[0][inputs["input_ids"].shape[1] :]
        return LLMResponse(text=self._tokenizer.decode(gen, skip_special_tokens=True))
