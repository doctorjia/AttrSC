from __future__ import annotations

import numpy as np

from attrhc.llm.base import LLMResponse
from baselines.gencache import GenCacheWrapper, ProgramExecutor, ValidLLM
from baselines.gencache.program_cache import GenCacheExample


class FakeSentenceModel:
    def __init__(self) -> None:
        self._offsets = {
            "buy apple": 0.01,
            "cart: apple": 0.02,
            "buy banana": 0.05,
            "cart: banana": 0.06,
            "buy orange": 0.09,
            "sell orange": 0.11,
        }

    def encode(self, text: str) -> np.ndarray:
        return np.asarray([1.0, self._offsets.get(text, 0.15)], dtype=np.float32)


class FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("FakeLLM received an unexpected call")
        return LLMResponse(
            text=self.responses.pop(0),
            usage={"prompt_tokens": 10, "completion_tokens": 4},
        )


GUARD_SOURCE = """import sys
try:
    print(str(sys.argv[1].lower().startswith("buy ")))
except Exception:
    print("False")
"""

PROGRAM_SOURCE = """import sys
try:
    prompt = sys.argv[1]
    item = prompt.split("buy ", 1)[1].strip()
    print("cart: " + item)
except Exception:
    print("None")
"""


def _build_cache(codegen: FakeLLM, validator: FakeLLM, **kwargs) -> GenCacheWrapper:
    return GenCacheWrapper(
        capacity=20,
        prompt_sim=0.8,
        output_sim=0.75,
        codegen_llm=codegen,
        valid_llm=validator,
        min_examples=2,
        max_reflections=3,
        sentence_model=FakeSentenceModel(),
        **kwargs,
    )


def test_gencache_generates_validates_and_executes_reusable_program() -> None:
    codegen = FakeLLM([GUARD_SOURCE, PROGRAM_SOURCE])
    validator = FakeLLM(['{"valid": [1, 1], "reason": "outputs match"}'])
    cache = _build_cache(codegen, validator)

    cache.insert("buy apple", "cart: apple")
    assert cache.n_programs == 0
    cache.insert("buy banana", "cart: banana")

    assert cache.n_programs == 1
    assert cache.codegen_calls == 2
    assert cache.validation_calls == 1
    assert cache.generation_usage["prompt_tokens"] == 30
    assert cache.generation_usage["completion_tokens"] == 12

    answer, score = cache.lookup("buy orange") or (None, None)
    assert answer == "cart: orange"
    assert score is not None and score > 0.8
    assert answer not in {"cart: apple", "cart: banana"}


def test_gencache_never_returns_exemplar_without_validated_program() -> None:
    cache = GenCacheWrapper(
        capacity=20,
        sentence_model=FakeSentenceModel(),
    )
    cache.insert("buy apple", "cart: apple")

    assert cache.lookup("buy orange") is None
    assert cache.hits == 0
    assert cache.misses == 1


def test_gencache_reflects_validllm_feedback_before_accepting_retry() -> None:
    wrong_program = 'print("wrong")'
    codegen = FakeLLM([GUARD_SOURCE, wrong_program, PROGRAM_SOURCE])
    validator = FakeLLM([
        '{"valid": [0, 0], "reason": "the item variable was not preserved"}',
        '{"valid": [1, 1], "reason": "fixed"}',
    ])
    cache = _build_cache(codegen, validator)

    cache.insert("buy apple", "cart: apple")
    cache.insert("buy banana", "cart: banana")

    assert cache.n_programs == 1
    assert cache._programs[0].generation_attempts == 2
    assert "the item variable was not preserved" in codegen.prompts[2]
    assert cache.lookup("buy orange")[0] == "cart: orange"


def test_gencache_guard_rejects_structurally_different_prompt() -> None:
    cache = _build_cache(
        FakeLLM([GUARD_SOURCE, PROGRAM_SOURCE]),
        FakeLLM(['{"valid": [1, 1], "reason": "ok"}']),
    )
    cache.insert("buy apple", "cart: apple")
    cache.insert("buy banana", "cart: banana")

    assert cache.lookup("sell orange") is None
    assert cache.program_executions == 0


def test_program_executor_blocks_dangerous_imports() -> None:
    result = ProgramExecutor().execute("import os\nprint(os.getcwd())", "ignored")

    assert not result.ok
    assert "not allowed" in result.error


def test_validllm_rejects_wrong_judgment_count() -> None:
    validator = ValidLLM(FakeLLM(['{"valid": [1], "reason": "missing one"}']))
    examples = [
        GenCacheExample("buy apple", "cart: apple"),
        GenCacheExample("buy banana", "cart: banana"),
    ]

    try:
        validator.validate(examples, ["cart: apple", "cart: banana"])
    except ValueError as exc:
        assert "wrong length" in str(exc)
    else:
        raise AssertionError("ValidLLM accepted a malformed judgment list")

