from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from baseline.gencache import GenCacheWrapper
from baseline.gencache.program_cache import ProgramExecutor, guard_matches


@dataclass
class _Response:
    text: str
    usage: dict[str, int]


class _SequenceLLM:
    def __init__(self) -> None:
        self.responses = iter([
            "try:",
            "import sys\nprint(True)",
            'import sys\nprint("answer")',
            '{"valid": [1, 1, 1, 1], "reason": "ok"}',
        ])
        self.prompts: list[str] = []

    def generate(self, prompt: str, **_: object) -> _Response:
        self.prompts.append(prompt)
        return _Response(next(self.responses), {"prompt_tokens": 1, "completion_tokens": 1})


class _SingleExampleLLM:
    def __init__(self) -> None:
        self.responses = iter([
            "import sys\nprint(True)",
            'import sys\nprint("answer")',
            '{"valid": [1, 1], "reason": "ok"}',
        ])

    def generate(self, prompt: str, **_: object) -> _Response:
        return _Response(next(self.responses), {"prompt_tokens": 1, "completion_tokens": 1})


class _Encoder:
    def encode(self, text: str) -> np.ndarray:
        if text.startswith("answer"):
            return np.array([0.0, 1.0], dtype=np.float32)
        index = int(text.removeprefix("question "))
        vector = np.array([1.0, index * 0.01], dtype=np.float32)
        return vector / np.linalg.norm(vector)


def test_gencache_retries_invalid_guard_and_omits_responses_from_guard_prompt() -> None:
    llm = _SequenceLLM()
    cache = GenCacheWrapper(
        capacity=4,
        prompt_sim=0.8,
        output_sim=0.75,
        sentence_model=_Encoder(),
        codegen_llm=llm,
        valid_llm=llm,
        min_examples=4,
        validation_threshold=0.5,
        max_reflections=2,
    )

    for index in range(1, 5):
        cache.insert(f"question {index}", "answer")

    assert cache.n_programs == 1
    assert cache.codegen_calls == 3
    assert cache.validation_calls == 1
    assert "GROUND-TRUTH RESPONSE" not in llm.prompts[0]
    assert "previous guard failed" in llm.prompts[1]


def test_gencache_default_generates_cache_program_from_one_example() -> None:
    cache = GenCacheWrapper(
        capacity=1,
        prompt_sim=0.8,
        output_sim=0.75,
        sentence_model=_Encoder(),
    )

    cache.insert("question 1", "answer")

    assert cache.min_examples == 1
    assert cache.n_programs == 1
    assert cache._programs[0].bootstrap is True
    assert cache.lookup("question 2") is not None


def test_gencache_upgrades_single_example_bootstrap_when_cluster_grows() -> None:
    llm = _SingleExampleLLM()
    cache = GenCacheWrapper(
        capacity=2,
        prompt_sim=0.8,
        output_sim=0.75,
        sentence_model=_Encoder(),
        codegen_llm=llm,
        valid_llm=llm,
        max_reflections=1,
    )

    cache.insert("question 1", "answer")
    assert cache._programs[0].bootstrap is True

    cache.insert("question 2", "answer")

    assert cache._programs[0].bootstrap is False
    assert cache._programs[0].exemplar_count == 2


def test_gencache_bootstrap_tracks_surviving_entry_after_eviction() -> None:
    cache = GenCacheWrapper(
        capacity=1,
        prompt_sim=0.8,
        output_sim=0.75,
        sentence_model=_Encoder(),
    )

    cache.insert("question 1", "answer old")
    cache.insert("question 2", "answer new")

    result = cache.lookup("question 3")
    assert result is not None
    assert result[0] == "answer new"


def test_program_executor_allows_standard_main_guard() -> None:
    result = ProgramExecutor().execute(
        'if __name__ == "__main__":\n    print(True)',
        "candidate",
    )

    assert result.ok
    assert result.output == "True"


def test_upstream_guard_semantics_accept_any_nonempty_stdout() -> None:
    assert not guard_matches("False")
    assert guard_matches("False", upstream_stdout_semantics=True)
    assert not guard_matches("", upstream_stdout_semantics=True)
