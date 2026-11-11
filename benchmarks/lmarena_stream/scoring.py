"""Evaluator-owned answer scoring and explicitly metered verification interfaces."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Protocol, Sequence

import numpy as np

from .contracts import Cost


@dataclass(frozen=True, slots=True)
class Score:
    equivalent: bool
    similarity: float

    def __post_init__(self) -> None:
        if type(self.equivalent) is not bool or not math.isfinite(self.similarity):
            raise ValueError("invalid answer score")


class AnswerScorer(Protocol):
    def score(self, answer: str, canonical_answer: str) -> Score: ...


class CosineAnswerScorer:
    """Score actual answer text, not query IDs or sparse pair-graph membership.

    Production callers supply the pinned Qwen encoder (or a private precomputed
    text-vector lookup with a matching encoder fallback for new program answers).
    Missing/invalid embeddings fail the run instead of becoming negative labels.
    """

    def __init__(self, encode: Callable[[str], Sequence[float]], *, threshold: float = 0.8,
                 dimensions: int = 4096, model: str = "qwen3-embedding:8b"):
        if not math.isfinite(threshold) or not -1 <= threshold <= 1 or dimensions < 1:
            raise ValueError("invalid cosine scorer configuration")
        self._encode = encode
        self.threshold = threshold
        self.dimensions = dimensions
        self.model = model

    def _unit(self, text: str) -> np.ndarray:
        vector = np.asarray(self._encode(text), dtype=np.float64)
        if vector.shape != (self.dimensions,) or not np.isfinite(vector).all():
            raise ValueError("invalid answer embedding shape or values")
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("invalid zero/non-finite answer embedding norm")
        return vector / norm

    def score(self, answer: str, canonical_answer: str) -> Score:
        if not isinstance(answer, str) or not answer.strip() or not canonical_answer.strip():
            raise ValueError("cannot score an empty answer")
        if answer == canonical_answer:
            return Score(True, 1.0)
        similarity = float(np.clip(np.dot(self._unit(answer), self._unit(canonical_answer)), -1.0, 1.0))
        return Score(similarity >= self.threshold, similarity)


@dataclass(frozen=True, slots=True)
class TokenEstimate:
    input_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in (self.input_tokens, self.output_tokens)):
            raise ValueError("estimated token counts must be nonnegative integers")

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class GenerationEstimator:
    """Injected pinned-tokenizer functions; input counter must include the chat template."""

    def __init__(self, count_input: Callable[[str], int], count_output: Callable[[str], int], *,
                 model: str, tokenizer: str):
        self._count_input = count_input
        self._count_output = count_output
        self.model = model
        self.tokenizer = tokenizer

    def estimate(self, prompt: str, canonical_answer: str) -> TokenEstimate:
        return TokenEstimate(self._count_input(prompt), self._count_output(canonical_answer))


@dataclass(frozen=True, slots=True)
class VerificationOutcome:
    equivalent: bool
    cost: Cost

    def __post_init__(self) -> None:
        if type(self.equivalent) is not bool or not isinstance(self.cost, Cost):
            raise ValueError("invalid verification outcome")
        if self.cost.category != "verification" or self.cost.calls < 1:
            raise ValueError("verification needs its own call accounting")
        if self.cost.input_tokens + self.cost.output_tokens == 0:
            raise ValueError("gold-access verification requires explicitly metered LLM tokens")


class PaidVerifier(Protocol):
    def verify(self, prompt: str, candidate_answer: str, canonical_answer: str) -> VerificationOutcome:
        """Trusted evaluator-side service. Report actual usage, not a free gold cosine lookup.

        Any service using canonical answers must account for acquisition/verification
        work. A synthetic verifier is suitable only for tests, never benchmark results.
        """
        ...


@dataclass(frozen=True, slots=True)
class FeedbackOutcome:
    """Paid post-MISS feedback, distinct from private evaluation and inline verification."""

    equivalent: bool
    costs: tuple[Cost, ...]

    def __post_init__(self):
        if type(self.equivalent) is not bool or not isinstance(self.costs, tuple) or not self.costs:
            raise ValueError("feedback needs a boolean verdict and measured costs")
        if any(not isinstance(c, Cost) or c.category != "judge" for c in self.costs):
            raise ValueError("feedback costs must be judge costs")
        if sum(c.calls for c in self.costs) < 1 or sum(c.input_tokens + c.output_tokens for c in self.costs) < 1:
            raise ValueError("feedback requires explicitly metered LLM tokens")


class MissFeedbackJudge(Protocol):
    def judge(self, prompt: str, candidate_answer: str, canonical_answer: str) -> FeedbackOutcome: ...
