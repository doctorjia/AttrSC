"""Small immutable messages at the policy/evaluator boundary.

Policies receive no source, scorer, iterator, gold store, cost ledger or callback
into the evaluator. Private examples and evaluation results live in other modules.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class Cost:
    """Measured work only. Counterfactual generation estimates are kept separately.

    Component seconds/GPU-seconds describe work; they are not added to measured
    request wall time (which already contains that work).
    """

    category: Literal["construction", "verification", "judge", "embedding", "training", "reindex", "initialization"]
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    gpu_seconds: float = 0.0
    optimizer_steps: int = 0

    def __post_init__(self) -> None:
        if self.category not in {"construction", "verification", "judge", "embedding", "training", "reindex",
                                 "initialization"}:
            raise ValueError("unknown cost category")
        for name in ("calls", "input_tokens", "output_tokens", "optimizer_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("seconds", "gpu_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.optimizer_steps and self.category != "training":
            raise ValueError("optimizer steps must be charged to training")
        if (self.input_tokens or self.output_tokens) and self.category not in {"construction", "verification", "judge"}:
            raise ValueError("LLM tokens must be charged to construction, verification or judge")


@dataclass(frozen=True, slots=True)
class CurrentQuery:
    position: int
    query_id: int
    prompt: str


@dataclass(frozen=True, slots=True)
class Candidate:
    entry_id: str
    answer: str
    # Optional provenance, never a handle allowing the evaluator to retrieve an answer.
    origin_query_id: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.entry_id, str) or not self.entry_id:
            raise ValueError("candidate needs an entry ID")
        if not isinstance(self.answer, str) or not self.answer.strip():
            raise ValueError("candidate needs an explicit nonempty answer")
        if self.origin_query_id is not None and type(self.origin_query_id) is not int:
            raise ValueError("origin query ID must be an integer")


@dataclass(frozen=True, slots=True)
class Decision:
    kind: Literal["hit", "miss"]
    candidate: Candidate | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"hit", "miss"} or (self.kind == "hit" and self.candidate is None):
            raise ValueError("a HIT requires an explicit candidate; kind must be hit or miss")
        if self.candidate is not None and not isinstance(self.candidate, Candidate):
            raise TypeError("invalid candidate")


@dataclass(frozen=True, slots=True)
class Verify:
    """Ask for one charged check of this candidate against the current request."""

    candidate: Candidate


@dataclass(frozen=True, slots=True)
class PolicyStep:
    action: Decision | Verify
    costs: tuple[Cost, ...] = ()


@dataclass(frozen=True, slots=True)
class Verification:
    """Only this paid verdict may cross the boundary before the final decision."""

    position: int
    candidate: Candidate
    equivalent: bool


@dataclass(frozen=True, slots=True)
class Observation:
    candidate: Candidate
    equivalent: bool


@dataclass(frozen=True, slots=True)
class Feedback:
    reason: Literal["miss", "paid_verification"]
    canonical_answer: str
    observation: Observation | None = None


@dataclass(frozen=True, slots=True)
class Update:
    query: CurrentQuery
    decision: Decision
    feedback: Feedback | None


@dataclass(frozen=True, slots=True)
class Memory:
    """None means unmeasured, never a claimed zero. RSS is process-wide."""

    entries: int | None = None
    answer_bytes: int | None = None
    embedding_bytes: int | None = None
    index_bytes: int | None = None
    replay_bytes: int | None = None
    model_bytes: int | None = None
    peak_rss_bytes: int | None = None
    peak_vram_bytes: int | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("memory counters must be nonnegative integers or None")


@dataclass(frozen=True, slots=True)
class UpdateReport:
    costs: tuple[Cost, ...] = ()
    admissions: int = 0
    synthetic_anchors: int = 0
    training_stop_reasons: tuple[str, ...] = ()
    memory: Memory = Memory()

    def __post_init__(self) -> None:
        for value in (self.admissions, self.synthetic_anchors):
            if type(value) is not int or value < 0:
                raise ValueError("update counts must be nonnegative integers")
        allowed = {"plateau", "epoch_cap", "step_cap", "trajectory_step_cap", "insufficient_data", "numerical_failure", "fit_complete"}
        if not isinstance(self.training_stop_reasons, tuple) or not set(self.training_stop_reasons) <= allowed:
            raise ValueError("invalid training stop reasons")
        if not isinstance(self.memory, Memory):
            raise TypeError("invalid memory snapshot")


class UpdateFailure(RuntimeError):
    """A failed update with measured work/admissions that must still be charged."""

    def __init__(self, message: str, report: UpdateReport):
        super().__init__(message)
        if not isinstance(report, UpdateReport):
            raise TypeError("failed update requires a valid partial report")
        self.report = report


class OnlinePolicy(Protocol):
    def initialize(self, seed: int) -> UpdateReport:
        """Initialize fresh state; no source, population size or future order is supplied."""
        ...

    def decide(self, query: CurrentQuery) -> PolicyStep:
        """Read current state; defer persistent learning/admission to update()."""
        ...

    def resolve_verification(self, query: CurrentQuery, verdict: Verification) -> PolicyStep:
        """Return a final HIT/MISS for the same candidate; no recursive verification."""
        ...

    def update(self, event: Update) -> UpdateReport:
        """Called only after scoring; feedback=None on an unverified HIT."""
        ...
