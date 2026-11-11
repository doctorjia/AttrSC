"""Single-pass prequential evaluation with an explicit feedback boundary."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from time import perf_counter
from typing import Any, Callable, Iterable

from .accounting import Ledger
from .contracts import (Candidate, Cost, CurrentQuery, Decision, Feedback, Observation, OnlinePolicy,
                        PolicyStep, Update, UpdateFailure, UpdateReport, Verification, Verify)
from .scoring import (AnswerScorer, GenerationEstimator, PaidVerifier, Score, TokenEstimate,
                      VerificationOutcome, FeedbackOutcome, MissFeedbackJudge)


ENGINE_VERSION = "streaming-v2-p5.1"


@dataclass(frozen=True, slots=True)
class PrivateExample:
    query_id: int
    prompt: str
    canonical_answer: str

    def __post_init__(self) -> None:
        if type(self.query_id) is not int or self.query_id < 0:
            raise ValueError("invalid query ID")
        if any(not isinstance(text, str) or not text.strip() for text in (self.prompt, self.canonical_answer)):
            raise ValueError("empty query or canonical answer")


@dataclass(frozen=True, slots=True)
class Event:
    """Evaluator-side immutable audit record; never passed to the policy."""

    position: int
    query_id: int
    kind: str
    score: Score
    prompt_sha256: str
    answer_sha256: str
    candidate_entry_id: str | None
    baseline_estimate: TokenEstimate
    feedback_reason: str | None
    real_observations: int
    costs: tuple[Cost, ...]
    report: UpdateReport
    serving_seconds: float
    update_seconds: float
    feedback_seconds: float
    scoring_seconds: float


@dataclass(frozen=True, slots=True)
class RunResult:
    summary: dict[str, Any]
    events: tuple[Event, ...]
    checkpoints: tuple[dict[str, Any], ...]


class EvaluationFailure(RuntimeError):
    """A partial run is explicitly failed, including a score committed before update failure."""

    def __init__(self, position: int | None, phase: str, summary: dict[str, Any]):
        super().__init__(f"evaluation failed at position {position}, phase {phase}; run is not rankable")
        self.position = position
        self.phase = phase
        self.summary = summary


class OnlineEngine:
    """One engine per method/config/seed. All private dependencies stay with the runner.

    This is a data/API boundary for trusted adapters, not a Python security sandbox.
    Adapters must defer learning to update() and must not open source files, inspect
    interpreter frames, retain another run's state or access external historical QA.
    """

    def __init__(self, examples: Iterable[PrivateExample], *, scorer: AnswerScorer,
                 estimator: GenerationEstimator, verifier: PaidVerifier | None = None,
                 miss_feedback_judge: MissFeedbackJudge | None = None,
                 event_sink: Callable[[Event], None] | None = None, collect_events: bool = False,
                 checkpoint_every: int = 1000, expected_requests: int | None = None,
                 expected_seed: int | None = None, run_metadata: dict[str, Any] | None = None):
        if checkpoint_every < 1 or (expected_requests is not None and expected_requests < 1):
            raise ValueError("invalid run length/checkpoint interval")
        self._examples = examples
        self._scorer = scorer
        self._estimator = estimator
        self._verifier = verifier
        self._miss_feedback_judge = miss_feedback_judge
        self._event_sink = event_sink
        self._collect_events = collect_events
        self._checkpoint_every = checkpoint_every
        self._expected_requests = expected_requests
        self._expected_seed = expected_seed
        self._metadata = json.loads(json.dumps(run_metadata or {}, allow_nan=False))
        self._used = False

    def run(self, policy_factory: Callable[[], OnlinePolicy], *, seed: int,
            resume_state=None, restore_policy=None, checkpoint=None, stop_requested=None) -> RunResult:
        if self._expected_seed is not None and seed != self._expected_seed:
            raise ValueError("run seed differs from the frozen query order seed")
        if self._used:
            raise RuntimeError("engine is single-use; construct a fresh engine and policy for every run")
        self._used = True
        ledger = Ledger()
        observed_ids: set[int] = set()
        seen_ids: set[int] = set()
        events: list[Event] = []
        checkpoints: list[dict[str, Any]] = []
        position = None
        phase = "initialize"
        cursor = 0
        interrupted = False

        def snapshot():
            return {"version": ENGINE_VERSION, "seed": seed, "metadata": self._metadata,
                    "expected_requests": self._expected_requests, "cursor": len(seen_ids),
                    "seen_ids": seen_ids.copy(), "observed_ids": observed_ids.copy(),
                    "ledger": vars(ledger).copy()}

        def charge(costs: tuple[Cost, ...], *, stage: str) -> None:
            if not isinstance(costs, tuple) or any(not isinstance(cost, Cost) for cost in costs):
                raise TypeError("cost reports must be immutable tuples of Cost")
            for cost in costs:
                if cost.category == "verification" and stage != "verification":
                    raise ValueError("verification charges are owned by the engine service")
                if cost.category in {"training", "reindex"} and stage != "update":
                    raise ValueError("learning/reindex work cannot occur before scoring")
                ledger.charge(cost)

        def check_candidate(candidate: Candidate | None) -> None:
            if candidate is not None:
                if not isinstance(candidate, Candidate):
                    raise TypeError("invalid candidate")
                if candidate.origin_query_id is not None and candidate.origin_query_id not in observed_ids:
                    raise ValueError("candidate provenance is not an acquired historical QA")

        def check_step(step: PolicyStep, *, stage: str) -> None:
            if not isinstance(step, PolicyStep) or not isinstance(step.action, (Decision, Verify)):
                raise TypeError("policy must return a PolicyStep with a Decision or Verify")
            charge(step.costs, stage=stage)
            check_candidate(step.action.candidate)

        try:
            started = perf_counter()
            policy = policy_factory()
            setup = policy.initialize(seed)
            if not isinstance(setup, UpdateReport):
                raise TypeError("initialize must return UpdateReport")
            if (setup.admissions or setup.synthetic_anchors or setup.memory.entries not in (None, 0)
                    or setup.memory.replay_bytes not in (None, 0)):
                raise ValueError("cache must start empty")
            if resume_state is not None:
                if (resume_state["version"] != ENGINE_VERSION or resume_state["seed"] != seed
                        or resume_state["metadata"] != self._metadata
                        or resume_state["expected_requests"] != self._expected_requests or restore_policy is None):
                    raise ValueError("resume binding differs from engine/configuration/seed/population")
                cursor = resume_state["cursor"]
                seen_ids, observed_ids = set(resume_state["seen_ids"]), set(resume_state["observed_ids"])
                if len(seen_ids) != cursor or not observed_ids <= seen_ids:
                    raise ValueError("invalid checkpoint feedback boundary")
                ledger.__dict__.update(resume_state["ledger"])
                if ledger.counts["requests"] != cursor or ledger.counts["update_calls"] != cursor:
                    raise ValueError("checkpoint must be after a fully committed update")
                restore_policy(policy)
                if policy._position != cursor:
                    raise ValueError("policy and evaluator checkpoint cursors disagree")
                seconds = perf_counter() - started
                ledger.charge(Cost("initialization", calls=1, seconds=seconds))
                ledger.seconds["recovery"] += seconds
            else:
                charge(setup.costs, stage="initialize")
                ledger.record_report(setup)
                ledger.seconds["initialize"] = perf_counter() - started
            if checkpoint is not None:
                checkpoint(policy, snapshot())
            # No lookahead: the next example is requested only after the previous update and sink finish.
            phase = "input"
            for position, example in enumerate(self._examples):
                if position < cursor:
                    if example.query_id not in seen_ids:
                        raise ValueError("resume prefix differs from the committed sequence")
                    continue
                phase = "input"
                if not isinstance(example, PrivateExample) or example.query_id in seen_ids:
                    raise ValueError("stream must contain unique PrivateExample query IDs")
                if self._expected_requests is not None and position >= self._expected_requests:
                    raise ValueError("stream exceeds expected population")
                seen_ids.add(example.query_id)
                query = CurrentQuery(position, example.query_id, example.prompt)
                phase = "decide"
                started = perf_counter()
                step = policy.decide(query)
                check_step(step, stage="decide")
                costs = list(step.costs)
                verification = None
                if isinstance(step.action, Verify):
                    phase = "verification"
                    if self._verifier is None:
                        raise ValueError("verification requested without an explicitly metered service")
                    candidate = step.action.candidate
                    outcome = self._verifier.verify(query.prompt, candidate.answer, example.canonical_answer)
                    if not isinstance(outcome, VerificationOutcome):
                        raise TypeError("verifier must return VerificationOutcome")
                    # Charge BEFORE releasing even the boolean verdict.
                    charge((outcome.cost,), stage="verification")
                    costs.append(outcome.cost)
                    verification = Verification(position, candidate, outcome.equivalent)
                    phase = "resolve_verification"
                    step = policy.resolve_verification(query, verification)
                    check_step(step, stage="resolve")
                    costs.extend(step.costs)
                    if not isinstance(step.action, Decision) or step.action.candidate != candidate:
                        raise ValueError("verification must resolve once for the same candidate")
                decision = step.action
                if not isinstance(decision, Decision):
                    raise TypeError("expected a final decision")
                # Canonical replay is private until the response has been scored.
                answer = decision.candidate.answer if decision.kind == "hit" else example.canonical_answer
                serving_seconds = perf_counter() - started

                phase = "score"
                started = perf_counter()
                score = self._scorer.score(answer, example.canonical_answer)
                baseline = self._estimator.estimate(query.prompt, example.canonical_answer)
                if not isinstance(score, Score) or not isinstance(baseline, TokenEstimate):
                    raise TypeError("invalid evaluator score/estimate")
                ledger.record_score(hit=decision.kind == "hit", score=score, baseline=baseline)
                scoring_seconds = perf_counter() - started
                ledger.seconds["scoring"] += scoring_seconds

                phase = "feedback"
                started = perf_counter()
                feedback = None
                observation = None
                if decision.kind == "miss" or verification is not None:
                    if decision.candidate is not None:
                        # A paid verifier's possibly imperfect verdict is not replaced by private gold.
                        if verification is not None:
                            equivalent = verification.equivalent
                        elif self._miss_feedback_judge is not None:
                            outcome = self._miss_feedback_judge.judge(
                                query.prompt, decision.candidate.answer, example.canonical_answer)
                            if not isinstance(outcome, FeedbackOutcome):
                                raise TypeError("MISS judge must return FeedbackOutcome")
                            charge(outcome.costs, stage="feedback")
                            costs.extend(outcome.costs)
                            equivalent = outcome.equivalent
                        else:
                            equivalent = self._scorer.score(decision.candidate.answer,
                                                            example.canonical_answer).equivalent
                        observation = Observation(decision.candidate, equivalent)
                    feedback = Feedback("miss" if decision.kind == "miss" else "paid_verification",
                                        example.canonical_answer, observation)
                    observed_ids.add(query.query_id)
                    ledger.counts["real_observations"] += int(observation is not None)
                feedback_seconds = perf_counter() - started
                ledger.seconds["feedback"] += feedback_seconds

                phase = "update"
                started = perf_counter()
                try:
                    report = policy.update(Update(query, decision, feedback))
                except UpdateFailure as failure:
                    charge(failure.report.costs, stage="update")
                    ledger.record_report(failure.report)
                    ledger.seconds["serving"] += serving_seconds
                    ledger.seconds["update"] += perf_counter() - started
                    raise
                update_seconds = perf_counter() - started
                if not isinstance(report, UpdateReport):
                    raise TypeError("update must return UpdateReport")
                charge(report.costs, stage="update")
                costs.extend(report.costs)
                ledger.record_report(report)
                ledger.counts["update_calls"] += 1
                ledger.seconds["serving"] += serving_seconds
                ledger.seconds["update"] += update_seconds
                ledger.serving_latencies.append(serving_seconds)
                ledger.online_latencies.append(serving_seconds + feedback_seconds + update_seconds)
                event = Event(position, query.query_id, decision.kind, score,
                              hashlib.sha256(query.prompt.encode("utf-8")).hexdigest(),
                              hashlib.sha256(answer.encode("utf-8")).hexdigest(),
                              decision.candidate.entry_id if decision.candidate is not None else None,
                              baseline, feedback.reason if feedback else None, int(observation is not None),
                              tuple(costs), report, serving_seconds, update_seconds, feedback_seconds,
                              scoring_seconds)
                phase = "event_sink"
                if self._event_sink is not None:
                    self._event_sink(event)
                if self._collect_events:
                    events.append(event)
                if (position + 1) % self._checkpoint_every == 0:
                    checkpoints.append(ledger.summary(status="running"))
                interrupted = bool(stop_requested and stop_requested())
                if checkpoint is not None and ((position + 1) % self._checkpoint_every == 0 or interrupted):
                    phase = "checkpoint"
                    checkpoint(policy, snapshot())
                if interrupted:
                    break
                phase = "input"
            phase = "finalize"
            if not seen_ids or (not interrupted and self._expected_requests is not None and len(seen_ids) != self._expected_requests):
                raise ValueError("stream is empty or shorter than expected population")
            if checkpoint is not None and not interrupted:
                checkpoint(policy, snapshot())
            summary = ledger.summary(status="interrupted" if interrupted else "complete")
            summary["seed"] = seed
            summary["engine_version"] = ENGINE_VERSION
            summary["run_metadata"] = self._metadata
            summary["generation_estimate"] = {"model": self._estimator.model,
                                               "tokenizer": self._estimator.tokenizer,
                                               "kind": "counterfactual_canonical_replay"}
            if not checkpoints or checkpoints[-1]["requests"] != len(seen_ids):
                checkpoints.append(summary.copy())
            return RunResult(summary, tuple(events), tuple(checkpoints))
        except Exception as exc:
            summary = ledger.summary(status="failed")
            summary.update(seed=seed, engine_version=ENGINE_VERSION, run_metadata=self._metadata)
            raise EvaluationFailure(position, phase, summary) from exc


def event_dict(event: Event) -> dict[str, Any]:
    """Text-free structured output for an evaluator-owned JSONL sink."""
    return asdict(event)
