"""Causality and leakage regressions for the shared online evaluator."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, fields
import json
from types import SimpleNamespace

import pytest

from benchmarks.lmarena_stream.contracts import (
    Candidate, Cost, CurrentQuery, Decision, Memory, PolicyStep, Update, UpdateReport, Verify,
)
from benchmarks.lmarena_stream.engine import EvaluationFailure, OnlineEngine, PrivateExample
from benchmarks.lmarena_stream.output import BoundedJsonlSink
from benchmarks.lmarena_stream.scoring import (
    CosineAnswerScorer, GenerationEstimator, TokenEstimate, VerificationOutcome,
)


VECTORS = {"alpha": [1, 0], "similar": [0.9, 0.1], "beta": [0, 1], "boundary": [0.8, 0.6]}


def scorer():
    return CosineAnswerScorer(VECTORS.__getitem__, dimensions=2, model="test_vectors")


def estimator():
    return GenerationEstimator(lambda _: 10, lambda _: 5, model="test", tokenizer="test_fixed_counts")


def examples(*answers):
    return [PrivateExample(i, f"query {i}", answer) for i, answer in enumerate(answers)]


class RememberFirst:
    """Learns only from the first acquired answer; every later request uses that entry."""

    def __init__(self, trace=None):
        self.trace = trace if trace is not None else []
        self.candidate = None

    def initialize(self, seed):
        self.trace.append(("initialize", seed))
        return UpdateReport()

    def decide(self, query):
        self.trace.append(("decide", asdict(query)))
        return PolicyStep(Decision("miss") if self.candidate is None else Decision("hit", self.candidate))

    def update(self, event):
        self.trace.append(("update", asdict(event)))
        if self.candidate is None:
            assert event.feedback is not None
            self.candidate = Candidate("first", event.feedback.canonical_answer, event.query.query_id)
        return UpdateReport()


def run(policy, records, **kwargs):
    engine = OnlineEngine(records, scorer=scorer(), estimator=estimator(), collect_events=True, **kwargs)
    return engine.run(lambda: policy, seed=42)


def test_score_precedes_update_and_current_miss_cannot_turn_into_hit():
    timeline = []
    base = scorer()

    class TracedScorer:
        def score(self, answer, gold):
            timeline.append("score")
            return base.score(answer, gold)

    class Learner(RememberFirst):
        def decide(self, query):
            timeline.append("decide")
            return super().decide(query)

        def update(self, event):
            timeline.append("update")
            return super().update(event)

    result = OnlineEngine(examples("alpha", "similar"), scorer=TracedScorer(), estimator=estimator(),
                          collect_events=True).run(Learner, seed=42)
    assert timeline == ["decide", "score", "update", "decide", "score", "update"]
    assert [event.kind for event in result.events] == ["miss", "hit"]
    assert result.summary["misses"] == 1 and result.summary["correct_hits"] == 1


def test_unverified_hit_gold_never_reaches_policy_even_when_score_changes():
    positive, negative = RememberFirst(), RememberFirst()
    first = run(positive, examples("alpha", "similar"))
    second = run(negative, examples("alpha", "beta"))
    assert positive.trace == negative.trace
    assert first.events[1].score.equivalent and not second.events[1].score.equivalent
    assert positive.trace[-1][1]["feedback"] is None
    assert first.summary["real_observations"] == second.summary["real_observations"] == 0


def test_future_queries_answers_and_length_cannot_change_prefix_learning():
    a, b = RememberFirst(), RememberFirst()
    prefix = examples("alpha", "similar")
    one = run(a, prefix + [PrivateExample(90, "future A", "beta")])
    two = run(b, prefix + [PrivateExample(91, "future B", "alpha"),
                          PrivateExample(92, "another unseen query", "beta")])
    assert a.trace[:5] == b.trace[:5]
    for left, right in zip(one.events[:2], two.events[:2]):
        assert (left.kind, left.score, left.feedback_reason) == (right.kind, right.score, right.feedback_reason)


def test_iterator_is_not_prefetched_before_previous_update():
    state = {"updates": 0}

    def stream():
        for position, answer in enumerate(["alpha", "similar", "beta"]):
            assert state["updates"] == position
            yield PrivateExample(position, f"query {position}", answer)

    class Learner(RememberFirst):
        def update(self, event):
            report = super().update(event)
            state["updates"] += 1
            return report

    assert run(Learner(), stream()).summary["requests"] == 3


def test_public_messages_are_minimal_and_immutable():
    assert {field.name for field in fields(CurrentQuery)} == {"position", "query_id", "prompt"}
    assert {field.name for field in fields(Update)} == {"query", "decision", "feedback"}
    query = CurrentQuery(0, 5, "current query")
    with pytest.raises(FrozenInstanceError):
        query.prompt = "changed"
    assert not hasattr(query, "__dict__")
    assert not any(hasattr(query, name) for name in ("answer", "order", "seed", "source", "scorer", "gold"))


@pytest.mark.parametrize("origin", [0, 1, 999])
def test_current_and_future_qa_cannot_be_used_as_historical_provenance(origin):
    class BadPolicy(RememberFirst):
        def decide(self, query):
            return PolicyStep(Decision("hit", Candidate("cheat", "alpha", origin)))

    with pytest.raises(EvaluationFailure) as failure:
        run(BadPolicy(), examples("alpha", "beta"))
    assert "not an acquired historical QA" in str(failure.value.__cause__)
    assert failure.value.summary["requests"] == 0


def test_seen_but_unverified_query_is_not_acquired_qa():
    class BadPolicy(RememberFirst):
        def decide(self, query):
            if query.position == 2:
                return PolicyStep(Decision("hit", Candidate("unobserved", "alpha", 1)))
            return super().decide(query)

    with pytest.raises(EvaluationFailure) as failure:
        run(BadPolicy(), examples("alpha", "similar", "beta"))
    assert failure.value.summary["requests"] == 2


class TestVerifier:
    __test__ = False

    def __init__(self, trace, equivalent):
        self.trace = trace
        self.equivalent = equivalent

    def verify(self, prompt, candidate_answer, canonical_answer):
        self.trace.append("paid_service")
        return VerificationOutcome(self.equivalent, Cost("verification", calls=1, input_tokens=2,
                                                        output_tokens=1, seconds=0.01))


class VerifyFirst(RememberFirst):
    def decide(self, query):
        if self.candidate is None:
            return super().decide(query)
        return PolicyStep(Verify(self.candidate))

    def resolve_verification(self, query, verdict):
        assert not hasattr(verdict, "canonical_answer")
        self.trace.append(("resolve", asdict(verdict)))
        return PolicyStep(Decision("hit" if verdict.equivalent else "miss", verdict.candidate))


@pytest.mark.parametrize("accepted", [True, False])
def test_paid_verification_exposes_only_verdict_then_feedback_after_scoring(accepted):
    trace = []
    policy = VerifyFirst(trace)
    result = run(policy, examples("alpha", "similar" if accepted else "beta"),
                 verifier=TestVerifier(trace, accepted))
    assert trace.index("paid_service") < next(i for i, item in enumerate(trace) if item[0] == "resolve")
    update = trace[-1][1]
    assert update["feedback"]["observation"]["equivalent"] is accepted
    assert update["feedback"]["reason"] == ("paid_verification" if accepted else "miss")
    assert result.summary["verification_calls"] == 1
    assert result.summary["actual_extra_llm_tokens"] == 3
    assert result.summary["real_observations"] == 1
    assert result.summary["net_correct_hit_token_savings"] == (12 if accepted else -3)


def test_verifier_error_is_not_replaced_with_evaluator_gold():
    policy = VerifyFirst()
    result = run(policy, examples("alpha", "beta"), verifier=TestVerifier([], True))
    assert not result.events[1].score.equivalent
    assert policy.trace[-1][1]["feedback"]["observation"]["equivalent"] is True
    assert result.summary["wrong_hits"] == 1
    assert result.summary["net_correct_hit_token_savings"] == -3


def test_verification_cannot_be_requested_without_charged_service():
    with pytest.raises(EvaluationFailure) as failure:
        run(VerifyFirst(), examples("alpha", "similar"))
    assert failure.value.phase == "verification"
    assert failure.value.summary["requests"] == 1
    with pytest.raises(ValueError, match="metered LLM tokens"):
        VerificationOutcome(True, Cost("verification", calls=1))


def test_unmetered_verifier_output_cannot_release_a_verdict_or_feedback():
    class UnmeteredVerifier:
        def verify(self, *args):
            return SimpleNamespace(equivalent=True)

    policy = VerifyFirst()
    with pytest.raises(EvaluationFailure) as failure:
        run(policy, examples("alpha", "similar"), verifier=UnmeteredVerifier())
    assert failure.value.phase == "verification"
    assert not any(item[0] == "resolve" for item in policy.trace)
    assert len([item for item in policy.trace if item[0] == "update"]) == 1


@pytest.mark.parametrize("replacement", [Decision("miss"), Verify(Candidate("first", "alpha", 0))])
def test_verification_cannot_switch_candidate_or_recursively_probe_gold(replacement):
    class BadPolicy(VerifyFirst):
        def resolve_verification(self, query, verdict):
            return PolicyStep(replacement)

    with pytest.raises(EvaluationFailure) as failure:
        run(BadPolicy(), examples("alpha", "similar"), verifier=TestVerifier([], True))
    assert failure.value.phase == "resolve_verification"
    assert failure.value.summary["verification_calls"] == 1


def test_miss_candidate_feedback_arrives_after_score_once():
    class AlwaysMiss(RememberFirst):
        def decide(self, query):
            return PolicyStep(Decision("miss", self.candidate))

    policy = AlwaysMiss()
    result = run(policy, examples("alpha", "beta"))
    feedback = policy.trace[-1][1]["feedback"]
    assert feedback["canonical_answer"] == "beta"
    assert feedback["observation"]["equivalent"] is False
    assert result.summary["real_observations"] == 1
    assert result.summary["misses"] == 2 and result.summary["wrong_answers"] == 0


def test_cold_start_training_costs_and_wrong_hits_are_included():
    class TrainingPolicy(RememberFirst):
        def initialize(self, seed):
            super().initialize(seed)
            return UpdateReport(costs=(Cost("initialization", seconds=0.5),
                                       Cost("construction", calls=1, input_tokens=2)))

        def update(self, event):
            super().update(event)
            if event.feedback is None:
                return UpdateReport(memory=Memory(entries=1, peak_vram_bytes=20))
            return UpdateReport(costs=(Cost("training", calls=1, optimizer_steps=2, seconds=2, gpu_seconds=1),
                                       Cost("reindex", calls=1, seconds=0.4, gpu_seconds=0.2),
                                       Cost("construction", calls=1, output_tokens=3)),
                                admissions=1, synthetic_anchors=2, training_stop_reasons=("step_cap",),
                                memory=Memory(entries=1, peak_vram_bytes=50))

    result = run(TrainingPolicy(), examples("alpha", "similar", "beta"), checkpoint_every=2)
    s = result.summary
    assert (s["requests"], s["misses"], s["correct_hits"], s["wrong_hits"], s["wrong_answers"]) == (3, 1, 1, 1, 1)
    assert s["estimated_miss_generation_tokens"] == 15
    assert s["gross_avoided_tokens"] == 30 and s["correct_hit_avoided_tokens"] == 15
    assert s["actual_extra_llm_tokens"] == 5 and s["net_correct_hit_token_savings"] == 10
    assert s["training_steps"] == 2 and s["training_updates"] == 1
    assert s["training_seconds"] == 2 and s["gpu_seconds"] == pytest.approx(1.2)
    assert s["synthetic_anchors"] == 2 and s["real_observations"] == 0
    assert s["peak_memory"]["peak_vram_bytes"] == 50 and s["peak_memory"]["replay_bytes"] is None
    assert s["training_stop_reasons"] == {"step_cap": 1}
    assert [item["requests"] for item in result.checkpoints] == [2, 3]
    assert s["wrong_hit_fraction"] == 0.5


def test_no_hit_fraction_is_undefined_not_misreported_as_measured_zero():
    result = run(RememberFirst(), examples("alpha"))
    assert result.summary["wrong_hit_fraction"] is None
    assert result.summary["live_generation_calls"] == 0
    assert result.summary["backend_replay_calls"] == 1


def test_update_failure_retains_pre_update_score_and_aborts_future_requests():
    class FailedUpdate(RememberFirst):
        def update(self, event):
            raise RuntimeError("training failed")

    with pytest.raises(EvaluationFailure) as failure:
        run(FailedUpdate(), examples("alpha", "beta"))
    assert failure.value.phase == "update"
    assert failure.value.summary["status"] == "failed"
    assert failure.value.summary["requests"] == failure.value.summary["misses"] == 1
    assert failure.value.summary["update_calls"] == 0


def test_missing_answer_embedding_aborts_without_gold_update():
    policy = RememberFirst()
    with pytest.raises(EvaluationFailure) as failure:
        run(policy, examples("alpha", "no vector"))
    assert failure.value.phase == "score"
    assert len([item for item in policy.trace if item[0] == "update"]) == 1


@pytest.mark.parametrize("stage", ["initialize", "decide"])
def test_training_cannot_be_reported_before_first_feedback(stage):
    class BadPolicy(RememberFirst):
        def initialize(self, seed):
            if stage == "initialize":
                return UpdateReport(costs=(Cost("training", optimizer_steps=1),))
            return super().initialize(seed)

        def decide(self, query):
            return PolicyStep(Decision("miss"), costs=(Cost("training", optimizer_steps=1),))

    with pytest.raises(EvaluationFailure) as failure:
        run(BadPolicy(), examples("alpha"))
    assert "cannot occur before scoring" in str(failure.value.__cause__)


@pytest.mark.parametrize("memory", [Memory(entries=1), Memory(replay_bytes=100)])
def test_prefilled_cache_or_replay_is_rejected(memory):
    class WarmPolicy(RememberFirst):
        def initialize(self, seed):
            return UpdateReport(memory=memory)

    with pytest.raises(EvaluationFailure) as failure:
        run(WarmPolicy(), examples("alpha"))
    assert failure.value.phase == "initialize"
    assert failure.value.summary["requests"] == 0


def test_fresh_factory_each_run_and_engine_cannot_be_reused():
    created = []

    def factory():
        policy = RememberFirst()
        created.append(policy)
        return policy

    for _ in range(2):
        engine = OnlineEngine(examples("alpha"), scorer=scorer(), estimator=estimator())
        assert engine.run(factory, seed=42).summary["misses"] == 1
        with pytest.raises(RuntimeError, match="single-use"):
            engine.run(factory, seed=42)
    assert len(created) == 2 and created[0] is not created[1]


@pytest.mark.parametrize("records,expected", [(examples("alpha"), 2), (examples("alpha", "beta"), 1),
                                               (examples("alpha") * 2, 2), ([], None)])
def test_invalid_stream_never_becomes_complete(records, expected):
    with pytest.raises(EvaluationFailure) as failure:
        run(RememberFirst(), records, expected_requests=expected)
    assert failure.value.summary["status"] == "failed"


def test_cosine_scoring_normalizes_and_checks_actual_answers_including_absent_pairs():
    s = scorer()
    assert s.score("alpha", "boundary").equivalent
    assert s.score("alpha", "boundary").similarity == pytest.approx(0.8)
    assert not s.score("alpha", "beta").equivalent
    assert s.score("alpha", "similar").equivalent
    # Identical canonical replay doesn't load an embedding model.
    assert s.score("new identical answer", "new identical answer").equivalent


@pytest.mark.parametrize("vector", [[0, 0], [float("nan"), 1], [1], [float("inf"), 0]])
def test_bad_vectors_fail_closed(vector):
    s = CosineAnswerScorer(lambda _: vector, dimensions=2)
    with pytest.raises(ValueError, match="embedding"):
        s.score("a", "b")


@pytest.mark.parametrize("kwargs", [{"input_tokens": -1}, {"input_tokens": 1.5}, {"seconds": float("nan")},
                                    {"gpu_seconds": -1}, {"optimizer_steps": 1}])
def test_invalid_costs_cannot_reduce_totals(kwargs):
    with pytest.raises(ValueError):
        Cost("construction", **kwargs)


def test_estimator_uses_explicit_prompt_template_and_answer_counters():
    seen = []
    e = GenerationEstimator(lambda text: seen.append(("chat", text)) or 8,
                            lambda text: seen.append(("output", text)) or 3, model="m", tokenizer="t")
    assert e.estimate("question", "answer") == TokenEstimate(8, 3)
    assert seen == [("chat", "question"), ("output", "answer")]


def test_bounded_text_free_output_and_exclusive_creation(tmp_path):
    event = run(RememberFirst(), examples("alpha")).events[0]
    path = tmp_path / "events.jsonl"
    with BoundedJsonlSink(path, max_bytes=10_000, reserve_bytes=0) as sink:
        sink(event)
        assert sink.written_bytes == path.stat().st_size
    row = json.loads(path.read_text())
    assert row["query_id"] == 0 and row["score"]["equivalent"]
    assert "canonical_answer" not in path.read_text() and "alpha" not in path.read_text()
    with pytest.raises(FileExistsError):
        BoundedJsonlSink(path, reserve_bytes=0)
    with BoundedJsonlSink(tmp_path / "tiny.jsonl", max_bytes=10, reserve_bytes=0) as sink:
        with pytest.raises(OSError, match="byte budget"):
            sink(event)
    assert (tmp_path / "tiny.jsonl").stat().st_size == 0


def test_log_refuses_low_space_before_creating_directories(tmp_path, monkeypatch):
    from benchmarks.lmarena_stream import output
    monkeypatch.setattr(output.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="free space"):
        BoundedJsonlSink(tmp_path / "absent" / "events.jsonl")
    assert not (tmp_path / "absent").exists()
