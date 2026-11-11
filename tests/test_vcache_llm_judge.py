"""Feedback isolation, paid retries, exact embedding memo and native resume parity."""
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from benchmarks.lmarena_stream.contracts import Candidate, Cost, Decision, PolicyStep, UpdateReport
from benchmarks.lmarena_stream.engine import EvaluationFailure, OnlineEngine, PrivateExample
from benchmarks.lmarena_stream.scoring import CosineAnswerScorer, FeedbackOutcome, GenerationEstimator
from benchmarks.lmarena_stream.vcache_judge import PersistentEmbedding, ReuseJudge


def estimator():
    return GenerationEstimator(lambda _: 10, lambda _: 20, model="test", tokenizer="test")


class Policy:
    def __init__(self):
        self.candidate = None
        self.feedback = []
    def initialize(self, seed):
        return UpdateReport()
    def decide(self, query):
        kind = "hit" if query.position == 2 else "miss"
        return PolicyStep(Decision(kind, self.candidate))
    def update(self, event):
        self.feedback.append(event.feedback)
        if self.candidate is None:
            self.candidate = Candidate("first", event.feedback.canonical_answer, event.query.query_id)
        return UpdateReport()


def test_judge_only_on_candidate_miss_and_never_replaced_by_private_gold():
    private_calls, calls = [], []
    class Scorer:
        def score(self, answer, canonical):
            from benchmarks.lmarena_stream.scoring import Score
            private_calls.append((answer, canonical))
            return Score(answer == canonical, float(answer == canonical))
    class Judge:
        def judge(self, prompt, candidate, canonical):
            calls.append((prompt, candidate, canonical))
            return FeedbackOutcome(True, (Cost("judge", calls=1, input_tokens=7, output_tokens=2),))
    policy = Policy()
    result = OnlineEngine([PrivateExample(i, f"q{i}", f"a{i}") for i in range(3)],
                          scorer=Scorer(), estimator=estimator(), miss_feedback_judge=Judge(),
                          collect_events=True).run(lambda: policy, seed=42)
    assert calls == [("q1", "a0", "a1")]
    assert private_calls == [("a0", "a0"), ("a1", "a1"), ("a0", "a2")]
    assert policy.feedback[0].observation is None
    assert policy.feedback[1].observation.equivalent is True
    assert policy.feedback[2] is None
    assert result.summary["real_observations"] == 1
    assert result.summary["wrong_hits"] == 1
    assert result.summary["actual_extra_llm_tokens"] == 9
    assert result.summary["net_correct_hit_token_savings"] == -9


def test_judge_failure_stops_without_negative_observation_or_fallback():
    class Judge:
        def judge(self, *args):
            raise RuntimeError("uncertain")
    policy = Policy()
    scorer = CosineAnswerScorer(lambda _: [1., 0.], dimensions=2)
    with pytest.raises(EvaluationFailure) as err:
        OnlineEngine([PrivateExample(i, f"q{i}", "same") for i in range(2)],
                     scorer=scorer, estimator=estimator(), miss_feedback_judge=Judge()).run(lambda: policy, seed=42)
    assert err.value.phase == "feedback"
    assert len(policy.feedback) == 1
    assert err.value.summary["real_observations"] == 0


@pytest.mark.parametrize("costs", [(), (Cost("judge", calls=1),), (Cost("verification", calls=1, input_tokens=1),)])
def test_unmetered_feedback_rejected(costs):
    with pytest.raises(ValueError):
        FeedbackOutcome(True, costs)


class Tokenizer:
    def apply_chat_template(self, *args, **kwargs):
        return [1] * 30


def client_with(responses):
    def respond(request):
        payload = responses.pop(0)
        return httpx.Response(200, json=payload)
    return httpx.Client(transport=httpx.MockTransport(respond))


def response(verdict, reason="equivalent", done="stop"):
    return {"prompt_eval_count": 80, "eval_count": 9, "done_reason": done,
            "message": {"content": json.dumps({"verdict": verdict, "reason": reason})}}


def test_retry_costs_and_physical_usage_survive_reopen(tmp_path, monkeypatch):
    monkeypatch.setattr("benchmarks.lmarena_stream.vcache_judge.sleep", lambda _: None)
    path = tmp_path / "judge.jsonl"
    judge = ReuseJudge(path, base_url="http://test", model="test", seed=42, tokenizer=Tokenizer(), reserve=0,
                       client=client_with([response("uncertain"), response("not_reusable")]))
    result = judge.judge("q", "candidate", "reference")
    assert result.equivalent is False
    assert len(result.costs) == 2
    assert sum(c.input_tokens for c in result.costs) == 160
    assert judge.summary()["invalid_verdicts"] == 1
    assert judge.summary()["unknown_usage_attempts"] == 0
    judge.close()
    reopened = ReuseJudge(path, base_url="http://test", model="test", seed=42, tokenizer=Tokenizer(), reserve=0,
                         client=client_with([]))
    assert reopened.summary()["calls"] == 2
    reopened.close()


def test_uncertain_and_truncated_outputs_never_release_feedback(tmp_path, monkeypatch):
    monkeypatch.setattr("benchmarks.lmarena_stream.vcache_judge.sleep", lambda _: None)
    judge = ReuseJudge(tmp_path / "judge.jsonl", base_url="http://test", model="test", seed=42,
                       tokenizer=Tokenizer(), reserve=0,
                       client=client_with([response("reusable", done="length"), response("uncertain")]))
    with pytest.raises(RuntimeError, match="unavailable"):
        judge.judge("q", "a", "b")
    assert judge.last is None and judge.summary()["calls"] == 2
    judge.close()


def test_embedding_memo_reopen_preserves_bits_and_binding(tmp_path):
    class Backend:
        dim = 2
        def __init__(self):
            self.calls = 0
        def encode(self, text):
            self.calls += 1
            return np.array([.6, .8], dtype=np.float32)
        def close(self):
            pass
    path = tmp_path / "memo.db"
    backend = Backend()
    memo = PersistentEmbedding(path, backend, {"model": "pinned"})
    first = memo.encode("a")
    assert np.array_equal(first, memo.encode("a")) and backend.calls == 1
    first[0] = 9  # callers cannot corrupt the persistent vector
    memo.close()
    memo = PersistentEmbedding(path, backend, {"model": "pinned"})
    assert np.array_equal(memo.encode("a"), np.array([.6, .8], dtype=np.float32))
    assert backend.calls == 1
    memo.close()
    with pytest.raises(ValueError, match="different model"):
        PersistentEmbedding(path, backend, {"model": "changed"})


def test_native_vcache_split_resume_matches_uninterrupted_labels_and_actions(tmp_path):
    from benchmarks.lmarena_stream.adapters.vcache import VCacheOnline
    from benchmarks.lmarena_stream.checkpoint import CheckpointStore
    from benchmarks.lmarena_stream.policy_state import export_policy, restore_policy
    class Encoder:
        def encode(self, text):
            # Small, fixed geometry with multiple candidate neighborhoods.
            i = int(text[1:]) % 5
            return np.array([1., i / 5, (i % 2) / 3], dtype=np.float32)
    class Judge:
        def judge(self, q, candidate, canonical):
            equivalent = int(q[1:]) % 7 != 0
            return FeedbackOutcome(equivalent, (Cost("judge", calls=1, input_tokens=4, output_tokens=1),))
    records = [PrivateExample(i, f"q{i}", f"a{i}") for i in range(100)]
    scorer = CosineAnswerScorer(Encoder().encode, dimensions=3)
    def engine():
        return OnlineEngine(records, scorer=scorer, estimator=estimator(), miss_feedback_judge=Judge(),
                            expected_requests=100, checkpoint_every=10, collect_events=True)
    factory = lambda: VCacheOnline(Encoder(), min_real_observations=4)
    full = engine().run(factory, seed=42)
    store = CheckpointStore(tmp_path / "checkpoint", {"test": 1}, reserve_bytes=0)
    seen = []
    def checkpoint(p, state):
        store.save({"engine": state, "policy": export_policy(p)})
        seen.append(state["cursor"])
    partial = engine().run(factory, seed=42, checkpoint=checkpoint,
                           stop_requested=lambda: bool(seen and seen[-1] >= 40))
    saved = store.load()
    resumed = engine().run(factory, seed=42, resume_state=saved["engine"],
                           restore_policy=lambda p: restore_policy(p, saved["policy"]))
    def trace(events):
        return [(e.position, e.kind, e.candidate_entry_id, e.real_observations,
                 e.report.admissions, e.score.equivalent) for e in events]
    assert trace(full.events) == trace(partial.events + resumed.events)
    for key in ("hits", "misses", "real_observations", "entry_admissions", "actual_extra_llm_tokens"):
        assert resumed.summary[key] == full.summary[key]
    assert full.summary["real_observations"] > 4


def test_journal_repair_keeps_unknown_calls_visible(tmp_path):
    from benchmarks.lmarena_stream.vcache_judge import repair_incomplete_tail
    path = tmp_path / "judge.jsonl"
    path.write_bytes(b'{"kind":"start","id":"pending"}\n{"kind":"receipt","id":')
    repair_incomplete_tail(path)
    assert path.read_bytes() == b'{"kind":"start","id":"pending"}\n'
    judge = ReuseJudge(path, base_url="http://test", model="test", seed=42, tokenizer=Tokenizer(), reserve=0,
                       client=client_with([]))
    assert judge.summary()["unknown_usage_attempts"] == 1
    judge.close()


def test_source_binding_excludes_time_and_free_space_but_pins_data():
    from scripts.run_vcache_llm_judge import source_binding
    source = SimpleNamespace(verification={"manifest_sha256": "m", "protocol_sha256": "p",
        "counts": {"queries": 42580}, "seeds": [42, 43, 44], "verified_at": "before", "free_bytes": 100})
    before = source_binding(source)
    source.verification.update(verified_at="after", free_bytes=50)
    assert source_binding(source) == before
    source.verification["manifest_sha256"] = "different"
    assert source_binding(source) != before


def test_context_overflow_never_sends_a_truncated_request(tmp_path):
    class LongTokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return range(131072)
    judge = ReuseJudge(tmp_path / "judge.jsonl", base_url="http://test", model="test", seed=42,
                       tokenizer=LongTokenizer(), reserve=0, client=client_with([]))
    with pytest.raises(ValueError, match="refuses context truncation"):
        judge.judge("q", "a", "b")
    assert judge.summary()["attempts"] == 0
    judge.close()


def test_short_unlisted_reason_does_not_discard_valid_boolean_verdict(tmp_path):
    judge = ReuseJudge(tmp_path / "judge.jsonl", base_url="http://test", model="test", seed=42,
                       tokenizer=Tokenizer(), reserve=0,
                       client=client_with([response("not_reusable", reason="language_mismatch")]))
    outcome = judge.judge("q", "a", "b")
    assert outcome.equivalent is False
    assert judge.last["reason"] == "language_mismatch"
    assert len(outcome.costs) == 1
    judge.close()


def test_supervisor_marks_early_worker_failure_instead_of_stale_running(tmp_path, monkeypatch):
    import scripts.run_vcache_llm_judge as runner
    (tmp_path / "status.json").write_text(json.dumps({"status": "running", "requests": 10}))
    calls = []
    class FailedWorker:
        def __init__(self, *args, **kwargs):
            calls.append(args)
        def wait(self):
            return 1
    monkeypatch.setattr(runner.subprocess, "Popen", FailedWorker)
    monkeypatch.setattr(runner, "sleep", lambda _: None)
    monkeypatch.setattr(runner.signal, "signal", lambda *args: None)
    runner.supervise(tmp_path)
    assert len(calls) == 3
    assert json.loads((tmp_path / "supervisor.json").read_text())["status"] == "failed"
    assert json.loads((tmp_path / "status.json").read_text())["status"] == "failed"
