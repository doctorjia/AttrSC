"""P4 causality/transaction tests. Only the expensive neural backend is a fixture."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.lmarena_stream.adapters import make_policy
from benchmarks.lmarena_stream.adapters.mvr import MVRCacheOnline
from benchmarks.lmarena_stream.adapters.mvr_native import FitResult
from benchmarks.lmarena_stream.adapters.mvr_replay import AcquiredPair, PairReservoir, TrainingOptions
from benchmarks.lmarena_stream.contracts import Cost, CurrentQuery, Feedback, Observation, Update, UpdateFailure
from benchmarks.lmarena_stream.engine import EvaluationFailure, OnlineEngine, PrivateExample
from benchmarks.lmarena_stream.scoring import CosineAnswerScorer, GenerationEstimator


class Backend:
    provenance = {"kind": "test fixture"}

    def __init__(self):
        self.encodes, self.fits, self.lookups = [], [], []
        self.fail_rebuild = False

    def fresh(self, seed):
        return SimpleNamespace(version=0, weight=seed)

    def measure(self, category, fn):
        return fn(), Cost(category, calls=1, seconds=.01, gpu_seconds=.005)

    def encode(self, model, prompt):
        self.encodes.append((model.version, prompt))
        if self.fail_rebuild and model.version:
            raise RuntimeError("injected reencoding failure")
        return np.array([[model.version, 1]], dtype=np.float32), np.array([1., 0.], dtype=np.float32)

    def score(self, a, b):
        assert a[0][0, 0] == b[0][0, 0], "mixed model versions"
        return .7 + .01 * float(a[0][0, 0])

    def new_index(self):
        return {}

    def add_index(self, index, key, representation):
        index[key] = representation

    def candidates(self, index, representation, k):
        assert all(np.array_equal(value[0], representation[0]) for value in index.values())
        self.lookups.append((int(representation[0][0, 0]), tuple(sorted(index))))
        return sorted(index)[:k]

    def train(self, model, train, monitor, options, seed):
        self.fits.append((train, monitor, seed))
        if not train or not monitor:
            return FitResult(None, "insufficient_data")
        weight = model.weight + sum(1 if p.equivalent else -1 for p in train)
        return FitResult(SimpleNamespace(version=model.version + 1, weight=weight), "epoch_cap",
                         steps=2, epochs=1, initial_monitor_loss=1., final_monitor_loss=.9,
                         actor_changed=True, calibrator_changed=True)

    def memory(self, model, index):
        return dict(model_bytes=8, token_memo_bytes=0, index_bytes=len(index) * 8, peak_vram_bytes=32)


def adapter(**kwargs):
    options = kwargs.pop("training", TrainingOptions(first_update_real_pairs=5, subsequent_update_new_pairs=3))
    result = MVRCacheOnline(backend_factory=Backend, training=options, min_real_observations=100, **kwargs)
    return result


def execute(policy, records, scorer=None):
    def encode(text):
        vector = np.zeros(64)
        vector[int(text)] = 1
        return vector
    engine = OnlineEngine(records, scorer=scorer or CosineAnswerScorer(encode, dimensions=64, model="fixture"),
                          estimator=GenerationEstimator(lambda _: 2, lambda _: 3, model="fixture", tokenizer="fixture"),
                          collect_events=True)
    return engine.run(lambda: policy, seed=42)


def examples(count=10):
    return [PrivateExample(i, f"prompt {i}", str(i)) for i in range(count)]


def step(policy, position, equivalent=False):
    query = CurrentQuery(position, position, f"prompt {position}")
    decision = policy.decide(query).action
    feedback = None if decision.kind == "hit" else Feedback(
        "miss", str(position), Observation(decision.candidate, equivalent) if decision.candidate else None)
    return policy.update(Update(query, decision, feedback))


def test_reservoir_only_explicit_labels_bounded_deduplicated_and_fixed_split():
    reservoirs = [PairReservoir(7, 42), PairReservoir(7, 42)]
    for reservoir in reservoirs:
        for i in range(1, 101):
            pair = AcquiredPair(i, 0, str(i), "0", i % 2 == 0, i)
            assert reservoir.add(pair)
            assert not reservoir.add(replace(pair, query_id=0, candidate_id=i))
        assert len(reservoir.items) == 7 and len(reservoir.seen) == 100
        train, monitor = reservoir.split()
        assert set(p.key for p in train).isdisjoint(p.key for p in monitor)
        assert all(not p.monitor for p in train) and all(p.monitor for p in monitor)
    assert reservoirs[0].items == reservoirs[1].items
    with pytest.raises(ValueError, match="contradictory"):
        reservoirs[0].add(AcquiredPair(1, 0, "1", "0", True, 101))
    with pytest.raises(ValueError, match="explicit boolean"):
        reservoirs[0].add(AcquiredPair(999, 0, "", "", None, 101))


def test_model_updates_reencode_every_cache_entry_and_only_rescore_acquired_labels():
    policy = adapter()
    result = execute(policy, examples())
    assert result.summary["misses"] == 10 and result.summary["requests"] == 10
    assert result.summary["entry_admissions"] == 10
    assert policy._state.model_version == policy._state.index_version == 2
    assert [a["position"] for a in policy.training_audit] == [5, 8]
    assert policy.reencoded_entries == 6 + 9
    assert policy.rescored_observations == 5 + 8
    assert policy.real_observations == 9 == len(policy.replay.seen)
    metadata = policy._state.entries[0].metadata
    assert len(metadata.observations) == 11
    assert [o[1] for o in metadata.observations] == [False, True] + [False] * 9
    assert all(score == .72 for score, _ in metadata.observations[2:])
    assert policy.backend.lookups[5][0] == 0 and policy.backend.lookups[6][0] == 1
    assert policy.backend.lookups[8][0] == 1 and policy.backend.lookups[9][0] == 2
    assert result.events[5].report.memory.model_bytes > 0
    assert result.summary["training_steps"] == 4
    assert result.summary["training_seconds"] > 0 and result.summary["reindex_seconds"] > 0
    assert result.summary["gpu_seconds"] > 0
    for audit, (train, monitor, _) in zip(policy.training_audit, policy.backend.fits):
        assert audit["max_acquired_position"] <= audit["position"]
        assert all(p.acquired_position <= audit["position"] for p in (*train, *monitor))
        assert set(audit["train_pair_ids"][0]).issubset(range(audit["position"] + 1))


def test_future_gold_and_prompts_cannot_change_training_decisions_or_cache_prefix():
    traces = []
    for future in (PrivateExample(99, "secret future A", "0"), PrivateExample(99, "secret future B", "1")):
        policy = adapter()
        prefix = []
        original = policy.update
        def update(event):
            report = original(event)
            if event.query.position < 9:
                prefix.append((asdict(event), policy._state.model.version, policy._state.model.weight,
                               list(policy.replay.seen.items())))
            return report
        policy.update = update
        execute(policy, [*examples(9), future])
        traces.append((prefix, policy.training_audit[:2], policy.backend.fits[:2]))
    assert traces[0] == traces[1]


def test_generator_is_not_prefetched_and_scoring_precedes_training():
    policy = adapter()
    original_train = Backend.train
    scored = []
    class Scorer:
        def score(self, a, b):
            from benchmarks.lmarena_stream.scoring import Score
            scored.append(b)
            return Score(a == b, float(a == b))
    def records():
        for example in examples(7):
            assert policy._position == example.query_id
            yield example
    def train(model, pairs, monitor, options, seed):
        assert "5" in scored
        assert max(p.acquired_position for p in (*pairs, *monitor)) == 5
        assert all("prompt 6" != text for _, text in policy.backend.encodes)
        return original_train(policy.backend, model, pairs, monitor, options, seed)
    initialize = policy.initialize
    def init(seed):
        report = initialize(seed)
        policy.backend.train = train
        return report
    policy.initialize = init
    execute(policy, records(), Scorer())


def test_unverified_hit_does_not_supply_training_label_even_if_private_answer_changes():
    traces = []
    for answer in ("0", "1"):
        policy = adapter()
        initialize = policy.initialize
        def init(seed):
            report = initialize(seed)
            policy._state.gate.exploit = lambda *_: True
            return report
        policy.initialize = init
        result = execute(policy, [PrivateExample(0, "first", "0"), PrivateExample(1, "second", answer)])
        assert result.events[1].kind == "hit" and result.events[1].feedback_reason is None
        assert result.events[1].real_observations == 0 and policy.real_observations == 0
        assert not policy.backend.fits and len(policy.replay.seen) == 0
        traces.append((policy.size, policy._state.model.weight, policy.backend.encodes))
    assert traces[0] == traces[1]


def test_positive_feedback_is_trainable_without_cache_admission():
    policy = adapter()
    policy.initialize(42)
    step(policy, 0)
    for position in range(1, 6):
        report = step(policy, position, equivalent=True)
        assert report.admissions == report.synthetic_anchors == 0
    assert policy.size == 1 and policy.real_observations == 5
    assert all(p.equivalent for p in policy.replay.items)
    assert policy._state.model_version == 1 and policy.rescored_observations == 5
    assert len(policy._state.entries[0].metadata.observations) == 7


def test_invalid_or_duplicate_feedback_rejected_before_learning():
    policy = adapter()
    policy.initialize(42)
    step(policy, 0)
    query = CurrentQuery(1, 1, "prompt 1")
    decision = policy.decide(query).action
    invalid = Update(query, decision, Feedback("miss", "1", Observation(replace(decision.candidate, entry_id="other"), False)))
    with pytest.raises(UpdateFailure, match="exactly"):
        policy.update(invalid)
    assert not policy.replay.seen
    valid = Update(query, decision, Feedback("miss", "1", Observation(decision.candidate, False)))
    policy.update(valid)
    with pytest.raises(RuntimeError, match="stale"):
        policy.update(valid)
    assert len(policy.replay.seen) == 1


def test_empty_monitor_never_borrows_future_or_external_validation():
    policy = adapter(training=TrainingOptions(first_update_real_pairs=1, subsequent_update_new_pairs=1))
    result = execute(policy, examples(3))
    assert policy._state.model_version == 0
    assert [a["stop_reason"] for a in policy.training_audit] == ["insufficient_data"] * 2
    assert result.summary["training_stop_reasons"]["insufficient_data"] == 2
    assert result.summary["training_steps"] == 0


def test_reencoding_failure_keeps_published_model_and_index_consistent():
    policy = adapter()
    policy.initialize(42)
    for i in range(5):
        step(policy, i)
    old = policy._state
    policy.backend.fail_rebuild = True
    with pytest.raises(RuntimeError, match="reencoding failure"):
        step(policy, 5)
    assert policy._state is old
    assert old.model_version == old.index_version == old.model.version == 0
    assert all(value[0][0, 0] == 0 for value in old.index.values())
    assert len(old.entries[0].metadata.observations) == 7
    assert policy.training_audit[-1]["published"] is False


@pytest.mark.parametrize("minimum", [0, 1, 2, 4, 8, 16])
def test_observation_gate_has_no_hidden_six_observation_requirement(minimum):
    policy = MVRCacheOnline(backend_factory=Backend, min_real_observations=minimum,
                            training=TrainingOptions(first_update_real_pairs=100))
    policy.initialize(42)
    step(policy, 0)
    metadata = policy._state.entries[0].metadata
    metadata.observations += [(.5, False)] * minimum
    assert policy._state.gate.eligible(metadata)
    if minimum:
        metadata.observations.pop()
        assert not policy._state.gate.eligible(metadata)


def test_factory_and_protocol_training_defaults():
    policy = make_policy("mvr_cache_online", {}, backend_factory=Backend)
    assert policy.options == TrainingOptions()
    assert policy.options.first_update_real_pairs == 64
    assert policy.options.subsequent_update_new_pairs == 256
    assert policy.options.replay_capacity_pairs == 10000
    for config in ({"precision": "fp16"}, {"external_validation": True}, {"batch_size": 0}):
        with pytest.raises(ValueError):
            TrainingOptions.from_protocol(config)


def test_version_mismatch_fails_instead_of_serving_stale_index():
    policy = adapter()
    policy.initialize(42)
    policy._state = replace(policy._state, index_version=99)
    with pytest.raises(RuntimeError, match="version mismatch"):
        policy.decide(CurrentQuery(0, 0, "first"))


def test_failed_rebuild_keeps_training_cost_and_current_cold_miss_in_failed_summary():
    policy = adapter()
    initialize = policy.initialize
    def init(seed):
        report = initialize(seed)
        policy.backend.fail_rebuild = True
        return report
    policy.initialize = init
    with pytest.raises(EvaluationFailure) as error:
        execute(policy, examples(8))
    summary = error.value.summary
    assert summary["status"] == "failed" and summary["requests"] == summary["misses"] == 6
    assert summary["training_steps"] == 2 and summary["training_seconds"] == .01
    assert summary["entry_admissions"] == 6
    assert policy._state.model_version == policy._state.index_version == 0


def test_failed_training_operation_reports_partial_measured_optimizer_work():
    from benchmarks.lmarena_stream.adapters.mvr_native import MeasuredWorkFailure
    policy = adapter()
    initialize = policy.initialize
    def init(seed):
        report = initialize(seed)
        def train(*args):
            raise MeasuredWorkFailure(Cost("training", seconds=2., gpu_seconds=1., optimizer_steps=3),
                                      RuntimeError("injected optimizer failure"))
        policy.backend.train = train
        return report
    policy.initialize = init
    with pytest.raises(EvaluationFailure) as error:
        execute(policy, examples())
    assert error.value.summary["training_steps"] == 3
    assert error.value.summary["training_seconds"] == 2.
    assert policy._state.model_version == policy._state.index_version == 0


def test_model_publication_refits_eligible_gates_without_gaining_observations():
    policy = MVRCacheOnline(backend_factory=Backend, min_real_observations=0,
                            training=TrainingOptions(first_update_real_pairs=5))
    policy.initialize(42)
    policy._state.gate.exploit = lambda *_: False
    for i in range(5):
        step(policy, i)
    prior_gate = policy._state.gate
    prior_fits = prior_gate.fit_calls
    report = step(policy, 5)
    gate = policy._state.gate
    assert gate is not prior_gate
    # Current candidate fit + admission fit + six rebuilt entries fitted.
    assert gate.fit_calls == prior_fits + 8
    assert policy.real_observations == 5 and report.synthetic_anchors == 2
    assert sum(len(e.metadata.observations) - 2 for e in policy._state.entries.values()) == 5
    assert all(gate.fitted_counts[k] == len(e.metadata.observations) for k, e in policy._state.entries.items())


def test_numerical_training_failure_is_charged_and_keeps_old_version():
    policy = adapter()
    initialize = policy.initialize
    def init(seed):
        report = initialize(seed)
        policy.backend.train = lambda *args: FitResult(None, "numerical_failure", steps=2)
        return report
    policy.initialize = init
    result = execute(policy, examples(6))
    assert result.summary["training_steps"] == 2
    assert result.summary["training_stop_reasons"]["numerical_failure"] == 1
    assert policy._state.model_version == policy._state.index_version == 0
    assert not policy.training_audit[0]["published"]
