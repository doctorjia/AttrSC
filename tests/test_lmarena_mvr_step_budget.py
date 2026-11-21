"""CPU fixtures for neural-only MVR caps and durable physical-work accounting."""

from collections import OrderedDict
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.lmarena_paper.step_budget import StepBudget
from benchmarks.lmarena_stream.adapters.mvr import MVRCacheOnline
from benchmarks.lmarena_stream.adapters.mvr_native import FitResult, MeasuredWorkFailure
from benchmarks.lmarena_stream.adapters.mvr_replay import TrainingOptions
from benchmarks.lmarena_stream.checkpoint import CheckpointStore
from benchmarks.lmarena_stream.contracts import Cost, CurrentQuery, Feedback, Observation, Update, UpdateFailure
from benchmarks.lmarena_stream.policy_state import export_policy, restore_policy


class Module:
    def __init__(self, seed):
        self.weight = np.array([seed], dtype=np.float32)

    def state_dict(self):
        return {"weight": self.weight.copy()}

    def load_state_dict(self, state, strict=True):
        assert set(state) == {"weight"}
        self.weight = state["weight"].copy()
        return SimpleNamespace(unexpected_keys=[], missing_keys=[])


class Backend:
    provenance = {"kind": "CPU budget fixture; no GPU or model service"}

    def __init__(self, work=128):
        self.work, self.limits = work, []
        self.memo = OrderedDict()
        self.failure = None
        self.fail_rebuild = False

    def fresh(self, seed):
        return SimpleNamespace(version=0, actor=Module(seed), calibrator=Module(seed), optimizer={"steps": 0})

    def measure(self, category, fn):
        return fn(), Cost(category, calls=1, seconds=.01)

    def encode(self, model, prompt):
        if self.fail_rebuild and model.version:
            raise RuntimeError("injected reindex failure")
        return np.array([[model.version, 1]], dtype=np.float32), np.array([1., 0.], dtype=np.float32)

    def score(self, left, right):
        assert left[0][0, 0] == right[0][0, 0]
        return .7

    def new_index(self):
        return {}

    def add_index(self, index, key, representation):
        index[key] = representation

    def candidates(self, index, representation, count):
        return sorted(index)[:count]

    def train(self, model, train, monitor, options, seed):
        self.limits.append(options.max_optimizer_steps_per_update)
        if self.failure is not None:
            raise self.failure
        if not train or not monitor:
            return FitResult(None, "insufficient_data")
        steps = min(self.work, options.max_optimizer_steps_per_update)
        model = deepcopy(model)
        model.version += 1
        model.actor.weight += steps
        model.calibrator.weight += steps
        model.optimizer["steps"] += steps
        return FitResult(model, "step_cap" if steps == options.max_optimizer_steps_per_update else "plateau",
                         steps=steps, epochs=1, actor_changed=True, calibrator_changed=True)

    def memory(self, model, index):
        return {"model_bytes": 8, "token_memo_bytes": 0, "index_bytes": len(index) * 8, "peak_vram_bytes": 0}


def policy(*, total=4096, update=128, work=128, minimum=1000, ledger=None):
    result = MVRCacheOnline(
        backend_factory=lambda: Backend(work), capacity=3, min_real_observations=minimum,
        training=TrainingOptions(first_update_real_pairs=5, subsequent_update_new_pairs=1,
                                 max_optimizer_steps_per_update=update,
                                 max_optimizer_steps_per_trajectory=total))
    result.optimizer_step_budget = ledger
    result.initialize(42)
    return result


def step(current, position):
    query = CurrentQuery(position, position, f"prompt {position}")
    decision = current.decide(query).action
    assert decision.kind == "miss"
    feedback = Feedback("miss", f"answer {position}",
                        Observation(decision.candidate, False) if decision.candidate else None)
    return current.update(Update(query, decision, feedback))


def ledger(path, limit):
    return StepBudget(path, {"method": "mvr_cache_online", "fixture": "neural-only"}, limit)


def test_128_update_4096_trajectory_stops_training_but_completes_feedback_and_cache(tmp_path):
    budget = ledger(tmp_path / "budget.json", 4096)
    current = policy(ledger=budget)
    reports = [step(current, i) for i in range(45)]
    assert current.backend.limits == [128] * 32
    assert current.optimizer_steps_total == budget.charged_steps == 4096
    assert current.optimizer_steps_remaining == 0
    assert current._position == 45 and current.real_observations == 44
    assert current.size == 3 and current.evictions == 42
    assert max(current._state.entries) == 44
    assert current._state.model_version == current._state.index_version == 32
    assert all(row["published"] for row in current.training_audit)
    assert all("trajectory_step_cap" in r.training_stop_reasons for r in reports[37:])
    assert not any(c.category == "training" for r in reports[37:] for c in r.costs)


def test_remaining_allowance_and_actual_steps_not_full_update_reservation(tmp_path):
    current = policy(total=3, update=2, work=2, ledger=ledger(tmp_path / "remainder.json", 3))
    for i in range(12):
        step(current, i)
    assert current.backend.limits == [2, 1]
    assert [a["optimizer_steps"] for a in current.training_audit] == [2, 1]
    assert current._state.model.optimizer["steps"] == current.optimizer_steps_total == 3

    early = policy(total=3, update=2, work=1, ledger=ledger(tmp_path / "early.json", 3))
    for i in range(12):
        step(early, i)
    assert early.backend.limits == [2, 2, 1]
    assert [a["optimizer_steps"] for a in early.training_audit] == [1, 1, 1]
    assert early.optimizer_step_budget.charged_steps == early.optimizer_steps_total == 3


def test_bayesian_fitting_continues_without_spending_neural_budget(tmp_path):
    current = policy(total=1, update=1, work=1, minimum=0, ledger=ledger(tmp_path / "gate.json", 1))
    current._state.gate.exploit = lambda *_: False
    for i in range(6):
        step(current, i)
    before = current._state.gate.fit_calls
    report = step(current, 6)
    assert current._state.gate.fit_calls > before
    assert any(c.category == "training" and c.optimizer_steps > 0 for c in report.costs)
    assert current.optimizer_steps_total == current.optimizer_step_budget.charged_steps == 1
    assert current._state.model_version == current._state.index_version == 1
    assert current.real_observations == 6 and max(current._state.entries) == 6


def test_checkpoint_restores_total_and_matches_uninterrupted_remainder(tmp_path):
    full = policy(total=3, update=2, work=2)
    for i in range(12):
        step(full, i)
    partial = policy(total=3, update=2, work=2)
    for i in range(6):
        step(partial, i)
    store = CheckpointStore(tmp_path / "checkpoint", {"fixture": "mvr-budget"}, reserve_bytes=0)
    store.save({"engine": {"cursor": partial._position}, "policy": export_policy(partial)})
    resumed = policy(total=3, update=2, work=2)
    restore_policy(resumed, store.load()["policy"])
    assert resumed.optimizer_steps_total == 2 and resumed.optimizer_steps_remaining == 1
    for i in range(6, 12):
        step(resumed, i)
    assert resumed.backend.limits == [1]
    assert resumed.training_audit == full.training_audit
    assert resumed.optimizer_steps_total == full.optimizer_steps_total == 3
    assert resumed._state.model_version == resumed._state.index_version == full._state.model_version
    np.testing.assert_array_equal(resumed._state.model.actor.weight, full._state.model.actor.weight)
    assert resumed.replay.seen == full.replay.seen and resumed.evictions == full.evictions


def test_model_rollback_cannot_refund_already_spent_physical_steps(tmp_path):
    path = tmp_path / "physical.json"
    current = policy(total=3, update=2, work=2, ledger=ledger(path, 3))
    for i in range(5):
        step(current, i)
    old_snapshot = deepcopy(export_policy(current))
    step(current, 5)
    assert current.optimizer_steps_total == 2
    resumed = policy(total=3, update=2, work=2, ledger=ledger(path, 3))
    restore_policy(resumed, old_snapshot)
    assert resumed.optimizer_steps_total == 0 and resumed.optimizer_steps_remaining == 1
    for i in range(5, 12):
        step(resumed, i)
    assert resumed.backend.limits == [1]
    assert resumed.optimizer_steps_total == 1
    assert resumed.optimizer_step_budget.charged_steps == 3


@pytest.mark.parametrize("failure", ["known_training", "unknown_training", "reindex"])
def test_failed_work_keeps_reservations_and_atomic_model_index_publication(tmp_path, failure):
    path = tmp_path / "failure.json"
    budget = ledger(path, 3)
    current = policy(total=3, update=2, work=1, ledger=budget)
    for i in range(5):
        step(current, i)
    if failure == "known_training":
        current.backend.failure = MeasuredWorkFailure(Cost("training", optimizer_steps=1), RuntimeError("known work"))
    elif failure == "unknown_training":
        current.backend.failure = RuntimeError("unknown work")
    else:
        current.backend.fail_rebuild = True
    with pytest.raises(UpdateFailure):
        step(current, 5)
    assert current._state.model_version == current._state.index_version == 0
    if failure == "unknown_training":
        assert current.optimizer_steps_total == 0 and budget.charged_steps == 2
        assert ledger(path, 3).remaining == 1
    else:
        assert current.optimizer_steps_total == budget.charged_steps == 1
        assert budget.remaining == 2


def test_capped_checkpoint_rejects_changed_limits_and_legacy_unlimited_restores_audit_total():
    current = policy(total=3, update=2, work=2)
    for i in range(6):
        step(current, i)
    saved = export_policy(current)
    for changed in (policy(total=4, update=2), policy(total=3, update=3)):
        with pytest.raises(ValueError, match="step budget differs"):
            restore_policy(changed, saved)
    historical = policy(total=None, update=2000, work=2)
    for i in range(6):
        step(historical, i)
    saved = export_policy(historical)
    saved.pop("training_step_limits")
    saved["counters"].pop("optimizer_steps_total")
    resumed = policy(total=None, update=2000, work=2)
    restore_policy(resumed, saved)
    assert resumed.optimizer_steps_total == 2 and resumed.optimizer_steps_remaining is None
    with pytest.raises(ValueError, match="step budget differs"):
        restore_policy(policy(), saved)


@pytest.mark.parametrize("invalid", [-1, True, 1.5, "4096"])
def test_optional_trajectory_limit_validation_and_unchanged_defaults(invalid):
    assert TrainingOptions().max_optimizer_steps_per_update == 2000
    assert TrainingOptions().max_optimizer_steps_per_trajectory is None
    with pytest.raises(ValueError, match="max_optimizer_steps_per_trajectory"):
        TrainingOptions.from_protocol({"max_optimizer_steps_per_trajectory": invalid})


def test_zero_trajectory_allowance_keeps_serving_without_neural_training():
    current = policy(total=0)
    for i in range(12):
        step(current, i)
    assert current._position == 12 and current.real_observations == 11
    assert current.backend.limits == [] and current.optimizer_steps_total == 0
