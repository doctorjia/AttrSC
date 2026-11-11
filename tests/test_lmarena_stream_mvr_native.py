"""Opt-in native FP32/GPU tests in the pinned MVR environment; no external QA.

MVR_NATIVE_TESTS=1 /root/miniforge3/envs/mvr-cache/bin/python -m pytest -q \
    tests/test_lmarena_stream_mvr_native.py
"""

from dataclasses import replace
import os

import numpy as np
import pytest

from benchmarks.lmarena_stream.adapters.mvr_native import NativeMVR, MeasuredWorkFailure
from benchmarks.lmarena_stream.adapters.mvr_replay import AcquiredPair, TrainingOptions

pytestmark = pytest.mark.skipif(os.environ.get("MVR_NATIVE_TESTS") != "1",
                               reason="requires opt-in isolated native MVR runtime and local BGE")


@pytest.fixture(scope="module")
def backend():
    return NativeMVR(device=os.environ.get("MVR_TEST_DEVICE", "cuda:0"), token_memo_items=8)


@pytest.fixture
def pairs():
    texts = ["Explain cache eviction. Discuss the least recently used policy. Give an example.",
             "Why do stars shine? Describe fusion. Compare the Sun with a red giant.",
             "Describe answer reuse. How do cache policies learn? Explain feedback isolation.",
             "Calculate two plus three. Then multiply by five. Explain each step."]
    return tuple(AcquiredPair(i + 1, 0, texts[i % 4], texts[(i + 2) % 4], i % 2 == 0, i + 1)
                 for i in range(8))


def test_native_greedy_training_score_matches_cached_inference_score(backend, pairs):
    model = backend.fresh(42)
    td = backend._batch(model, pairs[:2])
    with backend.torch.no_grad():
        actions, _, _ = model.actor._forward(td, decode_type="greedy")
        scores = backend.reward.get_reward(td, actions).cpu().numpy()
    expected = [backend.score(backend.encode(model, p.prompt), backend.encode(model, p.candidate_prompt))
                for p in pairs[:2]]
    np.testing.assert_allclose(scores, expected, atol=1e-6)


def test_real_reinforce_bce_update_preserves_frozen_encoder_and_old_model(backend, pairs):
    model = backend.fresh(42)
    old_t = model.calibrator.t.detach().clone()
    old_actor = model.actor.decoder_start_input.detach().clone()
    old_encoder = next(backend.embedding.model.parameters()).detach().clone()
    options = TrainingOptions(batch_size=2, gradient_accumulation=2, max_optimizer_steps_per_update=1)
    result, cost = backend.measure("training", lambda: backend.train(model, pairs[:6], pairs[6:], options, 42))
    assert result.reason == "step_cap" and result.steps == cost.optimizer_steps == 1
    assert result.actor_changed and result.calibrator_changed
    assert cost.seconds > 0
    assert model.calibrator.t.equal(old_t) and model.actor.decoder_start_input.equal(old_actor)
    assert next(backend.embedding.model.parameters()).equal(old_encoder)
    assert all(not p.requires_grad and p.grad is None for p in backend.embedding.model.parameters())
    assert result.model.actor.lm is model.actor.lm is backend.embedding.model
    assert result.model.optimizer is not None and model.optimizer is None
    # The optimizer continues from the last published state, not a fresh Adam fit.
    again = backend.train(result.model, pairs[:6], pairs[6:], options, 43)
    states = again.model.optimizer["state"].values()
    assert all(float(value["step"]) == 2 for value in states)
    assert all(float(value["step"]) == 1 for value in result.model.optimizer["state"].values())


def test_native_stopping_reasons_and_numerical_failure_are_not_false_convergence(backend, pairs, monkeypatch):
    model = backend.fresh(7)
    options = TrainingOptions(batch_size=8, gradient_accumulation=1, plateau_patience_epochs=1,
                              max_epochs_per_update=3)
    monkeypatch.setattr(backend, "_monitor", lambda *args: 1.)
    result = backend.train(model, pairs[:6], pairs[6:], options, 7)
    assert result.reason == "plateau" and result.epochs == 1
    capped = backend.train(model, pairs[:6], pairs[6:], replace(options, max_epochs_per_update=1,
                                                             plateau_patience_epochs=3), 7)
    assert capped.reason == "epoch_cap"
    original = backend._bce
    def nan_bce(model, td, decode_type):
        bce, logp = original(model, td, decode_type)
        return (bce * float("nan"), logp) if decode_type == "sampling" else (bce, logp)
    monkeypatch.setattr(backend, "_bce", nan_bce)
    failed, cost = backend.measure("training", lambda: backend.train(model, pairs[:6], pairs[6:], options, 7))
    assert failed.reason == "numerical_failure" and failed.model is None and cost.seconds > 0
    assert model.version == 0


def test_native_rebuild_index_grows_without_eviction(backend):
    model = backend.fresh(42)
    representation = backend.encode(model, "Test a growing cache. Retain every previous entry.")
    index = backend.new_index()
    for key in range(140):
        backend.add_index(index, key, representation)
    assert len(index._indexed_parents) == 140 and index.max_elements > 128
    assert backend.candidates(index, representation, 10)
    assert backend.memory(model, index)["index_bytes"] > 0


def test_native_meter_preserves_cost_if_work_raises(backend):
    def fail():
        backend.completed_steps = 3
        raise RuntimeError("test failure")
    with pytest.raises(MeasuredWorkFailure) as error:
        backend.measure("training", fail)
    assert error.value.cost.optimizer_steps == 3 and error.value.cost.seconds > 0


def test_frozen_feature_memo_reuses_training_inputs_and_respects_byte_budget(backend, pairs, monkeypatch):
    backend.memo.clear()
    backend.trim_memo()
    model = backend.fresh(42)
    original, calls = backend._splitter, []
    def splitter(model):
        value = original(model)
        encode = value.encode_text
        def counted(text):
            calls.append(text)
            return encode(text)
        value.encode_text = counted
        return value
    monkeypatch.setattr(backend, "_splitter", splitter)
    backend._batch(model, pairs)
    first = len(calls)
    backend._batch(model, pairs)
    assert len(calls) == first == 4  # Repeated epochs do not rerun frozen BGE.
    old_budget = backend.memo_budget
    try:
        backend.memo_budget = 1
        backend.trim_memo()
        assert not backend.memo and backend.memo_bytes == 0
    finally:
        backend.memo_budget = old_budget


def test_native_online_checkpoint_restores_actor_optimizer_replay_and_future_index(backend, tmp_path):
    from benchmarks.lmarena_stream.adapters.mvr import MVRCacheOnline
    from benchmarks.lmarena_stream.checkpoint import CheckpointStore
    from benchmarks.lmarena_stream.engine import OnlineEngine, PrivateExample
    from benchmarks.lmarena_stream.policy_state import export_policy, restore_policy
    from benchmarks.lmarena_stream.scoring import CosineAnswerScorer, GenerationEstimator
    options = TrainingOptions(first_update_real_pairs=5, subsequent_update_new_pairs=3,
                              batch_size=2, gradient_accumulation=2, max_optimizer_steps_per_update=1)
    def policy():
        backend.memo.clear()
        return MVRCacheOnline(backend_factory=lambda: backend, training=options, min_real_observations=100)
    def make_engine():
        records = [PrivateExample(i, "Discuss caching. Explain eviction policies. Describe training feedback.", str(i)) for i in range(10)]
        def encode(text):
            vector = np.zeros(10)
            vector[int(text)] = 1.
            return vector
        return OnlineEngine(records, scorer=CosineAnswerScorer(encode, dimensions=10, model="fixture"),
                            estimator=GenerationEstimator(lambda _: 2, lambda _: 3, model="fixture", tokenizer="fixture"),
                            expected_requests=10, collect_events=True)
    full = policy()
    full_result = make_engine().run(lambda: full, seed=42)
    partial = policy()
    store = CheckpointStore(tmp_path, {"method": "mvr", "seed": 42}, reserve_bytes=0)
    def checkpoint(p, state):
        store.save({"engine": state, "policy": export_policy(p), "event_bytes": 0})
    prefix = make_engine().run(lambda: partial, seed=42, checkpoint=checkpoint,
                               stop_requested=lambda: partial._position == 6)
    assert partial._state.model_version == 1
    saved = store.load()
    resumed = policy()
    suffix = make_engine().run(lambda: resumed, seed=42, resume_state=saved["engine"],
                               restore_policy=lambda p: restore_policy(p, saved["policy"]))
    assert resumed.training_audit == full.training_audit
    assert resumed._state.model_version == full._state.model_version == 2
    for key, value in full._state.model.actor.state_dict().items():
        assert resumed._state.model.actor.state_dict()[key].equal(value), key
    assert resumed.replay.seen == full.replay.seen
    assert [(e.kind, e.candidate_entry_id) for e in prefix.events + suffix.events] == [
        (e.kind, e.candidate_entry_id) for e in full_result.events]
    assert suffix.summary["training_steps"] == full_result.summary["training_steps"]
