"""P3 adapters exercise real cache implementations with deterministic external services."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest

from attrsc.decompose.schema import Decomposition
from benchmarks.lmarena_stream.adapters import METHODS, make_policy
from benchmarks.lmarena_stream.adapters.vcache import OnlineBayesian
from benchmarks.lmarena_stream.contracts import CurrentQuery, Decision, Feedback, Observation, Update
from benchmarks.lmarena_stream.engine import OnlineEngine, PrivateExample
from benchmarks.lmarena_stream.protocol import load_protocol
from benchmarks.lmarena_stream.scoring import CosineAnswerScorer, GenerationEstimator


PROTOCOL = load_protocol(Path(__file__).resolve().parents[1] / "configs/attrsc_lmarena_streaming_v2.json")


class Encoder:
    def encode(self, text):
        if text == "beta":
            return np.array([0.0, 1.0], dtype=np.float32)
        if text == "alpha":
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([1.0, (sum(text.encode()) % 20) / 25], dtype=np.float32)


class LLM:
    """Synthetic usage, for test fixtures only; content depends only on the supplied prompt."""
    def __init__(self, verdict="YES"):
        self.prompts = []
        self.verdict = verdict

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if prompt.startswith("Infer the common prompt structure"):
            text = "print(True)"
        elif prompt.startswith("Infer the common mapping"):
            answer = prompt.split("GROUND-TRUTH RESPONSE:\n", 1)[1].split("\n\n===", 1)[0].strip()
            text = f"print({answer!r})"
        elif prompt.startswith("Validate every comparison"):
            text = json.dumps({"valid": [1] * prompt.count("PROGRAM OUTPUT:\n"), "reason": "fixture"})
        else:
            text = self.verdict
        return SimpleNamespace(text=text, usage={"prompt_tokens": 7, "completion_tokens": 3})


def policy(method, **overrides):
    params = {**PROTOCOL["methods"][method]["parameters"], **overrides}
    return make_policy(method, params, encoder=Encoder(), llm=LLM(),
                       decomposer=lambda text: Decomposition(raw_query=text))


def run(adapter, answers=("alpha",) * 9, *, prompts=None):
    records = [PrivateExample(i, prompts[i] if prompts else f"question {i}", answer)
               for i, answer in enumerate(answers)]
    scorer = CosineAnswerScorer(Encoder().encode, dimensions=2, model="test")
    estimator = GenerationEstimator(lambda _: 10, lambda _: 5, model="test", tokenizer="test")
    engine = OnlineEngine(records, scorer=scorer, estimator=estimator, collect_events=True)
    try:
        return engine.run(lambda: adapter, seed=42)
    finally:
        adapter.close()


@pytest.mark.parametrize("method", METHODS)
def test_all_six_run_from_empty_cache_and_only_update_after_score(method):
    adapter = policy(method)
    trace = []
    original_update = adapter.update

    def update(event):
        trace.append((event.query.position, adapter.size, asdict(event)))
        return original_update(event)

    adapter.update = update
    result = run(adapter)
    assert result.summary["status"] == "complete" and result.summary["requests"] == 9
    assert result.events[0].kind == "miss" and trace[0][1] == 0
    assert result.events[0].report.admissions == 1
    assert adapter.size > 0
    for event in result.events:
        if event.kind == "hit":
            assert trace[event.position][2]["feedback"] is None
    assert adapter.diagnostics()["eviction"] == "none"


@pytest.mark.parametrize("method", METHODS)
def test_future_gold_and_prompts_do_not_change_adapter_prefix(method):
    traces = []
    for final in ("alpha", "beta"):
        adapter = policy(method)
        trace = []
        original = adapter.update

        def update(event):
            trace.append(asdict(event))
            return original(event)

        adapter.update = update
        run(adapter, ("alpha",) * 5 + (final,), prompts=[f"question {i}" for i in range(5)] + [f"future {final}"])
        traces.append(trace[:5])
    assert traces[0] == traces[1]


def test_cortex_judge_tokens_do_not_grant_gold_feedback_on_hit():
    adapter = policy("cortex")
    result = run(adapter, ("alpha", "beta"))
    assert result.summary["semantic_judge_calls"] == 1
    assert result.summary["gold_access_verification_calls"] == 0
    assert result.summary["actual_extra_llm_tokens"] == 10
    assert result.events[1].kind == "hit" and result.events[1].feedback_reason is None
    assert result.summary["wrong_hits"] == 1 and result.summary["net_correct_hit_token_savings"] == -10


def test_cortex_rejection_remains_a_miss_and_its_tokens_are_charged():
    params = PROTOCOL["methods"]["cortex"]["parameters"]
    adapter = make_policy("cortex", params, encoder=Encoder(), llm=LLM("NO"))
    result = run(adapter, ("alpha", "beta"))
    assert result.summary["misses"] == 2 and adapter.size == 2
    assert result.summary["actual_extra_llm_tokens"] == 10


def test_krites_static_prefix_freezes_and_grey_promotion_is_not_a_hit():
    class GreyEncoder(Encoder):
        def encode(self, text):
            return np.array([1.0, 0.0]) if text == "question 0" else np.array([0.9, np.sqrt(0.19)])

    params = {**PROTOCOL["methods"]["krites"]["parameters"], "static_prefix_requests": 1,
              "cosine_threshold": 0.95, "grey_zone_width": 0.1}
    adapter = make_policy("krites", params, encoder=GreyEncoder(), llm=LLM())
    result = run(adapter, ("alpha", "alpha", "alpha"))
    assert [event.kind for event in result.events] == ["miss", "miss", "hit"]
    assert result.events[1].report.admissions == 2  # native MISS insert + append-style promotion
    assert any(cost.category == "judge" for cost in result.events[1].costs)
    assert len(adapter.cache._static) == 1 and len(adapter.cache._dynamic) == 2
    assert adapter.cache.promotions == 1 and result.summary["verification_calls"] == 1


def test_gencache_constructs_from_observed_examples_and_scores_program_text():
    adapter = policy("gencache")
    result = run(adapter, ("alpha",) * 4 + ("beta",))
    assert [event.kind for event in result.events] == ["miss"] * 4 + ["hit"]
    assert adapter.cache.n_programs == 1
    assert result.summary["costs"]["construction"]["calls"] == 3
    assert result.summary["actual_extra_llm_tokens"] == 30
    assert result.summary["wrong_hits"] == 1 and result.summary["net_correct_hit_token_savings"] == -30
    assert all("question 4" not in text and "beta" not in text for text in adapter.codegen.backend.prompts)


def test_default_vcache_gets_four_real_observations_from_distinct_queries_then_can_exploit():
    adapter = policy("vcache")
    adapter.initialize(42)
    adapter.gate.rng = SimpleNamespace(uniform=lambda a, b: 1.0)
    for i in range(5):
        query = CurrentQuery(i, i, f"different request {i}")
        decision = adapter.decide(query).action
        assert decision.kind == "miss" and adapter.gate.fit_calls == 0
        observation = Observation(decision.candidate, True) if decision.candidate else None
        report = adapter.update(Update(query, decision, Feedback("miss", "alpha", observation)))
        assert report.admissions == int(i == 0)
    assert adapter.real_observations == 4 and adapter.size == 1 and adapter.gate.fit_calls == 1
    metadata = adapter.cache.get_metadata(0)
    assert len(metadata.observations) == 6
    before = deepcopy(metadata.__dict__)
    decision = adapter.decide(CurrentQuery(5, 5, "another different request")).action
    assert decision.kind == "hit"
    assert metadata.__dict__ == before  # no fitting/model mutation during lookup
    assert adapter.gate.fit_calls == 1


def test_vcache_negative_feedback_inserts_positive_feedback_does_not():
    adapter = policy("vcache", min_real_observations=16)
    result = run(adapter, ("alpha", "alpha", "beta"))
    assert [event.report.admissions for event in result.events] == [1, 0, 1]
    assert result.summary["real_observations"] == 2
    assert result.summary["synthetic_anchors"] == 4 and adapter.size == 2
    assert adapter.cache.get_metadata(0).observations[-2:][0][1] == 1
    assert adapter.cache.get_metadata(0).observations[-1][1] == 0
    assert all(metadata.id_set == -1 for metadata in adapter.cache.get_all_embedding_metadata_objects())


@pytest.mark.parametrize("minimum", [0, 1, 2, 4, 8, 16])
def test_observation_parameter_changes_real_fitting_gate_without_hidden_six(minimum):
    from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage.embedding_metadata_obj import EmbeddingMetadataObj
    gate = OnlineBayesian(delta=0.02, min_real_observations=minimum, seed=42)
    metadata = EmbeddingMetadataObj(0, "alpha")
    fits = []

    def estimate(similarities, labels):
        fits.append(len(labels))
        return 0.5, 1.0, 0.035

    gate.native._estimate_parameters = estimate
    for count in range(minimum + 1):
        costs, _ = gate.fit(metadata)
        assert bool(costs) == (count >= minimum)
        if count < minimum:
            assert not gate.exploit(1.0, metadata)  # no cosine fallback, even at cosine=1
            gate.native.add_observation_to_metadata(0.95, True, metadata)
    assert fits == [minimum + 2]
    assert len(metadata.observations) == minimum + 2
    assert gate.native.variance_map[2] == gate.native.variance_map[6]


def test_default_bayesian_decisions_match_upstream_after_six_observations():
    from vcache.vcache_policy.strategies.verified import _Algorithm, _Action
    from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage.embedding_metadata_obj import EmbeddingMetadataObj
    original_rng = random.getstate()
    try:
        for seed in (1, 42, 73):
            metadata = EmbeddingMetadataObj(0, "alpha")
            metadata.observations += [(0.7, 0), (0.85, 1), (0.9, 1), (0.95, 1)]
            native = _Algorithm(0.02)
            gate = OnlineBayesian(delta=0.02, min_real_observations=4, seed=seed)
            gate.fit(metadata)
            for similarity in (0.7, 0.85, 0.9, 0.99):
                random.seed(seed)
                expected = native.select_action(similarity, deepcopy(metadata)) == _Action.EXPLOIT
                gate.rng.seed(seed)
                assert gate.exploit(similarity, metadata) is expected
    finally:
        random.setstate(original_rng)


def test_vcache_fits_are_charged_and_unverified_hits_add_no_observation():
    adapter = policy("vcache", min_real_observations=0)
    result = run(adapter, ("alpha",) * 8)
    assert result.summary["training_updates"] == adapter.gate.fit_calls
    assert result.summary["training_steps"] == adapter.gate.fit_iterations
    assert result.summary["training_seconds"] > 0
    assert adapter.real_observations == sum(event.kind == "miss" for event in result.events) - 1


@pytest.mark.parametrize("method", METHODS)
def test_adapters_reject_duplicate_update_and_future_decide(method):
    adapter = policy(method)
    adapter.initialize(42)
    query = CurrentQuery(0, 0, "question")
    decision = adapter.decide(query).action
    with pytest.raises(RuntimeError):
        adapter.decide(CurrentQuery(1, 1, "future"))
    event = Update(query, decision, Feedback("miss", "alpha"))
    adapter.update(event)
    with pytest.raises(RuntimeError):
        adapter.update(event)
    with pytest.raises(RuntimeError):
        adapter.initialize(43)
    adapter.close()


def test_missing_llm_is_not_an_implicit_ablation():
    for method in ("cortex", "krites", "gencache"):
        with pytest.raises(ValueError, match="backend is required"):
            make_policy(method, PROTOCOL["methods"][method]["parameters"], encoder=Encoder())


def test_unmetered_codegen_cannot_be_swallowed_as_a_successful_no_program_run():
    from benchmarks.lmarena_stream.engine import EvaluationFailure
    class Unmetered(LLM):
        def generate(self, *args, **kwargs):
            return SimpleNamespace(text="print(True)", usage={})

    adapter = make_policy("gencache", PROTOCOL["methods"]["gencache"]["parameters"],
                          encoder=Encoder(), llm=Unmetered())
    with pytest.raises(EvaluationFailure):
        run(adapter, ("alpha",) * 4)


@pytest.mark.parametrize("method", ["attrsc", "gptcache", "cortex", "krites", "gencache"])
def test_unlimited_capacity_mapping_does_not_turn_into_zero_capacity(method):
    class OrthogonalEncoder(Encoder):
        def encode(self, text):
            if text.startswith("question "):
                return np.eye(12, dtype=np.float32)[int(text.split()[-1])]
            return np.ones(12, dtype=np.float32)

    params = dict(PROTOCOL["methods"][method]["parameters"])
    if method == "krites":
        params["static_prefix_requests"] = 0
    adapter = make_policy(method, params, encoder=OrthogonalEncoder(), llm=LLM(),
                           decomposer=lambda text: Decomposition(raw_query=text))
    result = run(adapter, ("alpha",) * 12)
    assert result.summary["misses"] == adapter.size == 12
    assert result.summary["entry_admissions"] == 12


def test_vcache_index_grows_without_eviction_or_large_initial_allocation():
    adapter = policy("vcache", min_real_observations=1000)
    adapter.initialize(42)
    assert adapter.vector_db.max_elements == 128 and adapter.vector_db.index is None
    for i in range(129):
        query = CurrentQuery(i, i, f"question {i}")
        decision = adapter.decide(query).action
        observation = Observation(decision.candidate, False) if decision.candidate else None
        report = adapter.update(Update(query, decision, Feedback("miss", f"answer {i}", observation)))
        assert report.admissions == 1
    assert adapter.size == 129 and adapter.vector_db.max_elements == 256
    assert len(adapter.cache.get_metadata(0).observations) >= 2


def test_codegen_backend_cannot_silently_change_the_frozen_model():
    backend = LLM()
    backend.model_id = "different_model"
    with pytest.raises(ValueError, match="backend model differs"):
        make_policy("gencache", PROTOCOL["methods"]["gencache"]["parameters"], encoder=Encoder(), llm=backend)


def test_failed_variance_fit_still_charges_iterations_without_reusing_stale_counts():
    from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage.embedding_metadata_obj import EmbeddingMetadataObj
    gate = OnlineBayesian(delta=0.02, min_real_observations=0, seed=42)
    metadata = EmbeddingMetadataObj(0, "alpha")

    def fail_after_optimization(*args):
        gate.native.logistic_regression.n_iter_ = np.array([7])
        return -1.0, -1.0, -1.0

    gate.native._estimate_parameters = fail_after_optimization
    costs, reasons = gate.fit(metadata)
    assert costs[0].optimizer_steps == 7 and reasons == ("numerical_failure",)
    assert not gate.exploit(1.0, metadata)
    gate.native._estimate_parameters = lambda *args: (-1.0, -1.0, -1.0)
    costs, _ = gate.fit(metadata)
    assert costs[0].optimizer_steps == 0 and gate.fit_iterations == 7
