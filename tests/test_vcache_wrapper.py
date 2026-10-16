from types import SimpleNamespace

import pytest

from baseline.vcache.vcache_wrapper import (
    VCacheWrapper,
    _LLMBackendInferenceEngine,
    _ThresholdColdStartBayesian,
    _VerifiedProbe,
)


def _unbuilt_wrapper(policy: str = "static") -> VCacheWrapper:
    wrapper = object.__new__(VCacheWrapper)
    wrapper.policy_type = policy
    wrapper.threshold = 0.85
    wrapper.hits = 0
    wrapper.misses = 0
    wrapper.inserts = 0
    wrapper._last_verified_probe = None
    wrapper._emb_engine = SimpleNamespace(set_next_embedding=lambda embedding: None)
    wrapper._encode = lambda query: [1.0, 0.0]
    return wrapper


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"capacity": -1}, "capacity"),
        ({"policy": "unknown"}, "policy"),
        ({"delta": 0.0}, "delta"),
        ({"delta": 1.0}, "delta"),
        ({"threshold": -0.1}, "threshold"),
        ({"threshold": 1.1}, "threshold"),
        ({"comparison": "semantic"}, "comparison"),
        ({"comparison": "llm"}, "judge_llm"),
        ({"minimum_observations_to_exploit": -1}, "minimum_observations"),
    ],
)
def test_constructor_validates_configuration(monkeypatch, kwargs, message):
    monkeypatch.setattr(VCacheWrapper, "_build_vcache", lambda self: None)

    with pytest.raises(ValueError, match=message):
        VCacheWrapper(**kwargs)


def test_lookup_without_answer_is_read_only(monkeypatch):
    verified = _unbuilt_wrapper("verified")
    static = _unbuilt_wrapper("static")
    monkeypatch.setattr(verified, "lookup_verified_readonly", lambda query: (query, 0.9))
    monkeypatch.setattr(static, "lookup_clean", lambda query: (query, 0.8))

    assert verified.lookup("verified query") == ("verified query", 0.9)
    assert static.lookup("static query") == ("static query", 0.8)


def test_verified_cold_start_can_exploit_without_six_observations():
    from enum import Enum

    class Action(Enum):
        EXPLORE = "explore"
        EXPLOIT = "exploit"

    delegate = SimpleNamespace(
        select_action=lambda **kwargs: Action.EXPLORE,
        add_observation_to_metadata=lambda **kwargs: None,
    )
    bayesian = _ThresholdColdStartBayesian(
        delegate,
        threshold=0.85,
        minimum_observations=0,
    )
    metadata = SimpleNamespace(observations=[(0.0, 0), (1.0, 1)])

    assert bayesian.select_action(0.91, metadata) is Action.EXPLOIT
    assert bayesian.select_action(0.80, metadata) is Action.EXPLORE
    assert bayesian.add_observation_to_metadata is delegate.add_observation_to_metadata


def test_best_match_uses_public_cache_methods():
    metadata = SimpleNamespace(response="cached answer")
    cache = SimpleNamespace(
        get_knn=lambda prompt, k: [(0.73, 42)],
        get_metadata=lambda embedding_id: metadata,
    )
    wrapper = _unbuilt_wrapper()
    wrapper._vcache = SimpleNamespace(vcache_policy=SimpleNamespace(cache=cache))

    assert wrapper.best_match("query") == ("cached answer", 0.73)


def test_verified_feedback_refreshes_metadata_before_update():
    stale_metadata = SimpleNamespace(response="old", id_set=7, observations=[])
    fresh_metadata = SimpleNamespace(response="old", id_set=7, observations=[(0.5, 1)])
    updates = []

    class Bayesian:
        @staticmethod
        def add_observation_to_metadata(similarity_score, is_correct, metadata):
            metadata.observations.append((similarity_score, int(is_correct)))

    cache = SimpleNamespace(
        get_metadata=lambda embedding_id: fresh_metadata,
        update_metadata=lambda embedding_id, embedding_metadata: updates.append(
            (embedding_id, embedding_metadata)
        ),
    )
    policy = SimpleNamespace(
        cache=cache,
        bayesian=Bayesian(),
        similarity_evaluator=SimpleNamespace(
            answers_similar=lambda **kwargs: kwargs["a"] == kwargs["b"]
        ),
    )
    wrapper = _unbuilt_wrapper("verified")
    wrapper._vcache = SimpleNamespace(vcache_policy=policy)
    wrapper._last_verified_probe = _VerifiedProbe(
        similarity=0.91,
        embedding_id=3,
        cached_response=stale_metadata.response,
        cached_id_set=stale_metadata.id_set,
    )

    wrapper.write_back_verified_feedback("query", "old")

    assert fresh_metadata.observations == [(0.5, 1), (0.91, 1)]
    assert updates == [(3, fresh_metadata)]
    assert wrapper._last_verified_probe is None


def test_llm_judge_adapter_uses_a_separate_deterministic_request():
    requests = []

    class JudgeLLM:
        @staticmethod
        def generate(prompt, *, system=None, **kwargs):
            requests.append((prompt, system, kwargs))
            return SimpleNamespace(
                text="YES",
                usage={"prompt_tokens": 17, "completion_tokens": 1},
            )

    engine = _LLMBackendInferenceEngine(JudgeLLM())

    assert engine.create("compare these answers", "judge system") == "YES"
    assert requests == [
        ("compare these answers", "judge system", {"temperature": 0.0})
    ]
    assert engine.calls == 1
    assert engine.usage == {"prompt_tokens": 17, "completion_tokens": 1}
    assert engine.last_usage == {"prompt_tokens": 17, "completion_tokens": 1}


def test_constructor_selects_upstream_llm_comparison_evaluator():
    vcache = pytest.importorskip("vcache")

    class JudgeLLM:
        @staticmethod
        def generate(prompt, *, system=None, **kwargs):
            return SimpleNamespace(text="NO", usage={})

    wrapper = VCacheWrapper(
        capacity=0,
        policy="verified",
        comparison="llm",
        judge_llm=JudgeLLM(),
    )
    try:
        evaluator = wrapper._vcache.vcache_policy.similarity_evaluator
        assert isinstance(evaluator, vcache.LLMComparisonSimilarityEvaluator)
    finally:
        wrapper.close()


def test_llm_comparison_judges_explore_feedback_with_official_prompt():
    vcache = pytest.importorskip("vcache")
    requests = []

    class JudgeLLM:
        @staticmethod
        def generate(prompt, *, system=None, **kwargs):
            requests.append((prompt, system, kwargs))
            return SimpleNamespace(
                text="YES",
                usage={"prompt_tokens": 23, "completion_tokens": 1},
            )

    judge_engine = _LLMBackendInferenceEngine(JudgeLLM())
    evaluator = vcache.LLMComparisonSimilarityEvaluator(
        inference_engine=judge_engine,
    )
    metadata = SimpleNamespace(response="cached answer", id_set=-1, observations=[])
    updates = []

    class Bayesian:
        @staticmethod
        def add_observation_to_metadata(similarity_score, is_correct, metadata):
            metadata.observations.append((similarity_score, is_correct))

    cache = SimpleNamespace(
        get_metadata=lambda embedding_id: metadata,
        update_metadata=lambda embedding_id, embedding_metadata: updates.append(
            (embedding_id, embedding_metadata)
        ),
    )
    wrapper = _unbuilt_wrapper("verified")
    wrapper._judge_engine = judge_engine
    wrapper._vcache = SimpleNamespace(
        vcache_policy=SimpleNamespace(
            cache=cache,
            bayesian=Bayesian(),
            similarity_evaluator=evaluator,
        )
    )
    wrapper._last_verified_probe = _VerifiedProbe(
        similarity=0.91,
        embedding_id=3,
        cached_response="cached answer",
        cached_id_set=-1,
    )

    wrapper.write_back_verified_feedback("original query", "new answer")

    assert metadata.observations == [(0.91, True)]
    assert updates == [(3, metadata)]
    assert wrapper.judge_calls == 1
    assert wrapper.judge_usage == {"prompt_tokens": 23, "completion_tokens": 1}
    assert len(requests) == 1
    prompt, system, kwargs = requests[0]
    assert prompt == (
        "Answer 1: new answer\n\n"
        "Answer 2: cached answer\n\n"
        "Are these answers semantically equivalent?"
    )
    assert system == (
        "You are a judge evaluating whether two answers are semantically equivalent. "
        "Respond with only 'YES' if they convey the same meaning, or 'NO' if they "
        "differ significantly."
    )
    assert kwargs == {"temperature": 0.0}


def test_size_uses_upstream_cache_api():
    cache = SimpleNamespace(vector_db_size=lambda: 12)
    wrapper = _unbuilt_wrapper()
    wrapper._vcache = SimpleNamespace(vcache_policy=SimpleNamespace(cache=cache))

    assert wrapper.size == 12


def test_close_skips_uninitialized_no_eviction_shutdown():
    policy_shutdowns = []
    policy = SimpleNamespace(shutdown=lambda: policy_shutdowns.append(True))
    eviction = SimpleNamespace(shutdown=lambda: pytest.fail("must not be called"))
    wrapper = _unbuilt_wrapper()
    wrapper._vcache = SimpleNamespace(
        vcache_policy=policy,
        vcache_config=SimpleNamespace(eviction_policy=eviction),
    )

    wrapper.close()

    assert policy_shutdowns == [True]
