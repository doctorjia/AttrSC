from types import SimpleNamespace

import pytest

from baseline.vcache.vcache_wrapper import VCacheWrapper, _VerifiedProbe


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
