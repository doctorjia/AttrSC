import numpy as np
import pytest
from attrhc.cache.attrhc import AttrHC
from attrhc.cache.entry import CacheEntry
from attrhc.cache.online_learner_v8 import PerEntryOnlineLearnerV8
from attrhc.cache.tier2_lookup_v8 import Tier2V8Result, lookup_tier2_v8


def _make_cache_with_one_entry():
    cache = AttrHC(max_capacity=10)
    entry = CacheEntry(
        query="Who founded Apple?",
        answer="Steve Jobs",
        query_embedding=np.ones(16, dtype=np.float32) / 4,
    )
    cache.insert(entry)
    return cache, entry


def test_lookup_tier2_v8_returns_tier2v8result():
    cache, _ = _make_cache_with_one_entry()
    learner = PerEntryOnlineLearnerV8()
    q_emb = np.ones(16, dtype=np.float32) / 4
    result = lookup_tier2_v8(cache, [], q_emb, learner)
    assert isinstance(result, Tier2V8Result)


def test_lookup_tier2_v8_cold_start_is_explore():
    """Cold start (no observations) must always return EXPLORE (or NONE if no candidates)."""
    cache, _ = _make_cache_with_one_entry()
    learner = PerEntryOnlineLearnerV8()
    q_emb = np.ones(16, dtype=np.float32) / 4
    for _ in range(30):
        result = lookup_tier2_v8(cache, [], q_emb, learner)
        if result.entry is not None:
            assert result.action == "EXPLORE", "cold start must always EXPLORE"


def test_lookup_tier2_v8_exploit_returns_all_state():
    """When action=EXPLOIT, state should be ALL (HIT)."""
    cache, entry = _make_cache_with_one_entry()
    # Force entry to have fitted models (inject enough obs)
    for i in range(5):
        entry.learner_v8_cos.observations.append((0.92 + i * 0.01, 1))
        entry.learner_v8_attr.observations.append((0.80 + i * 0.01, 1))
        entry.learner_v8_pres.observations.append((0.75 + i * 0.01, 1))
    for i in range(3):
        entry.learner_v8_cos.observations.append((0.50 + i * 0.05, 0))
        entry.learner_v8_attr.observations.append((0.20 + i * 0.05, 0))
        entry.learner_v8_pres.observations.append((0.15 + i * 0.05, 0))
    for sl in (entry.learner_v8_cos, entry.learner_v8_attr, entry.learner_v8_pres):
        sl._refit()
    from attrhc.cache.attrhc import LookupState
    learner = PerEntryOnlineLearnerV8()
    q_emb = np.ones(16, dtype=np.float32) / 4
    # Run many times; verify that any EXPLOIT result has state=ALL and non-empty answer
    for _ in range(100):
        result = lookup_tier2_v8(cache, [], q_emb, learner)
        if result.action == "EXPLOIT":
            assert result.state == LookupState.ALL
            assert result.answer == "Steve Jobs"


def test_lookup_tier2_v8_features_property():
    """Tier2V8Result.features returns (cos, phi, phi_pres)."""
    cache, _ = _make_cache_with_one_entry()
    learner = PerEntryOnlineLearnerV8()
    q_emb = np.ones(16, dtype=np.float32) / 4
    result = lookup_tier2_v8(cache, [], q_emb, learner)
    if result.entry is not None:
        assert result.features == (result.cos, result.phi, result.phi_pres)


def test_lookup_tier2_v8_none_when_no_candidates():
    """Empty cache -> action=NONE, entry=None."""
    cache = AttrHC(max_capacity=10)
    learner = PerEntryOnlineLearnerV8()
    q_emb = np.ones(16, dtype=np.float32) / 4
    result = lookup_tier2_v8(cache, [], q_emb, learner)
    assert result.action == "NONE"
    assert result.entry is None
