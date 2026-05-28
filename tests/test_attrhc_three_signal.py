"""Tests for AttrHC.lookup_three_signal() three-signal cache lookup."""
import numpy as np
import pytest
from attrhc.cache.attrhc import AttrHC, LookupState
from attrhc.cache.entry import CacheEntry, AttrPayload
from attrhc.decompose.schema import AttrType, EntitySubGoal, TimeSubGoal


def _make_entry(query: str, answer: str, emb: np.ndarray, entity: str | None = None) -> CacheEntry:
    e = CacheEntry(query=query, answer=answer, query_embedding=emb)
    if entity:
        e.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value=entity, embedding=np.zeros(4, dtype=np.float32), raw_text=entity),
        )
    return e


def test_lookup_three_signal_hit_on_matching_entity():
    """Cache entry with matching entity name in query → φ_pres=1 → score high → ALL."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    entry = _make_entry("What is Apple Inc revenue?", "100B", emb, entity="Apple Inc")
    cache.insert(entry)

    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple Inc")
    # omega=1.0, phi_attr=1.0 (ENTITY bucket present), phi_pres=1.0 ("apple inc" in query)
    # score = 1.0 + 0.15*(1.0+1.0) = 1.30 >= 1.20 → HIT
    result = cache.lookup_three_signal([sg], emb, hit_threshold=1.20, alpha=0.15)
    assert result.state == LookupState.ALL
    assert result.answer == "100B"


def test_lookup_three_signal_miss_on_wrong_entity():
    """Cache entry with mismatched entity → φ_pres=0 → score below threshold → NONE."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # Cache stores a question about Microsoft, not Apple
    entry = _make_entry("What is Microsoft revenue?", "200B", emb, entity="Microsoft")
    cache.insert(entry)

    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple Inc")
    # omega=1.0, phi_attr=1.0 (ENTITY bucket present), phi_pres=0.0 ("apple inc" not in query)
    # score = 1.0 + 0.15*(1.0+0.0) = 1.15 < 1.20 → MISS
    result = cache.lookup_three_signal([sg], emb, hit_threshold=1.20, alpha=0.15)
    assert result.state == LookupState.NONE
    assert sg in result.residual_goals


def test_lookup_three_signal_miss_below_threshold():
    """Low semantic similarity → ω low → score below threshold even if pres matches."""
    cache = AttrHC()
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)  # orthogonal to emb_a
    entry = _make_entry("What is Apple Inc revenue?", "100B", emb_a, entity="Apple Inc")
    cache.insert(entry)

    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple Inc")
    # omega=plateau(cos=0)=0.5, phi_attr=1.0, phi_pres=1.0
    # score = 0.5 + 0.15*(1.0+1.0) = 0.8 < 0.85 → MISS
    result = cache.lookup_three_signal([sg], emb_b, hit_threshold=0.85, alpha=0.15)
    assert result.state == LookupState.NONE


def test_lookup_three_signal_empty_cache():
    """Empty cache always returns NONE."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    result = cache.lookup_three_signal([sg], emb)
    assert result.state == LookupState.NONE


def test_lookup_three_signal_no_subgoals():
    """No sub-goals → phi_attr=1.0, phi_pres=1.0 (defaults) → score driven by omega only."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    entry = _make_entry("some query", "some answer", emb)
    cache.insert(entry)

    result = cache.lookup_three_signal([], emb, hit_threshold=1.0, alpha=0.15)
    # omega=1.0, phi_attr=1.0, phi_pres=1.0 → 1.0+0.15*2=1.3 >= 1.0 → HIT
    assert result.state == LookupState.ALL
