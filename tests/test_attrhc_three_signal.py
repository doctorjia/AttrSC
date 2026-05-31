"""Tests for AttrHC.lookup_three_signal() after Pareto-unification refactor."""
import numpy as np
import pytest
from attrhc.cache.attrhc import AttrHC, LookupState
from attrhc.cache.entry import CacheEntry, AttrPayload
from attrhc.decompose.schema import AttrType, EntitySubGoal


def _entry(query: str, answer: str, emb: np.ndarray, entity: str | None = None) -> CacheEntry:
    e = CacheEntry(query=query, answer=answer, query_embedding=emb)
    if entity:
        e.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value=entity, embedding=np.ones(4, dtype=np.float32), raw_text=entity),
        )
    return e


def test_lookup_three_signal_hit_high_omega():
    """Identical query embedding → ω=1.0 ≥ omega_threshold=0.70 → HIT."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    entry = _entry("What is Apple Inc revenue?", "100B", emb, entity="Apple Inc")
    cache.insert(entry)

    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple Inc")
    result = cache.lookup_three_signal([sg], emb, omega_threshold=0.70)
    assert result.state == LookupState.ALL
    assert result.answer == "100B"


def test_lookup_three_signal_miss_low_omega():
    """Orthogonal query embedding → ω=0.5 < omega_threshold=0.80 → MISS."""
    cache = AttrHC()
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    entry = _entry("What is Apple Inc revenue?", "100B", emb_a, entity="Apple Inc")
    cache.insert(entry)

    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple Inc")
    result = cache.lookup_three_signal([sg], emb_b, omega_threshold=0.80)
    assert result.state == LookupState.NONE


def test_lookup_three_signal_empty_cache():
    """Empty cache → NONE."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    result = cache.lookup_three_signal([sg], emb)
    assert result.state == LookupState.NONE


def test_lookup_three_signal_no_subgoals():
    """No sub-goals → pareto_filter returns entry → ω=1.0 → HIT."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    entry = _entry("some query", "some answer", emb)
    cache.insert(entry)
    result = cache.lookup_three_signal([], emb, omega_threshold=0.70)
    assert result.state == LookupState.ALL


def test_lookup_three_signal_picks_highest_omega_from_pareto():
    """Two Pareto-optimal entries: the one with higher ω is returned."""
    cache = AttrHC()
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
    emb_b = (emb_b / np.linalg.norm(emb_b)).astype(np.float32)
    # Entry A: perfect semantic match to query, no entity bucket (low φ_attr)
    entry_a = _entry("generic question about revenue", "AnswerA", emb_a)
    # Entry B: lower ω but has entity bucket (higher φ_attr) — neither dominates
    entry_b = _entry("What is Apple revenue?", "AnswerB", emb_b, entity="Apple")
    cache.insert(entry_a)
    cache.insert(entry_b)

    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    result = cache.lookup_three_signal([sg], emb_a, omega_threshold=0.70)
    # entry_a has ω=1.0, entry_b has lower ω → entry_a wins
    assert result.state == LookupState.ALL
    assert result.answer == "AnswerA"


def test_lookup_three_signal_returns_evidence_ids():
    """HIT result includes evidence_ids from the winning entry."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    entry = _entry("q", "a", emb)
    entry.evidence_ids = ["doc1", "doc2"]
    cache.insert(entry)
    result = cache.lookup_three_signal([], emb, omega_threshold=0.50)
    assert result.state == LookupState.ALL
    assert "doc1" in result.evidence_ids


def test_lookup_three_signal_residual_on_miss():
    """NONE result contains residual_goals = original sub_goals."""
    cache = AttrHC()
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    entry = _entry("q", "a", emb_a)
    cache.insert(entry)

    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    result = cache.lookup_three_signal([sg], emb_b, omega_threshold=0.90)
    assert result.state == LookupState.NONE
    assert sg in result.residual_goals
