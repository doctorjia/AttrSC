"""Tests for AttrSC._compute_phi_attr_score (used by tier2 adaptive lookup)."""
from __future__ import annotations

import numpy as np
import pytest

from attrhc.cache.attrhc import AttrSC, LookupState
from attrhc.cache.entry import AttrPayload, CacheEntry
from attrhc.decompose.schema import AttrType, EntitySubGoal, SemanticSubGoal


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_entry(entity_name: str | None = None, dim: int = 8) -> CacheEntry:
    q_emb = np.random.rand(dim).astype("float32")
    entry = CacheEntry(query="test", answer="gold", query_embedding=q_emb)
    if entity_name:
        emb = np.random.rand(dim).astype("float32")
        entry.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value=entity_name, embedding=emb, raw_text=entity_name),
        )
    return entry


def _entity_goal(value: str) -> EntitySubGoal:
    return EntitySubGoal(type=AttrType.ENTITY, value=value)


def _semantic_goal(text: str = "query") -> SemanticSubGoal:
    return SemanticSubGoal(description=text)


# ── _compute_phi_attr_score ───────────────────────────────────────────────────

def test_phi_attr_score_exact_match():
    entry = _make_entry(entity_name="Paris")
    cache = AttrSC()
    goals = [_entity_goal("Paris")]
    score = cache._compute_phi_attr_score(entry, goals)
    assert score >= 0.95  # exact string match → WRatio close to 100


def test_phi_attr_score_mismatch():
    entry = _make_entry(entity_name="Paris")
    cache = AttrSC()
    goals = [_entity_goal("London")]
    score = cache._compute_phi_attr_score(entry, goals)
    assert score < 0.7  # different city → lower score


def test_phi_attr_score_no_typed_goals():
    entry = _make_entry(entity_name="Paris")
    cache = AttrSC()
    goals = [_semantic_goal()]  # no typed sub-goal
    score = cache._compute_phi_attr_score(entry, goals)
    assert score == 0.5  # neutral


# ── eviction drops entry (obs follow entry) ──────────────────────────────────

def test_eviction_drops_entry_observations():
    """Obs follow the entry; when the cache evicts an entry, its learner data dies too.

    No cache.register_learner() is needed — the learner is a pure consumer of
    cache.entries, and obs live on the entry object itself.
    """
    from attrhc.cache.online_learner import PerEntryOnlineLearner

    cache = AttrSC(max_capacity=2)
    learner = PerEntryOnlineLearner()

    e1 = _make_entry(entity_name="A")
    e2 = _make_entry(entity_name="B")
    cache.insert(e1)
    cache.insert(e2)
    # Seed some observations for e1
    learner.update(e1, (0.9, 0.5, 0.5), True)
    learner.update(e1, (0.8, 0.5, 0.5), True)
    assert learner.n_observations(e1) == 2

    # Inserting a third entry triggers dropout (capacity=2)
    e3 = _make_entry(entity_name="C")
    cache.insert(e3)
    # One of the entries was evicted; if it was e1, its obs are gone with the entry
    if e1.entry_id not in cache.entries:
        assert learner.n_observations(e1) == 0
