"""Tests for AttrHC.lookup_two_tier() and _passes_hard_gate()."""
from __future__ import annotations

import numpy as np
import pytest

from attrhc.cache.attrhc import AttrHC, LookupState, _normalize_entity
from attrhc.cache.entry import AttrPayload, CacheEntry
from attrhc.decompose.schema import (
    AttrType, EntitySubGoal, GeoSubGoal, NumericSubGoal,
    SemanticSubGoal, TimeSubGoal,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_cache() -> AttrHC:
    return AttrHC(max_capacity=100)


def _make_entry(
    query: str,
    query_emb: np.ndarray,
    entity_name: str | None = None,
    time_range: tuple[float, float] | None = None,
    numeric_val: float | None = None,
    answer: str = "cached answer",
) -> CacheEntry:
    entry = CacheEntry(
        query=query,
        answer=answer,
        query_embedding=query_emb.astype(np.float32),
        evidence_ids=["doc1"],
    )
    if entity_name is not None:
        entry.add_attribute(
            AttrType.ENTITY,
            AttrPayload(
                value=entity_name,
                embedding=np.ones(8, dtype=np.float32),
                raw_text=entity_name,
            ),
        )
    if time_range is not None:
        entry.add_attribute(
            AttrType.TIME,
            AttrPayload(
                value=time_range,
                embedding=np.zeros(6, dtype=np.float32),
                raw_text=f"{time_range[0]}..{time_range[1]}",
            ),
        )
    if numeric_val is not None:
        entry.add_attribute(
            AttrType.NUMERIC,
            AttrPayload(
                value=numeric_val,
                embedding=np.zeros(8, dtype=np.float32),
                raw_text=str(numeric_val),
            ),
        )
    return entry


def _vec(val: float, dim: int = 16) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[0] = val
    return v / (np.linalg.norm(v) + 1e-9)


# ── _normalize_entity ─────────────────────────────────────────────────────────

def test_normalize_entity_strips_punct():
    assert _normalize_entity("Apple Inc.") == "apple inc"


def test_normalize_entity_lowercases():
    assert _normalize_entity("MICROSOFT") == "microsoft"


def test_normalize_entity_variants_match():
    assert _normalize_entity("Apple Inc.") == _normalize_entity("apple inc")


# ── Tier 1: hard gate — entity ────────────────────────────────────────────────

def test_hard_gate_blocks_wrong_entity():
    """Entry has 'Microsoft'; query asks about 'Apple' → Tier 1 miss."""
    cache = _make_cache()
    entry = _make_entry("Microsoft query", _vec(1.0), entity_name="Microsoft")
    cache.insert(entry)

    query_emb = _vec(1.0)  # cosine = 1.0 (would be a hit if gate were skipped)
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = cache.lookup_two_tier(sub_goals, query_emb, omega_threshold=0.0)
    assert result.state == LookupState.NONE


def test_hard_gate_passes_same_entity():
    """Entry and query both have 'Apple' → Tier 1 passes, Tier 2 decides."""
    cache = _make_cache()
    query_emb = _vec(1.0)
    entry = _make_entry("Apple query", query_emb, entity_name="Apple")
    cache.insert(entry)

    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = cache.lookup_two_tier(sub_goals, query_emb, omega_threshold=0.0)
    assert result.state == LookupState.ALL


def test_hard_gate_case_insensitive():
    """'Apple Inc.' in cache vs 'apple inc' in query → same canonical form."""
    cache = _make_cache()
    query_emb = _vec(1.0)
    entry = _make_entry("Apple Inc. query", query_emb, entity_name="Apple Inc.")
    cache.insert(entry)

    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="apple inc")]
    result = cache.lookup_two_tier(sub_goals, query_emb, omega_threshold=0.0)
    assert result.state == LookupState.ALL


# ── Tier 2: omega threshold ───────────────────────────────────────────────────

def test_tier2_omega_threshold_hit():
    """Same entity, cosine = 1.0 ≥ 0.70 → ALL."""
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry("Apple question", q_emb, entity_name="Apple")
    cache.insert(entry)

    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = cache.lookup_two_tier(sub_goals, q_emb, omega_threshold=0.70)
    assert result.state == LookupState.ALL
    assert result.answer == "cached answer"


def test_tier2_omega_threshold_miss():
    """Same entity but cosine < threshold → NONE."""
    cache = _make_cache()
    entry_emb = _vec(1.0)
    entry = _make_entry("Apple question", entry_emb, entity_name="Apple")
    cache.insert(entry)

    # Very different query embedding — cosine will be near 0
    query_emb = _vec(0.0)
    query_emb = np.zeros(16, dtype=np.float32)
    query_emb[1] = 1.0  # orthogonal to entry_emb

    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = cache.lookup_two_tier(sub_goals, query_emb, omega_threshold=0.70)
    assert result.state == LookupState.NONE


# ── Tier 1: time interval ────────────────────────────────────────────────────

def test_time_overlap_hard_hit():
    """Entry covers 2020; query asks within same range → Tier 1 passes → ALL."""
    cache = _make_cache()
    from datetime import datetime, timezone
    t2020_s = datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp()
    t2020_e = datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp()

    q_emb = _vec(1.0)
    entry = _make_entry("2020 event", q_emb, time_range=(t2020_s, t2020_e))
    cache.insert(entry)

    sub_goals = [TimeSubGoal(start="2020", end="2020")]
    result = cache.lookup_two_tier(sub_goals, q_emb, omega_threshold=0.0)
    assert result.state == LookupState.ALL


def test_time_nonoverlap_hard_miss():
    """Entry covers 2010; query asks about 2020 — no overlap → NONE."""
    cache = _make_cache()
    from datetime import datetime, timezone
    t2010_s = datetime(2010, 1, 1, tzinfo=timezone.utc).timestamp()
    t2010_e = datetime(2011, 1, 1, tzinfo=timezone.utc).timestamp()

    q_emb = _vec(1.0)
    entry = _make_entry("2010 event", q_emb, time_range=(t2010_s, t2010_e))
    cache.insert(entry)

    sub_goals = [TimeSubGoal(start="2020", end="2020")]
    result = cache.lookup_two_tier(sub_goals, q_emb, omega_threshold=0.0)
    assert result.state == LookupState.NONE


# ── SemanticSubGoal pass-through ──────────────────────────────────────────────

def test_semantic_subgoal_passthrough():
    """Purely semantic sub-goal: Tier 1 is no-op, Tier 2 cosine decides."""
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry("some cached query", q_emb)  # no entity/time/numeric
    cache.insert(entry)

    sub_goals = [SemanticSubGoal(description="explain photosynthesis")]
    result = cache.lookup_two_tier(sub_goals, q_emb, omega_threshold=0.70)
    # cosine ≈ 1.0 ≥ 0.70 → should hit
    assert result.state == LookupState.ALL


def test_semantic_only_empty_cache():
    cache = _make_cache()
    sub_goals = [SemanticSubGoal(description="anything")]
    result = cache.lookup_two_tier(sub_goals, _vec(1.0))
    assert result.state == LookupState.NONE
