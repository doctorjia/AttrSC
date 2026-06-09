"""Tests for lookup_tier2_adaptive and Tier2Result."""
from __future__ import annotations

import numpy as np
import pytest

from attrhc.cache.attrhc import AttrHC, LookupState
from attrhc.cache.entry import AttrPayload, CacheEntry
from attrhc.cache.online_learner import FALLBACK_THRESHOLD, PerEntryOnlineLearner
from attrhc.cache.tier2_lookup import lookup_tier2_adaptive, tier2_to_lookup_result
from attrhc.decompose.schema import (
    AttrType, EntitySubGoal, GeoSubGoal, SemanticSubGoal, TimeSubGoal,
)


# ── helpers ────────────────────────────────────────────────────────────────────

def _make_cache() -> AttrHC:
    return AttrHC(max_capacity=50)


def _vec(val: float, dim: int = 16) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[0] = val
    return v / (np.linalg.norm(v) + 1e-9)


def _make_entry(
    query: str,
    query_emb: np.ndarray,
    entity_name: str | None = None,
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
    return entry


def _make_learner(fallback: float = FALLBACK_THRESHOLD) -> PerEntryOnlineLearner:
    learner = PerEntryOnlineLearner()
    learner._population_threshold = fallback
    return learner


# ── empty cache ───────────────────────────────────────────────────────────────

def test_empty_cache_returns_none():
    cache = _make_cache()
    learner = _make_learner()
    sub_goals = [SemanticSubGoal(description="anything")]
    result = lookup_tier2_adaptive(cache, sub_goals, _vec(1.0), learner)
    assert result.state == LookupState.NONE
    assert result.entry is None


# ── HIT / MISS decision ───────────────────────────────────────────────────────

def test_hit_when_cos_above_threshold():
    cache = _make_cache()
    q_emb = _vec(1.0)
    cache.insert(_make_entry("Apple query", q_emb, entity_name="Apple"))

    learner = _make_learner(fallback=0.70)
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = lookup_tier2_adaptive(cache, sub_goals, q_emb, learner)
    assert result.state == LookupState.ALL
    assert result.entry is not None
    assert result.cos >= 0.70
    assert result.answer == "cached answer"


def test_miss_when_cos_below_threshold():
    cache = _make_cache()
    entry_emb = _vec(1.0)
    cache.insert(_make_entry("Apple query", entry_emb, entity_name="Apple"))

    # Orthogonal query embedding → cosine ≈ 0
    query_emb = np.zeros(16, dtype=np.float32)
    query_emb[1] = 1.0

    learner = _make_learner(fallback=0.70)
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = lookup_tier2_adaptive(cache, sub_goals, query_emb, learner)
    assert result.state == LookupState.NONE
    assert result.entry is not None  # best entry returned even on MISS
    assert result.cos < 0.70


# ── per-entry threshold overrides population prior ────────────────────────────

def test_per_entry_threshold_used_when_fitted():
    """Per-entry coefs on entry.learner_coefs override population threshold."""
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry("Apple query", q_emb, entity_name="Apple")
    cache.insert(entry)

    learner = _make_learner(fallback=0.95)  # population is very strict
    # But per-entry threshold is lenient.  Stash coefs directly on the entry
    # (vCache-style: per-entry model lives on the entry, not in a learner dict).
    # Synthesize coefs that yield a threshold of ~0.5 at phi_attr=0.5:
    #   τ(0.5) = (logit(0.95) - β - γ₂·0.5) / γ₁
    #   with γ₁=1, γ₂=0, β=-0.6 → τ = (logit(0.95) + 0.6) / 1 ≈ 3.25  (clipped to 0.93)
    # The clip [0.50, 0.93] will produce 0.93 — high but DIFFERENT from 0.95
    # fallback.  That alone proves per-entry coefs are consulted.
    from attrhc.cache.online_learner import _fit_logistic_2d
    import numpy as np
    # Use lots of class-balanced data with a strong cos signal.
    # 方案A: 2D fit uses only (ω, φ_attr); φ_pres is still present in the
    # 3-col call-site input shape but is sliced out inside _fit_logistic_2d.
    rng = np.random.default_rng(0)
    X = []
    y = []
    for _ in range(20):
        # high-cos positive
        X.append([0.95 + rng.normal(0, 0.01), 0.5, 0.5])
        y.append(1)
        # low-cos negative
        X.append([0.30 + rng.normal(0, 0.01), 0.5, 0.5])
        y.append(0)
    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    coefs = _fit_logistic_2d(X, y, 0.05)
    assert coefs is not None, "fit should succeed on balanced data"
    entry.learner_coefs = coefs

    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = lookup_tier2_adaptive(cache, sub_goals, q_emb, learner)
    # Per-entry threshold is consulted (so it might be 0.5 or 0.99 due to clip)
    # but the key point: it differs from 0.95 fallback OR is the per-entry value
    # computed from the (cos, phi_a, phi_p) signal — which we can detect by
    # checking it's consistent with the logistic formula on entry coefs.
    assert result.state == LookupState.ALL  # cos=1.0 high enough
    # Verify threshold is computed from per-entry coefs (not 0.95 fallback)
    # by checking it matches the per-entry formula with the live phi signals.
    from attrhc.cache.online_learner import _effective_threshold
    expected = _effective_threshold(coefs, result.phi, result.phi_pres, 0.05)
    assert abs(result.threshold - expected) < 1e-9, (
        f"per-entry threshold not used: got {result.threshold}, expected {expected}"
    )


# ── Tier-1 gate still active ──────────────────────────────────────────────────

def test_tier1_blocks_wrong_entity():
    cache = _make_cache()
    cache.insert(_make_entry("Microsoft query", _vec(1.0), entity_name="Microsoft"))

    learner = _make_learner(fallback=0.0)  # always accept on cos
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = lookup_tier2_adaptive(cache, sub_goals, _vec(1.0), learner)
    assert result.state == LookupState.NONE  # blocked by Tier 1


def test_tier1_no_bucket_passes_through():
    """Entry with no entity bucket passes Tier 1 → Tier 2 cosine decides."""
    cache = _make_cache()
    q_emb = _vec(1.0)
    cache.insert(_make_entry("some generic query", q_emb))  # no entity bucket

    learner = _make_learner(fallback=0.0)
    sub_goals = [SemanticSubGoal(description="anything")]
    result = lookup_tier2_adaptive(cache, sub_goals, q_emb, learner)
    assert result.state == LookupState.ALL


# ── Tier2Result fields ────────────────────────────────────────────────────────

def test_result_carries_cos_phi_threshold():
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry("Apple query", q_emb, entity_name="Apple")
    cache.insert(entry)

    learner = _make_learner(fallback=0.70)
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = lookup_tier2_adaptive(cache, sub_goals, q_emb, learner)

    assert 0.0 <= result.cos <= 1.0
    assert 0.0 <= result.phi <= 1.0
    assert result.threshold == 0.70


# ── tier2_to_lookup_result conversion ────────────────────────────────────────

def test_conversion_hit():
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry("q", q_emb, entity_name="Apple")
    cache.insert(entry)
    learner = _make_learner(fallback=0.0)
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    t2 = lookup_tier2_adaptive(cache, sub_goals, q_emb, learner)
    lr = tier2_to_lookup_result(t2, len(sub_goals))
    assert lr.state == LookupState.ALL
    assert lr.answer == "cached answer"


def test_conversion_miss():
    cache = _make_cache()
    entry_emb = _vec(1.0)
    entry = _make_entry("q", entry_emb, entity_name="Apple")
    cache.insert(entry)
    learner = _make_learner(fallback=0.99)  # nothing passes
    # Orthogonal query embedding → cos ≈ 0 < 0.99 → MISS
    query_emb = np.zeros(16, dtype=np.float32)
    query_emb[1] = 1.0
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    t2 = lookup_tier2_adaptive(cache, sub_goals, query_emb, learner)
    lr = tier2_to_lookup_result(t2, len(sub_goals))
    assert lr.state == LookupState.NONE
