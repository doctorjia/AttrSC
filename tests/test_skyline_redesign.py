"""Tests for the AttrHC skyline redesign (τ_conf, α_attr, BoundaryTracker, async)."""
from __future__ import annotations

import math
import time
import threading

import numpy as np
import pytest

from attrhc.cache.entry import CacheEntry, AttrPayload
from attrhc.decompose.schema import AttrType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mk_entry(
    *,
    confidence: float = 0.7,
    hit_count: int = 0,
    age_s: float = 0.0,
    n_types: int = 1,
    n_evidence: int = 5,
    q_emb: np.ndarray | None = None,
    a_emb: np.ndarray | None = None,
) -> CacheEntry:
    types = [AttrType.ENTITY, AttrType.TIME, AttrType.NUMERIC, AttrType.GEO, AttrType.CATEGORY]
    e = CacheEntry(
        query="q",
        answer="a",
        query_embedding=q_emb if q_emb is not None else np.ones(4, dtype=np.float32),
        answer_embedding=a_emb,
        evidence_ids=[f"ev{i}" for i in range(n_evidence)],
        confidence=confidence,
    )
    for t in types[:n_types]:
        e.add_attribute(t, AttrPayload(value="x", embedding=np.ones(4, dtype=np.float32)))
    e.last_hit_at = time.time() - age_s
    e.hit_count = hit_count
    return e


# ---------------------------------------------------------------------------
# Task 1: Hit-weighted recency
# ---------------------------------------------------------------------------

class TestHitWeightedRecency:
    def test_zero_hits_matches_plain_exp_decay(self):
        """With 0 hits, r == exp(-λ·age) (same as before)."""
        entry = _mk_entry(age_s=10_000, hit_count=0)
        lam = 1e-4
        expected = math.exp(-lam * 10_000)
        assert abs(entry.recency(decay_lambda=lam) - expected) < 1e-9

    def test_higher_hit_count_gives_higher_recency(self):
        """Same age, more hits → r decays slower → higher recency."""
        lam = 1e-4
        age = 10_000
        e_rare   = _mk_entry(age_s=age, hit_count=0)
        e_medium = _mk_entry(age_s=age, hit_count=9)
        e_popular = _mk_entry(age_s=age, hit_count=99)

        r_rare    = e_rare.recency(decay_lambda=lam)
        r_medium  = e_medium.recency(decay_lambda=lam)
        r_popular = e_popular.recency(decay_lambda=lam)

        assert r_rare < r_medium < r_popular, (
            f"Expected r_rare({r_rare:.3f}) < r_medium({r_medium:.3f}) < r_popular({r_popular:.3f})"
        )

    def test_hit_weighted_formula_values(self):
        """Verify formula r=exp(-λ·t/(1+log(1+h))) at h=9, t=10000, λ=1e-4."""
        lam = 1e-4
        age = 10_000
        h = 9
        expected = math.exp(-lam * age / (1.0 + math.log1p(h)))
        entry = _mk_entry(age_s=age, hit_count=h)
        assert abs(entry.recency(decay_lambda=lam) - expected) < 1e-9


# ---------------------------------------------------------------------------
# Task 1: answer_embedding field
# ---------------------------------------------------------------------------

class TestAnswerEmbeddingField:
    def test_answer_embedding_none_by_default(self):
        e = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        assert e.answer_embedding is None

    def test_answer_embedding_stored_when_provided(self):
        a_emb = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        e = _mk_entry(a_emb=a_emb)
        assert e.answer_embedding is not None
        np.testing.assert_array_equal(e.answer_embedding, a_emb)
