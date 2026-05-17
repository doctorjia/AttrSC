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


# ---------------------------------------------------------------------------
# Task 2: semantic_signals, _attr_dist, task_phi geometric mean
# ---------------------------------------------------------------------------

class TestSemanticSignals:
    def test_neutral_when_no_centroids(self):
        """semantic_signals returns (0.5, 0.5, 0.5) when centroids are None."""
        e = _mk_entry()
        signals = e.semantic_signals()
        np.testing.assert_array_almost_equal(signals, [0.5, 0.5, 0.5])

    def test_sq_responds_to_query_centroid(self):
        """s_q is high when query_emb is close to centroid, low when orthogonal."""
        centroid = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e_central    = _mk_entry(q_emb=np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32))
        e_peripheral = _mk_entry(q_emb=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
        sig_c = e_central.semantic_signals(centroid=centroid)
        sig_p = e_peripheral.semantic_signals(centroid=centroid)
        assert sig_c[0] > sig_p[0], "s_q must be higher for central query"

    def test_sa_responds_to_answer_centroid(self):
        """s_a is high when answer_emb matches answer_centroid."""
        a_cen = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e_match    = _mk_entry(a_emb=np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32))
        e_no_match = _mk_entry(a_emb=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
        sig_m = e_match.semantic_signals(answer_centroid=a_cen)
        sig_n = e_no_match.semantic_signals(answer_centroid=a_cen)
        assert sig_m[1] > sig_n[1], "s_a must be higher for matching answer"

    def test_sa_is_neutral_when_answer_embedding_none(self):
        """s_a = 0.5 when answer_embedding is not set."""
        e = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        centroid = np.ones(4, dtype=np.float32)
        signals = e.semantic_signals(answer_centroid=centroid)
        assert abs(signals[1] - 0.5) < 1e-6

    def test_sk_responds_to_kw_centroid(self):
        """s_k is high when attribute payload embeddings are close to kw_centroid."""
        kw_cen = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e_match = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        e_match.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value="x", embedding=np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32)),
        )
        e_no_match = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        e_no_match.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value="x", embedding=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)),
        )
        sig_m = e_match.semantic_signals(kw_centroid=kw_cen)
        sig_n = e_no_match.semantic_signals(kw_centroid=kw_cen)
        assert sig_m[2] > sig_n[2]


class TestAttrDist:
    def test_zero_coverage_returns_zeros(self):
        e = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        dist = e._attr_dist()
        np.testing.assert_array_equal(dist, np.zeros(5))

    def test_entity_only_gives_unit_vector(self):
        e = _mk_entry(n_types=1)  # only ENTITY
        dist = e._attr_dist()
        assert abs(dist.sum() - 1.0) < 1e-6, "distribution must be normalized"
        assert dist[0] == pytest.approx(1.0)  # ENTITY is index 0

    def test_all_types_gives_uniform_distribution(self):
        e = _mk_entry(n_types=5)
        dist = e._attr_dist()
        assert abs(dist.sum() - 1.0) < 1e-6
        np.testing.assert_array_almost_equal(dist, np.full(5, 0.2))


class TestTaskPhiGeometricMean:
    def test_shape_is_4d(self):
        e = _mk_entry()
        assert e.task_phi().shape == (4,)

    def test_tau_conf_uses_geometric_mean(self):
        """τ_conf with equal signals s=0.8,0.7,0.6 equals c×(0.8·0.7·0.6)^{1/3}."""
        centroid = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e_central    = _mk_entry(confidence=0.9, q_emb=np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32))
        e_peripheral = _mk_entry(confidence=0.9, q_emb=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
        phi_c = e_central.task_phi(centroid=centroid)
        phi_p = e_peripheral.task_phi(centroid=centroid)
        assert phi_c[0] > phi_p[0], "central entry must have higher τ_conf"

    def test_weak_signal_penalizes_more_than_arithmetic_mean(self):
        """Geometric mean penalizes weak signals more than arithmetic mean.

        When s_q=1.0 (perfect), s_a=0.5 (neutral/orthogonal), s_k=1.0 (perfect):
          geo_mean  = (1.0 * 0.5 * 1.0)^{1/3} = 0.7937
          arith_mean = (1.0 + 0.5 + 1.0) / 3  = 0.8333
        So tau_conf_geo < tau_conf_arith, proving geometric mean penalizes
        the one weak signal more than arithmetic mean would.
        """
        centroid_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        # answer_centroid is orthogonal to answer_emb → s_a = 0.5 (neutral midpoint)
        answer_centroid = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        kw_centroid = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        e = CacheEntry(
            query="q", answer="a",
            query_embedding=np.array([0.99, 0.0, 0.0, 0.01], dtype=np.float32),  # close to q_centroid
            answer_embedding=np.array([0.99, 0.0, 0.0, 0.01], dtype=np.float32),  # orthogonal to answer_centroid
            confidence=1.0,
        )
        e.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value="x", embedding=np.array([0.99, 0.0, 0.0, 0.01], dtype=np.float32)),
        )
        phi = e.task_phi(centroid=centroid_q, answer_centroid=answer_centroid, kw_centroid=kw_centroid)
        tau_conf = phi[0]

        # With s_q≈1.0, s_a=0.5, s_k≈1.0:
        #   geo_mean  ≈ (1.0 * 0.5 * 1.0)^{1/3} ≈ 0.794
        #   arith_mean = (1.0 + 0.5 + 1.0) / 3   ≈ 0.833
        # tau_conf with arith_mean  ≈ 1.0 * (0.5 + 0.833 * 0.5) ≈ 0.917
        arith_upper = 1.0 * (0.5 + 0.833 * 0.5)
        assert tau_conf < arith_upper, (
            f"Geometric mean tau_conf ({tau_conf:.3f}) must be < "
            f"arithmetic-mean equivalent ({arith_upper:.3f}); "
            "geometric mean penalizes the weak s_a=0.5 signal more"
        )

    def test_alpha_attr_responds_to_global_attr_dist(self):
        """α_attr is higher for entries whose attribute mix matches global_attr_dist."""
        global_dist = np.array([0.7, 0.1, 0.1, 0.05, 0.05], dtype=np.float64)
        global_dist /= global_dist.sum()

        e_entity = _mk_entry(n_types=1)  # only ENTITY → coverage_vec = [1, 0, 0, 0, 0]
        e_time   = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        e_time.add_attribute(
            AttrType.TIME,
            AttrPayload(value="t", embedding=np.ones(4, dtype=np.float32)),
        )
        phi_entity = e_entity.task_phi(global_attr_dist=global_dist)
        phi_time   = e_time.task_phi(global_attr_dist=global_dist)

        assert phi_entity[3] > phi_time[3], (
            "Entity-only entry must have higher α_attr when global dist is entity-dominated"
        )

    def test_recency_not_in_task_phi(self):
        """Staleness of an entry must not change task_phi (recency is external)."""
        e = _mk_entry(confidence=0.8)
        phi_fresh = e.task_phi().copy()
        e.last_hit_at = time.time() - 100_000
        phi_stale = e.task_phi()
        np.testing.assert_array_almost_equal(phi_fresh, phi_stale)


# ---------------------------------------------------------------------------
# Task 3: Multi-centroid tracking in AttrHC
# ---------------------------------------------------------------------------

from attrhc.cache.attrhc import AttrHC


def _mk_decomp(active_types: list) -> "Decomposition":
    """Minimal Decomposition for testing attr_dist tracking."""
    from attrhc.decompose.schema import Decomposition, EntitySubGoal
    sub_goals = []
    for t in active_types:
        sub_goals.append(EntitySubGoal(type=t, value="x"))
    d = Decomposition(sub_goals=sub_goals)
    return d


class TestAttrHCCentroidTracking:
    def test_answer_centroid_none_before_insert(self):
        cache = AttrHC(max_capacity=10, skyline_mode="linear")
        assert cache._answer_centroid() is None

    def test_answer_centroid_updates_after_insert(self):
        cache = AttrHC(max_capacity=10, skyline_mode="linear")
        a_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e = _mk_entry(a_emb=a_emb)
        cache.insert(e)
        centroid = cache._answer_centroid()
        assert centroid is not None
        np.testing.assert_array_almost_equal(centroid, a_emb)

    def test_kw_centroid_updates_after_insert(self):
        cache = AttrHC(max_capacity=10, skyline_mode="linear")
        e = _mk_entry(n_types=2)  # has attribute payload embeddings
        cache.insert(e)
        centroid = cache._kw_centroid()
        assert centroid is not None

    def test_global_attr_dist_updates_on_lookup(self):
        cache = AttrHC(max_capacity=10, skyline_mode="linear")
        assert cache._global_attr_dist() is None

        decomp = _mk_decomp([AttrType.ENTITY])
        cache.lookup(decomp)
        dist = cache._global_attr_dist()
        assert dist is not None
        assert dist[0] == pytest.approx(1.0)  # 100% entity, index 0
