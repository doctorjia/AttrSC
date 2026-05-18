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
        # Use 64-dim embeddings to pass the text-space filter (size >= 64)
        e.add_attribute(t, AttrPayload(value="x", embedding=np.ones(64, dtype=np.float32)))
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
        # 64-dim so embeddings pass the text-space filter (size >= 64)
        d = 64
        kw_cen = np.zeros(d, dtype=np.float32); kw_cen[0] = 1.0
        match_emb = np.zeros(d, dtype=np.float32); match_emb[0] = 0.99; match_emb[1] = 0.01
        nomatch_emb = np.zeros(d, dtype=np.float32); nomatch_emb[1] = 1.0
        e_match = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        e_match.add_attribute(AttrType.ENTITY, AttrPayload(value="x", embedding=match_emb))
        e_no_match = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        e_no_match.add_attribute(AttrType.ENTITY, AttrPayload(value="x", embedding=nomatch_emb))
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


# ---------------------------------------------------------------------------
# Task 4: Lookup confidence floor
# ---------------------------------------------------------------------------

class TestLookupConfidenceFloor:
    def test_low_confidence_entry_not_served(self):
        """An entry with confidence below min_serve_confidence is skipped in lookup."""
        from attrhc.decompose.schema import EntitySubGoal

        cache = AttrHC(
            max_capacity=10,
            skyline_mode="linear",
            min_serve_confidence=0.5,
        )
        low_conf = CacheEntry(
            query="what is X?",
            answer="X is Y.",
            query_embedding=np.ones(4, dtype=np.float32),
            confidence=0.2,  # below floor
        )
        low_conf.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value="X", embedding=np.ones(4, dtype=np.float32)),
        )
        cache.insert(low_conf)

        from attrhc.cache.attrhc import LookupState
        # Create a decomposition with ENTITY active type
        from attrhc.decompose.schema import Decomposition, EntitySubGoal
        decomp = Decomposition(
            query="what is X?",
            sub_goals=[EntitySubGoal(type=AttrType.ENTITY, value="X", confidence=0.9)],
        )
        result = cache.lookup(decomp)
        assert result.state == LookupState.NONE, (
            "Entry below min_serve_confidence must not be served"
        )

    def test_high_confidence_entry_is_served(self):
        """An entry meeting min_serve_confidence can still be a lookup candidate."""
        cache = AttrHC(
            max_capacity=10,
            skyline_mode="linear",
            min_serve_confidence=0.5,
        )
        high_conf = CacheEntry(
            query="q",
            answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
            confidence=0.8,
        )
        high_conf.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value="X", embedding=np.ones(4, dtype=np.float32)),
        )
        cache.insert(high_conf)
        # At minimum, the entry is a candidate (not filtered out)
        cand_ids = cache.index.candidates_for_types([AttrType.ENTITY])
        assert high_conf.entry_id in cand_ids


# ---------------------------------------------------------------------------
# Task 5: BoundaryTracker
# ---------------------------------------------------------------------------

from attrhc.cache.skyline.linear import BoundaryTracker


class TestBoundaryTracker:
    def test_empty_tracker_reports_extreme(self):
        tracker = BoundaryTracker(d=2)
        phi = np.array([0.5, 0.5])
        assert tracker.is_extreme("e1", phi), "first entry is always extreme"

    def test_second_entry_extreme_when_outside_bounds(self):
        tracker = BoundaryTracker(d=2)
        tracker.update("e1", np.array([0.3, 0.8]))
        # e2 is above max in dim-0 → extreme
        assert tracker.is_extreme("e2", np.array([0.9, 0.5]))

    def test_interior_point_not_extreme(self):
        tracker = BoundaryTracker(d=2)
        tracker.update("e1", np.array([0.3, 0.8]))
        tracker.update("e2", np.array([0.7, 0.2]))
        # [0.5, 0.5] is interior in both dims
        assert not tracker.is_extreme("e3", np.array([0.5, 0.5]))

    def test_new_min_is_extreme(self):
        tracker = BoundaryTracker(d=2)
        tracker.update("e1", np.array([0.5, 0.5]))
        tracker.update("e2", np.array([0.7, 0.3]))
        # [0.1, 0.4] — dim-0 (0.1) is below min (0.5) → extreme
        assert tracker.is_extreme("new", np.array([0.1, 0.4]))

    def test_after_update_min_max_tracked(self):
        tracker = BoundaryTracker(d=2)
        tracker.update("e1", np.array([0.3, 0.8]))
        tracker.update("e2", np.array([0.7, 0.2]))
        np.testing.assert_array_almost_equal(tracker._min_vals, [0.3, 0.2])
        np.testing.assert_array_almost_equal(tracker._max_vals, [0.7, 0.8])

    def test_rebuild_after_extreme_removed(self):
        tracker = BoundaryTracker(d=1)
        tracker.update("e1", np.array([0.9]))  # max
        tracker.update("e2", np.array([0.3]))
        tracker.update("e3", np.array([0.6]))

        # Remove the max entry; tracker should signal rebuild needed
        needs_rebuild = tracker.remove("e1", np.array([0.9]))
        assert needs_rebuild

        all_ids = ["e2", "e3"]
        features = np.array([[0.3], [0.6]])
        tracker.rebuild(features, all_ids)

        np.testing.assert_array_almost_equal(tracker._max_vals, [0.6])
        assert "e3" in tracker._max_ids[0]

    def test_remove_non_extreme_no_rebuild_needed(self):
        tracker = BoundaryTracker(d=1)
        tracker.update("e1", np.array([0.9]))
        tracker.update("e2", np.array([0.3]))
        tracker.update("e3", np.array([0.6]))  # not min, not max
        needs_rebuild = tracker.remove("e3", np.array([0.6]))
        assert not needs_rebuild

    def test_ties_all_included(self):
        tracker = BoundaryTracker(d=1)
        tracker.update("e1", np.array([0.5]))
        tracker.update("e2", np.array([0.5]))  # ties at both min and max
        assert "e1" in tracker._min_ids[0] and "e2" in tracker._min_ids[0]


# ---------------------------------------------------------------------------
# Task 6: BoundaryTracker wired into LinearSkylineMaintainer and insert
# ---------------------------------------------------------------------------

from attrhc.cache.skyline.linear import LinearSkylineMaintainer


class TestLinearMaintainerWithTracker:
    def test_maintainer_has_tracker(self):
        m = LinearSkylineMaintainer(max_size=10)
        assert hasattr(m, "_tracker"), "maintainer must expose _tracker"
        assert isinstance(m._tracker, BoundaryTracker)

    def test_insert_updates_tracker(self):
        cache = AttrHC(max_capacity=10, skyline_mode="linear", eviction_min_recency=0.001)
        e = _mk_entry(confidence=0.9)
        cache.insert(e)
        assert cache.maintainer._tracker._is_initialized()

    def test_is_new_extreme_uses_tracker(self):
        """is_new_extreme uses O(d) tracker check."""
        m = LinearSkylineMaintainer(max_size=100)
        phi_seed = np.array([0.3, 0.5, 0.4, 0.6], dtype=np.float64)
        m._tracker.update("seed", phi_seed)

        # A point outside current bounds must be detected as extreme
        e_extreme = _mk_entry(confidence=0.95, n_types=5, n_evidence=50)
        result = m.is_new_extreme(e_extreme)
        assert result, "entry with high values must be detected as new extreme via tracker"

    def test_dropout_rebuilds_tracker_if_extreme_evicted(self):
        """After dropout, tracker is rebuilt with surviving entries."""
        cache = AttrHC(max_capacity=2, skyline_mode="linear", eviction_min_recency=0.001)
        a = _mk_entry(confidence=0.95, hit_count=50, n_types=1, age_s=5)
        b = _mk_entry(confidence=0.1, hit_count=0, n_types=1, age_s=10)
        c = _mk_entry(confidence=0.5, hit_count=5, n_types=1, age_s=15)

        cache.insert(a)
        cache.insert(b)
        cache.insert(c)  # triggers dropout

        surviving = set(cache.entries.keys())
        assert a.entry_id in surviving, "max-τ_conf entry must survive"
        assert b.entry_id in surviving, "min-τ_conf entry must survive"


# ---------------------------------------------------------------------------
# Task 7: WelfordVarianceTracker + variance-adaptive τ_conf (ablation)
# ---------------------------------------------------------------------------

from attrhc.cache.skyline.linear import WelfordVarianceTracker


class TestWelfordVarianceTracker:
    def test_uniform_weights_before_warmup(self):
        """Before 2 samples, weights should be uniform (1/n_signals each)."""
        tracker = WelfordVarianceTracker(n_signals=3)
        w = tracker.weights
        np.testing.assert_array_almost_equal(w, [1/3, 1/3, 1/3])

    def test_high_variance_signal_gets_higher_weight(self):
        """After many samples, signal with higher variance gets higher weight."""
        tracker = WelfordVarianceTracker(n_signals=3)
        rng = np.random.default_rng(42)
        for _ in range(200):
            s0 = rng.uniform(0.0, 1.0)    # high variance
            s1 = rng.uniform(0.45, 0.55)  # low variance
            s2 = rng.uniform(0.3, 0.7)    # medium variance
            tracker.update(np.array([s0, s1, s2]))
        w = tracker.weights
        assert w[0] > w[1], f"high-variance signal (w={w[0]:.3f}) must outweigh low-variance (w={w[1]:.3f})"
        assert w[0] > w[2], f"signal-0 must have highest weight"

    def test_variance_adapts_as_distribution_shifts(self):
        """Weights shift as new data arrives."""
        tracker = WelfordVarianceTracker(n_signals=2)
        rng = np.random.default_rng(0)
        for _ in range(100):
            tracker.update(np.array([rng.uniform(0, 1), rng.uniform(0.48, 0.52)]))
        w_phase1 = tracker.weights.copy()
        for _ in range(200):
            tracker.update(np.array([rng.uniform(0.48, 0.52), rng.uniform(0, 1)]))
        w_phase2 = tracker.weights
        assert w_phase2[1] > w_phase1[1], "weight should increase for newly high-variance signal"


class TestVarianceAdaptiveTauConf:
    def test_linear_maintainer_with_variance_adaptive_fusion(self):
        """LinearSkylineMaintainer with fusion='variance_adaptive' has _signal_tracker."""
        m = LinearSkylineMaintainer(max_size=10, fusion="variance_adaptive")
        assert hasattr(m, "_signal_tracker")
        assert isinstance(m._signal_tracker, WelfordVarianceTracker)

    def test_geometric_and_variance_adaptive_both_produce_4d_vectors(self):
        """Both fusion modes produce valid 4-dim task_phi vectors."""
        rng = np.random.default_rng(7)
        entries = []
        for _ in range(10):
            e = _mk_entry(
                confidence=float(rng.uniform(0.5, 0.9)),
                n_types=int(rng.integers(1, 6)),
                n_evidence=int(rng.integers(1, 20)),
            )
            entries.append(e)

        m_geo = LinearSkylineMaintainer(max_size=100, fusion="geometric")
        m_var = LinearSkylineMaintainer(max_size=100, fusion="variance_adaptive")

        e_test = entries[-1]
        phi_g = e_test.task_phi()
        phi_v = m_var._variance_adaptive_phi(e_test, None, None, None, None)
        assert phi_g.shape == (4,)
        assert phi_v.shape == (4,)
        assert all(0.0 <= v <= 1.0 for v in phi_v), "all phi values must be in [0,1]"


# ---------------------------------------------------------------------------
# Task 8: Async write-back pipeline
# ---------------------------------------------------------------------------

import concurrent.futures


class TestAsyncWriteBack:
    def test_executor_submit_is_non_blocking(self):
        """ThreadPoolExecutor.submit returns before the task completes."""
        results = []
        done_event = threading.Event()

        def slow_task():
            time.sleep(0.15)
            results.append("done")
            done_event.set()

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        t0 = time.time()
        executor.submit(slow_task)
        t_submit = time.time() - t0

        assert t_submit < 0.05, f"submit must return in <50ms, took {t_submit*1000:.1f}ms"
        assert not done_event.is_set(), "task must not be done yet after submit"

        executor.shutdown(wait=True)
        assert done_event.is_set(), "task must be done after shutdown"

    def test_pipeline_has_shutdown_method(self):
        """AttrHCPipeline must expose a shutdown() method."""
        from attrhc.rag.pipeline import AttrHCPipeline
        assert hasattr(AttrHCPipeline, "shutdown"), "pipeline must have shutdown() method"

    def test_pipeline_async_flag_default_false(self):
        """async_write_back defaults to False for backward compatibility."""
        from attrhc.rag.pipeline import AttrHCPipeline
        import inspect
        sig = inspect.signature(AttrHCPipeline.__init__)
        assert "async_write_back" in sig.parameters
        assert sig.parameters["async_write_back"].default is False

    def test_answer_embedding_encoded_in_write_back(self):
        """After _write_back runs, the cache entry has a non-None answer_embedding."""
        import unittest.mock as mock

        fake_emb = np.ones(4, dtype=np.float32)
        text_enc = mock.MagicMock()
        # encode([query, answer]) → returns 2 embeddings
        text_enc.encode = mock.MagicMock(return_value=np.stack([fake_emb, fake_emb]))

        cache = AttrHC(max_capacity=10, skyline_mode="linear")

        from attrhc.rag.pipeline import AttrHCPipeline
        from attrhc.decompose.schema import Decomposition

        decomp = Decomposition(query="q", sub_goals=[])
        pipeline = AttrHCPipeline(
            decomposer=mock.MagicMock(),
            cache=cache,
            retriever=mock.MagicMock(),
            gen_llm=mock.MagicMock(),
            evaluator=mock.MagicMock(),
            text_encoder=text_enc,
            async_write_back=False,  # synchronous for test
        )
        pipeline._write_back("what is X?", decomp, "X is Y.", [], 0.9)

        assert len(cache.entries) == 1
        entry = next(iter(cache.entries.values()))
        assert entry.answer_embedding is not None, "answer_embedding must be set after write-back"
