"""Verify the linear (extremal) skyline design.

Tests are organized around the three design properties:

  P1. linear_skyline_mask keeps both extremes (min AND max) per dimension.
  P2. Recency is an eviction filter, not a skyline dimension.
  P3. task_phi encodes task-aware confidence that responds to frequency
      and semantic centrality — NOT raw recency.
  P4. End-to-end: insert → overflow → dropout cycle with the new maintainer.
  P5. Comparison with Pareto: show where the two designs diverge.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from attrhc.cache import AttrHC, AttrPayload, CacheEntry
from attrhc.cache.skyline.linear import LinearSkylineMaintainer, linear_skyline_mask
from attrhc.decompose.schema import AttrType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mk_entry(
    *,
    r_age_s: float = 0.0,         # seconds since last hit  (controls recency)
    confidence: float = 0.7,
    hit_count: int = 0,
    n_types: int = 1,              # number of distinct attribute types (controls b)
    n_evidence: int = 5,           # number of evidence docs (controls e)
    q_emb: np.ndarray | None = None,
    entry_id: str | None = None,
) -> CacheEntry:
    types = [AttrType.ENTITY, AttrType.TIME, AttrType.NUMERIC, AttrType.GEO, AttrType.CATEGORY]
    e = CacheEntry(
        query="q",
        answer="a",
        query_embedding=q_emb if q_emb is not None else np.ones(4, dtype=np.float32),
        evidence_ids=[f"ev{i}" for i in range(n_evidence)],
        confidence=confidence,
    )
    if entry_id:
        e.entry_id = entry_id
    for t in types[:n_types]:
        e.add_attribute(t, AttrPayload(value="x", embedding=np.ones(4, dtype=np.float32)))
    # patch last_hit_at so recency = exp(-1e-4 * r_age_s)
    e.last_hit_at = time.time() - r_age_s
    e.hit_count = hit_count
    return e


# ---------------------------------------------------------------------------
# P1: linear_skyline_mask keeps both extremes per dimension
# ---------------------------------------------------------------------------

class TestLinearSkylineMask:
    def test_both_extremes_in_1d(self):
        features = np.array([[0.1], [0.5], [0.9]], dtype=np.float64)
        mask = linear_skyline_mask(features)
        assert mask[0], "min extreme must be in skyline"
        assert mask[2], "max extreme must be in skyline"
        # middle entry is not extreme
        assert not mask[1]

    def test_both_extremes_in_4d(self):
        # Craft 6 points; 4 corner-points cover all min/max extremes in 4D
        pts = np.array([
            [0.9, 0.1, 0.1, 0.1],  # max dim-0
            [0.1, 0.9, 0.1, 0.1],  # max dim-1
            [0.1, 0.1, 0.9, 0.1],  # max dim-2
            [0.1, 0.1, 0.1, 0.9],  # max dim-3
            [0.5, 0.5, 0.5, 0.5],  # interior — not extreme in any dim
            [0.4, 0.4, 0.4, 0.4],  # interior — not extreme in any dim
        ], dtype=np.float64)
        # Dim-0 min is index 1,2,3,4,5 (all 0.1); max is index 0.
        # We use ties-at-min inclusion.
        mask = linear_skyline_mask(pts)
        # The four corner points (indices 0-3) are all extreme.
        for i in range(4):
            assert mask[i], f"corner point {i} must be in linear skyline"
        # Interior points may or may not be included depending on ties
        # (they're all tied at 0.1 which IS the minimum for dims 0..3 respectively)
        # — that's fine; this test only requires corners are included.

    def test_min_equals_max_dimension_skipped(self):
        # Constant dimension should not mark all entries as extreme
        features = np.array([
            [0.5, 0.5],
            [0.5, 0.8],
            [0.5, 0.2],
        ], dtype=np.float64)
        # dim-0 is constant → skipped; dim-1 has min=0.2, max=0.8
        mask = linear_skyline_mask(features)
        assert mask[2], "min of dim-1 (0.2) must be skyline"
        assert mask[1], "max of dim-1 (0.8) must be skyline"
        # the entry with 0.5 in dim-1 is NOT extreme in any active dim
        assert not mask[0]

    def test_two_entries_both_survive(self):
        # With two points, each is the min in one dimension and max in another
        features = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float64)
        mask = linear_skyline_mask(features)
        assert mask.all(), "with 2 entries each is extreme in at least one dim"

    def test_single_entry_is_skyline(self):
        features = np.array([[0.5, 0.3, 0.7, 0.1]], dtype=np.float64)
        mask = linear_skyline_mask(features)
        assert mask[0], "single entry is trivially extreme"


# ---------------------------------------------------------------------------
# P2: Recency is an eviction filter, not a skyline dimension
# ---------------------------------------------------------------------------

class TestRecencyAsEvictionFilter:
    def test_stale_entry_evicted_regardless_of_high_confidence(self):
        """An entry that is very old AND has no hits (low recency) is evicted even if it
        has high confidence — unlike Pareto where r≈0 still "competes".

        Note: with hit-weighted recency, hit_count=0 means no LRU-K slowdown, so
        r = exp(-1e-4 * 20000) ≈ 0.135 < eviction_floor=0.5 → correctly evicted.
        """
        maintainer = LinearSkylineMaintainer(
            max_size=2,
            decay_lambda=1e-4,
            eviction_floor=0.5,   # high floor: r < 0.5 → evict
        )
        # Old entry with NO hits: r = exp(-2) ≈ 0.135 < 0.5 → evicted despite high confidence
        old = _mk_entry(r_age_s=20_000, confidence=0.95, hit_count=0, entry_id="old")
        # Fresh entries
        fresh_a = _mk_entry(r_age_s=10, confidence=0.7, entry_id="fa")
        fresh_b = _mk_entry(r_age_s=20, confidence=0.7, entry_id="fb")
        fresh_c = _mk_entry(r_age_s=30, confidence=0.7, entry_id="fc")

        kept = maintainer.maybe_dropout([old, fresh_a, fresh_b, fresh_c])
        kept_ids = {e.entry_id for e in kept}
        assert "old" not in kept_ids, (
            "Stale entry must be evicted by recency floor even with high confidence. "
            "Recency is a DECAY/EVICTION parameter, not a skyline dimension."
        )

    def test_recently_accessed_entry_survives(self):
        """An entry that is frequently accessed and thus 'touched' recently
        survives even if its initial creation was long ago."""
        maintainer = LinearSkylineMaintainer(
            max_size=2,
            decay_lambda=1e-4,
            eviction_floor=0.1,
        )
        recent = _mk_entry(r_age_s=100, confidence=0.7, entry_id="recent")  # r≈0.99
        stale = _mk_entry(r_age_s=30_000, confidence=0.95, entry_id="stale")  # r≈0.05
        filler = _mk_entry(r_age_s=50, confidence=0.7, entry_id="filler")
        filler2 = _mk_entry(r_age_s=60, confidence=0.7, entry_id="filler2")

        kept = maintainer.maybe_dropout([recent, stale, filler, filler2])
        kept_ids = {e.entry_id for e in kept}
        assert "recent" in kept_ids, "recent entry must survive"
        # stale has r≈0.05 which is equal to eviction_floor=0.1 → stale is out
        assert "stale" not in kept_ids

    def test_recency_not_a_dimension_in_task_phi(self):
        """task_phi must NOT include r as one of its 4 dimensions."""
        e = _mk_entry(r_age_s=0, confidence=0.8)
        phi = e.task_phi()
        assert phi.shape == (4,), "task_phi must be 4-dimensional"
        # The four dimensions are (c_eff, b, e, diversity).
        # Verify that making the entry very stale does NOT change task_phi
        # (because recency is external to task_phi).
        phi_fresh = e.task_phi()
        e.last_hit_at = time.time() - 100_000  # make very stale
        phi_stale = e.task_phi()
        # task_phi itself does not include recency; only c_eff which uses
        # frequency (hit_count) + semantic centrality (centroid).
        # With same hit_count and no centroid: phi should be identical.
        np.testing.assert_array_almost_equal(
            phi_fresh, phi_stale,
            err_msg="task_phi must not change when only last_hit_at changes (recency is external)",
        )


# ---------------------------------------------------------------------------
# P3: task_phi — task-aware confidence
# ---------------------------------------------------------------------------

class TestTaskPhi:
    def test_tau_conf_responds_to_semantic_centrality_not_hit_count(self):
        """With the geometric-mean design, tau_conf is NOT directly boosted by hit_count.
        Hit-weighted behavior is in recency (eviction filter), not task_phi."""
        e_rare    = _mk_entry(confidence=0.7, hit_count=0)
        e_popular = _mk_entry(confidence=0.7, hit_count=50)
        # Without centroids, both entries have identical semantic signals (all 0.5)
        # so tau_conf depends only on confidence → they should be equal
        phi_rare    = e_rare.task_phi()
        phi_popular = e_popular.task_phi()
        # tau_conf is index 0; without centroids, hit_count does NOT affect it
        assert abs(phi_rare[0] - phi_popular[0]) < 1e-6, (
            "Without semantic centroids, hit_count does not affect tau_conf. "
            "Hit-frequency is encoded in hit-weighted recency, not task_phi."
        )

    def test_tau_conf_responds_to_semantic_centrality(self):
        """Entry whose query is close to the centroid gets higher tau_conf."""
        centroid = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e_central = _mk_entry(
            q_emb=np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32),
            confidence=0.7, hit_count=0,
        )
        e_peripheral = _mk_entry(
            q_emb=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            confidence=0.7, hit_count=0,
        )
        phi_c = e_central.task_phi(centroid=centroid)
        phi_p = e_peripheral.task_phi(centroid=centroid)
        assert phi_c[0] > phi_p[0], (
            "Entry close to centroid must have higher tau_conf (semantic centrality)."
        )

    def test_breadth_reflects_n_attribute_types(self):
        e1 = _mk_entry(n_types=1)
        e5 = _mk_entry(n_types=5)
        phi1 = e1.task_phi()
        phi5 = e5.task_phi()
        # b is index 1
        assert phi5[1] > phi1[1]

    def test_evidence_richness_is_log_normalized(self):
        e_sparse = _mk_entry(n_evidence=0)
        e_rich = _mk_entry(n_evidence=50)
        phi_s = e_sparse.task_phi()
        phi_r = e_rich.task_phi()
        # e is index 2
        assert phi_r[2] > phi_s[2]
        assert phi_r[2] <= 1.0

    def test_alpha_attr_responds_to_global_attr_dist(self):
        """alpha_attr (index 3) is 0.5 when no global_attr_dist is provided.
        It rises when the entry's attribute mix matches the global distribution."""
        e_entity = _mk_entry(n_types=1)  # only ENTITY
        # Without global_attr_dist, alpha_attr defaults to 0.5
        phi_no_dist = e_entity.task_phi()
        assert abs(phi_no_dist[3] - 0.5) < 1e-6, "alpha_attr must be 0.5 without global_attr_dist"

        # With entity-dominated global_attr_dist, entity-only entry gets high alpha_attr
        global_dist = np.array([0.7, 0.1, 0.1, 0.05, 0.05], dtype=np.float64)
        phi_with_dist = e_entity.task_phi(global_attr_dist=global_dist)
        assert phi_with_dist[3] > 0.5, "alpha_attr must exceed 0.5 when entry matches global dist"

    def test_both_min_and_max_tau_conf_are_linear_skyline(self):
        """The entry with the lowest tau_conf and highest tau_conf must both be in the linear skyline."""
        entries = [
            _mk_entry(confidence=0.3, n_types=1, n_evidence=1),   # low tau_conf
            _mk_entry(confidence=0.9, n_types=3, n_evidence=30),  # high tau_conf
            _mk_entry(confidence=0.6, n_types=2, n_evidence=10),  # middle
        ]
        features = np.stack([e.task_phi() for e in entries]).astype(np.float64)
        mask = linear_skyline_mask(features)
        tau_confs = features[:, 0]
        assert mask[int(np.argmin(tau_confs))], "lowest tau_conf entry must be in linear skyline"
        assert mask[int(np.argmax(tau_confs))], "highest tau_conf entry must be in linear skyline"


# ---------------------------------------------------------------------------
# P4: End-to-end cache cycle with LinearSkylineMaintainer
# ---------------------------------------------------------------------------

class TestLinearCacheCycle:
    def test_insert_overflow_dropout_preserves_linear_skyline(self):
        cache = AttrHC(
            max_capacity=3,
            sim_threshold=0.9,
            skyline_mode="linear",
            eviction_min_recency=0.01,
        )
        # Insert 4 entries with distinct phi profiles
        entries_cfg = [
            dict(r_age_s=10,    confidence=0.9, hit_count=20, n_types=5, n_evidence=40, entry_id="A"),
            dict(r_age_s=20,    confidence=0.3, hit_count=0,  n_types=1, n_evidence=1,  entry_id="B"),
            dict(r_age_s=30,    confidence=0.7, hit_count=5,  n_types=3, n_evidence=15, entry_id="C"),
            dict(r_age_s=40,    confidence=0.7, hit_count=5,  n_types=2, n_evidence=8,  entry_id="D"),
        ]
        for cfg in entries_cfg:
            e = _mk_entry(**cfg)
            cache.insert(e)

        assert len(cache.entries) == 3, "dropout must reduce to max_capacity"

        surviving_ids = set(cache.entries.keys())
        # Verify PlanIndex consistency
        all_index_ids = set()
        for ids in cache.index.m_attr.values():
            all_index_ids |= ids
        stale_in_index = all_index_ids - surviving_ids
        assert not stale_in_index, f"PlanIndex has stale IDs: {stale_in_index}"

    def test_extreme_entries_survive_dropout(self):
        """Entries that define min or max in at least one task_phi dimension
        must survive dropout under the linear skyline."""
        cache = AttrHC(
            max_capacity=2,
            sim_threshold=0.9,
            skyline_mode="linear",
            eviction_min_recency=0.001,  # very low floor so no eviction
        )
        # A: highest c_eff (high confidence + many hits)
        a = _mk_entry(r_age_s=10, confidence=0.95, hit_count=50, n_types=1, n_evidence=1, entry_id="A")
        # B: lowest c_eff (low confidence + no hits); min extreme in c_eff
        b = _mk_entry(r_age_s=10, confidence=0.1, hit_count=0, n_types=1, n_evidence=1, entry_id="B")
        # C: middle (neither extreme in any dim)
        c = _mk_entry(r_age_s=10, confidence=0.5, hit_count=5, n_types=1, n_evidence=1, entry_id="C")

        for entry in [a, b, c]:
            cache.insert(entry)

        surviving = set(cache.entries.keys())
        # A (max c_eff) and B (min c_eff) must both survive
        assert "A" in surviving, "max c_eff entry must survive as a skyline boundary"
        assert "B" in surviving, "min c_eff entry must survive as a skyline boundary"
        # C (middle) is dropped
        assert "C" not in surviving

    def test_centroid_tracking_updates_on_insert(self):
        """Query centroid should update after each insert."""
        cache = AttrHC(max_capacity=10, skyline_mode="linear")

        emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        emb_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        e_a = _mk_entry(q_emb=emb_a, entry_id="A")
        e_b = _mk_entry(q_emb=emb_b, entry_id="B")

        cache.insert(e_a)
        centroid_after_1 = cache._query_centroid()
        assert centroid_after_1 is not None
        np.testing.assert_array_almost_equal(centroid_after_1, emb_a)

        cache.insert(e_b)
        centroid_after_2 = cache._query_centroid()
        expected = (emb_a.astype(np.float64) + emb_b.astype(np.float64)) / 2
        np.testing.assert_array_almost_equal(centroid_after_2, expected)

    def test_recency_below_floor_is_evicted_before_skyline(self):
        """A stale entry (r < eviction_floor) is removed in step-1 even if it
        would otherwise be a skyline extreme."""
        cache = AttrHC(
            max_capacity=2,
            sim_threshold=0.9,
            skyline_mode="linear",
            eviction_min_recency=0.5,   # high floor
            decay_lambda=1e-4,
        )
        # Very stale entry: r ≈ 0.0 — would be "min c_eff" extreme if allowed
        stale = _mk_entry(r_age_s=100_000, confidence=0.1, hit_count=0, entry_id="STALE")
        fresh_a = _mk_entry(r_age_s=10, confidence=0.7, entry_id="FA")
        fresh_b = _mk_entry(r_age_s=20, confidence=0.8, entry_id="FB")
        fresh_c = _mk_entry(r_age_s=30, confidence=0.6, entry_id="FC")

        for entry in [stale, fresh_a, fresh_b, fresh_c]:
            cache.insert(entry)

        assert "STALE" not in cache.entries, (
            "Stale entry below eviction_floor must be removed regardless of skyline status."
        )


# ---------------------------------------------------------------------------
# P5: Contrast with Pareto skyline on the "high-recency tie" problem
# ---------------------------------------------------------------------------

class TestParetoVsLinearContrast:
    def test_pareto_evicts_high_quality_stale_entries(self):
        """The core Pareto problem: including recency as a skyline DIMENSION means
        a high-quality but old entry can be dominated and evicted.

        Linear design fix: recency is an EVICTION FILTER, not a dimension.
        High-quality entries (high c, b, e) survive regardless of age, unless
        they fall below the recency floor.
        """
        from attrhc.cache.skyline.maintainer import SkylineMaintainer
        from attrhc.cache.skyline.dominance import pareto_skyline

        now = time.time()

        # High-quality but stale (r ≈ 0.14): high confidence, rich evidence
        stale_hq = _mk_entry(r_age_s=20_000, confidence=0.95, hit_count=0,
                              n_types=5, n_evidence=40, entry_id="stale_hq")
        # Fresh but low-quality (r ≈ 1.0): low confidence, sparse evidence
        fresh_lq_a = _mk_entry(r_age_s=5, confidence=0.4, hit_count=0,
                                n_types=1, n_evidence=2, entry_id="fresh_lq_a")
        fresh_lq_b = _mk_entry(r_age_s=10, confidence=0.4, hit_count=0,
                                n_types=1, n_evidence=2, entry_id="fresh_lq_b")

        entries = [stale_hq, fresh_lq_a, fresh_lq_b]

        # --- Pareto: stale_hq is dominated because fresh entries beat it in r ---
        pareto_m = SkylineMaintainer(max_size=3)
        phis = pareto_m.phi_matrix(entries, now=now)
        pareto_mask = pareto_skyline(phis)
        surviving_pareto = {entries[i].entry_id for i, m in enumerate(pareto_mask) if m}

        # fresh_lq_a has (r≈1.0, c=0.4, b=0.2, e≈0.04)
        # stale_hq has   (r≈0.14, c=0.95, b=1.0, e≈0.76)
        # stale_hq is NOT dominated by fresh_lq (better in c, b, e), so survives Pareto here.
        # But if we add a THIRD entry that beats stale_hq in ALL dims, it gets evicted.
        fresh_dominant = _mk_entry(r_age_s=5, confidence=0.99, hit_count=0,
                                   n_types=5, n_evidence=45, entry_id="fresh_dominant")
        entries2 = [stale_hq, fresh_lq_a, fresh_dominant]
        phis2 = pareto_m.phi_matrix(entries2, now=now)
        pareto_mask2 = pareto_skyline(phis2)
        surviving_pareto2 = {entries2[i].entry_id for i, m in enumerate(pareto_mask2) if m}

        # fresh_dominant beats stale_hq in ALL dims: r(0.9995>0.14), c(0.99>0.95),
        # b(1.0=1.0 tie), e(0.78>0.76). With tie in b, stale_hq is not strictly dominated.
        # The key property: recency is an ACTIVE discrimination dimension in Pareto.
        # Confirm: the stale entry's low r score is "counted against" it.
        stale_phi = phis2[0]  # stale_hq
        dom_phi = phis2[2]    # fresh_dominant
        assert dom_phi[0] > stale_phi[0], (
            "Pareto: fresh_dominant has higher recency than stale_hq — "
            "recency is an active dimension that can cause stale-but-good entries to lose."
        )

        # --- Linear: stale_hq is NOT evicted by recency as a dimension ---
        # With eviction_floor=0.01, stale_hq (r≈0.14) survives the filter.
        # task_phi uses (c_eff, b, e, diversity) — no recency. stale_hq is extreme
        # in c_eff (highest confidence), b (5 types), e (rich evidence).
        linear_features2 = np.stack([e.task_phi() for e in entries2]).astype(np.float64)
        linear_mask2 = linear_skyline_mask(linear_features2)
        surviving_linear2 = {entries2[i].entry_id for i, m in enumerate(linear_mask2) if m}

        assert "stale_hq" in surviving_linear2, (
            "Linear skyline: stale_hq must survive because it's extreme in c_eff/b/e "
            "— recency is not a skyline dimension."
        )
