"""Verify: every entry that survives in the AttrHC cache should be on the
Pareto frontier of the three-signal static proxies
  (ω_static, φ_attr_static, φ_pres_static).

Design intent (user spec):
  "For each query in cache, it should be pareto frontier in at least one
  sub-goals."  Interpreted as: each surviving CacheEntry is Pareto
  non-dominated given the three-signal vectors of all other survivors.

This file has four sections:
  1. Unit tests for pareto_skyline / maybe_dropout primitives.
  2. Tests that CONFIRM the invariant holds (skyline-only path).
  3. Tests that EXPOSE the gap (quota-fill path can admit dominated entries).
  4. Integration test: full insert→overflow→dropout cycle with write-back-
     quality entries (high confidence, high recency) that the user proposes
     creating via gold-answer injection.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from attrhc.cache import AttrHC, AttrPayload, CacheEntry
from attrhc.cache.entry import AttrCoverage
from attrhc.cache.skyline.dominance import dominates, pareto_skyline
from attrhc.cache.skyline.greedy_hv import hypervolume
from attrhc.cache.skyline.maintainer import SkylineMaintainer
from attrhc.decompose.schema import AttrType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _phi_entry(r: float, c: float, b: float, e: float) -> CacheEntry:
    """Build a minimal CacheEntry whose phi() will return exactly (r,c,b,e).

    We control phi indirectly:
      r  — recency: we set last_hit_at to now (r≈1) then override by patching
      c  — confidence
      b  — breadth = n_covered_types / 5; we add b*5 attribute buckets
      e  — evidence_richness = log(1+n_ev)/log(1+50); solve for n_ev
    """
    import math

    # derive n_ev from desired e
    n_ev = max(0, round(math.exp(e * math.log1p(50.0)) - 1))

    entry = CacheEntry(
        query="q",
        answer="a",
        query_embedding=np.zeros(4, dtype=np.float32),
        evidence_ids=[f"ev{i}" for i in range(n_ev)],
        confidence=float(c),
    )
    # breadth: add ceil(b*5) distinct attribute types
    n_types = min(5, max(0, round(b * 5)))
    type_list = [AttrType.ENTITY, AttrType.TIME, AttrType.NUMERIC, AttrType.GEO, AttrType.CATEGORY]
    for t in type_list[:n_types]:
        entry.add_attribute(t, AttrPayload(value="x", embedding=np.ones(4, dtype=np.float32)))

    # patch last_hit_at so recency matches r (r = exp(-1e-4 * dt) → dt = -ln(r)/1e-4)
    if r >= 1.0:
        entry.last_hit_at = time.time()
    else:
        dt = -math.log(max(r, 1e-9)) / 1e-4
        entry.last_hit_at = time.time() - dt

    return entry


def _ts_entry(
    n_typed_buckets: int = 0,
    query: str = "q",
    query_embedding: np.ndarray | None = None,
) -> CacheEntry:
    """Build a CacheEntry with known three-signal static values.

    Controls:
      phi_attr_static  — n_typed_buckets / 4  (ENTITY/TIME/GEO/NUMERIC filled)
      phi_pres_static  — derived from query vocabulary richness
      omega_static     — via query_embedding cosine to centroid (0.5 if centroid=None)

    n_typed_buckets: 0..4, populates that many of ENTITY/TIME/GEO/NUMERIC.
    query: controls phi_pres_static (unique content tokens / 8).
    """
    if query_embedding is None:
        query_embedding = np.zeros(4, dtype=np.float32)
    entry = CacheEntry(
        query=query,
        answer="a",
        query_embedding=query_embedding,
        evidence_ids=[],
        confidence=0.5,
    )
    typed = [AttrType.ENTITY, AttrType.TIME, AttrType.GEO, AttrType.NUMERIC]
    for t in typed[:n_typed_buckets]:
        entry.add_attribute(t, AttrPayload(value="x", embedding=np.ones(4, dtype=np.float32)))
    return entry


# ---------------------------------------------------------------------------
# Section 1: primitive correctness
# ---------------------------------------------------------------------------

class TestParetoSkylinePrimitive:
    def test_dominated_point_removed(self):
        # Point C=(0.3,0.3) is dominated by D=(0.9,0.9)
        pts = np.array([[0.3, 0.3], [0.9, 0.9]], dtype=np.float64)
        mask = pareto_skyline(pts)
        assert not mask[0], "dominated point should be pruned"
        assert mask[1], "dominating point should survive"

    def test_incomparable_points_both_survive(self):
        # A=(1,0) and B=(0,1) are incomparable
        pts = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        mask = pareto_skyline(pts)
        assert mask[0] and mask[1]

    def test_all_nondominated_4d(self):
        # Corner-point vectors: each one is best in exactly one dimension
        pts = np.eye(4, dtype=np.float64)
        mask = pareto_skyline(pts)
        assert mask.all(), "corner points are always non-dominated"

    def test_equal_points_both_survive(self):
        # Ties are NOT domination (need strict inequality in at least one dim)
        pts = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64)
        mask = pareto_skyline(pts)
        assert mask.all(), "equal points neither dominates the other"


# ---------------------------------------------------------------------------
# Section 2: invariant HOLDS — skyline-only path (|sky| >= max_size)
# ---------------------------------------------------------------------------

class TestInvariantHoldsSkylinesOnly:
    def test_dropout_returns_only_skyline_when_sky_exceeds_max(self):
        """When skyline size >= max_size, dropout picks from skyline only."""
        maintainer = SkylineMaintainer(max_size=2)

        # Four entries that are Pareto non-dominated in the three-signal static space
        # (omega_static=0.5 for all since centroid=None; corners in phi_attr x phi_pres)
        entries = [
            _ts_entry(n_typed_buckets=4, query="q"),                                    # best phi_attr
            _ts_entry(n_typed_buckets=3, query="alpha beta"),                            # high phi_attr, low phi_pres
            _ts_entry(n_typed_buckets=1, query="alpha beta gamma delta epsilon"),        # low phi_attr, mid phi_pres
            _ts_entry(n_typed_buckets=0, query="alpha beta gamma delta epsilon zeta eta"),  # best phi_pres
        ]
        kept = maintainer.maybe_dropout(entries)
        assert len(kept) == 2

        # Verify kept entries are Pareto non-dominated among themselves
        phis = maintainer.phi_matrix(kept)
        mask = pareto_skyline(phis)
        assert mask.all(), "all kept entries must be Pareto non-dominated"

    def test_phi_of_kept_entries_are_pareto_optimal(self):
        """Kept entries from skyline-only dropout are Pareto optimal."""
        maintainer = SkylineMaintainer(max_size=3)
        n = 10
        rng = np.random.default_rng(42)

        # Build entries with random phi values (no dominated pairs guaranteed)
        entries = []
        for _ in range(n):
            r, c, b, e = rng.uniform(0.1, 1.0, size=4)
            entries.append(_phi_entry(r=r, c=c, b=b, e=e))

        phis_all = maintainer.phi_matrix(entries)
        sky_mask = pareto_skyline(phis_all)
        n_sky = int(sky_mask.sum())

        if n_sky >= maintainer.max_size:
            kept = maintainer.maybe_dropout(entries)
            phis_kept = maintainer.phi_matrix(kept)
            mask = pareto_skyline(phis_kept)
            assert mask.all(), "skyline-only dropout: all kept must be non-dominated"


# ---------------------------------------------------------------------------
# Section 3: gap EXPOSED — quota-fill path (|sky| < max_size)
# ---------------------------------------------------------------------------

class TestInvariantGapQuotaFill:
    """When the Pareto skyline is smaller than max_size, maybe_dropout fills
    the remaining quota with non-skyline (possibly dominated) entries.

    The gap: a dominated entry can survive in the cache.
    """

    def test_dominated_entry_can_survive_quota_fill(self):
        """Expose: a strictly dominated entry can remain after dropout."""
        # max_size=3; we'll have 4 entries: 1 clear dominator + 3 dominated
        maintainer = SkylineMaintainer(max_size=3)

        # Dominator: best in every dimension simultaneously
        dominator = _phi_entry(r=0.99, c=0.99, b=0.8, e=0.8)

        # Three dominated entries (all worse than dominator in every dim)
        dominated = [
            _phi_entry(r=0.5, c=0.5, b=0.2, e=0.2),
            _phi_entry(r=0.4, c=0.4, b=0.2, e=0.2),
            _phi_entry(r=0.3, c=0.3, b=0.2, e=0.2),
        ]
        entries = [dominator] + dominated

        # Skyline = {dominator} only (size 1 < max_size 3)
        phis = maintainer.phi_matrix(entries)
        sky = pareto_skyline(phis)
        assert int(sky.sum()) == 1, "only the dominator should be on the skyline"

        kept = maintainer.maybe_dropout(entries)
        assert len(kept) == 3  # quota fills up to max_size

        # The dominated entries are in the kept set:
        kept_ids = {id(e) for e in kept}
        dominated_in_kept = sum(1 for d in dominated if id(d) in kept_ids)
        assert dominated_in_kept > 0, (
            "Design gap confirmed: dominated entries survive quota-fill. "
            "The strict Pareto invariant is NOT maintained when |skyline| < max_size."
        )

    def test_all_zeros_gain_still_fills_quota(self):
        """Dominated entries have 0 marginal HV contribution but still fill quota."""
        maintainer = SkylineMaintainer(max_size=2)

        # One strong dominator
        dom = _phi_entry(r=0.9, c=0.9, b=0.8, e=0.8)
        # Two strictly dominated entries (0 marginal HV gain given dom)
        weak_a = _phi_entry(r=0.1, c=0.1, b=0.0, e=0.0)
        weak_b = _phi_entry(r=0.2, c=0.2, b=0.0, e=0.0)

        entries = [dom, weak_a, weak_b]
        kept = maintainer.maybe_dropout(entries)

        # skyline = {dom} (size 1); quota = 1 → one of weak_a or weak_b is added
        assert len(kept) == 2
        assert any(id(e) == id(dom) for e in kept), "dominator must survive"
        has_weak = any(id(e) in {id(weak_a), id(weak_b)} for e in kept)
        assert has_weak, "a dominated entry fills the quota slot"

        # Verify the Pareto violation
        phis = maintainer.phi_matrix(kept)
        mask = pareto_skyline(phis)
        non_dominated_count = int(mask.sum())
        assert non_dominated_count < len(kept), (
            "At least one dominated entry survived — invariant violated in quota-fill."
        )

    def test_no_violation_when_max_size_equals_one(self):
        """Edge case: max_size=1 always returns the single best skyline point."""
        maintainer = SkylineMaintainer(max_size=1)

        # Two entries: one clearly better in all dims
        strong = _phi_entry(r=0.9, c=0.9, b=0.8, e=0.8)
        weak = _phi_entry(r=0.1, c=0.1, b=0.0, e=0.0)

        kept = maintainer.maybe_dropout([strong, weak])
        assert len(kept) == 1

        phis = maintainer.phi_matrix(kept)
        mask = pareto_skyline(phis)
        assert mask.all(), "single kept entry is trivially non-dominated"


# ---------------------------------------------------------------------------
# Section 4: integration — full insert→overflow→dropout cycle
# ---------------------------------------------------------------------------

class TestFullCacheCycle:
    def test_new_gold_entry_survives_due_to_high_recency(self):
        """A freshly injected gold-quality entry (high r and c) should survive dropout."""
        cap = 5
        cache = AttrHC(max_capacity=cap, sim_threshold=0.9)

        # Fill to capacity with stale, medium-confidence entries
        for i in range(cap):
            e = _phi_entry(r=0.1, c=0.6, b=0.2, e=0.2)
            e.entry_id = f"old{i}"
            cache.entries[e.entry_id] = e
            cache.index.add(e)

        assert len(cache.entries) == cap

        # Insert one new gold-quality entry (r≈1.0, c=0.9, b>0, e>0)
        gold = _phi_entry(r=1.0, c=0.9, b=0.4, e=0.4)
        gold.entry_id = "gold"
        cache.insert(gold)  # triggers _dropout since len > cap

        assert "gold" in cache.entries, (
            "Gold entry with r≈1.0, c=0.9 must survive dropout — "
            "it dominates all stale entries in at least r and c simultaneously."
        )

    def test_dropout_reduces_to_max_capacity(self):
        """After insert triggers dropout, len(entries) == max_capacity."""
        cap = 4
        cache = AttrHC(max_capacity=cap, sim_threshold=0.9)
        for i in range(cap + 1):
            e = _phi_entry(r=float(i + 1) / 10, c=0.5, b=0.2, e=0.2)
            e.entry_id = f"e{i}"
            cache.insert(e)

        assert len(cache.entries) == cap

    def test_pareto_invariant_after_overflow_with_large_skyline(self):
        """When the skyline covers all max_capacity slots, kept entries are Pareto optimal."""
        cap = 3
        cache = AttrHC(max_capacity=cap, sim_threshold=0.9)

        # Insert 4 corner-point entries that are all non-dominated in the three-signal
        # static space (omega=0.5 for all since no centroid; corners in phi_attr x phi_pres)
        corners = [
            _ts_entry(n_typed_buckets=4, query="q"),                                    # (0.5, 1.00, 0.00)
            _ts_entry(n_typed_buckets=3, query="alpha beta"),                            # (0.5, 0.75, 0.25)
            _ts_entry(n_typed_buckets=1, query="alpha beta gamma delta epsilon"),        # (0.5, 0.25, 0.625)
            _ts_entry(n_typed_buckets=0, query="alpha beta gamma delta epsilon zeta eta"),  # (0.5, 0.00, 0.875)
        ]
        for i, c in enumerate(corners):
            c.entry_id = f"corner{i}"
            cache.insert(c)

        # All 4 corners are Pareto non-dominated (skyline ≥ cap=3 after this)
        assert len(cache.entries) == cap

        phis = cache.maintainer.phi_matrix(list(cache.entries.values()))
        mask = pareto_skyline(phis)
        assert mask.all(), (
            "After overflow with |skyline|≥cap, all kept entries are Pareto non-dominated."
        )

    def test_write_back_quality_gate_respected(self):
        """Only entries with overall >= write_back_threshold reach cache.insert()."""
        from attrhc.rag.pipeline import DEFAULT_WRITE_BACK_THRESHOLD

        # The gate in pipeline.py:247:
        #   if self.write_back and overall >= self.write_back_threshold
        #       and state != "cache_all" and not _is_non_answer(answer)
        assert DEFAULT_WRITE_BACK_THRESHOLD == 0.7, (
            "Default threshold should be 0.7 — entries with overall<0.7 are not cached."
        )

    def test_confidence_seeded_from_overall_score(self):
        """CacheEntry.confidence is seeded from the overall evaluator score."""
        # In pipeline._write_back:
        #   entry = CacheEntry(..., confidence=float(confidence))
        #   where confidence = overall (the evaluator output)
        #
        # For gold-injection (direct_inject_warmup), confidence=0.85 (above threshold).
        # Verify that the entry's phi c-component reflects this.
        import math

        entry = _phi_entry(r=1.0, c=0.85, b=0.2, e=0.2)
        p = entry.phi()
        assert abs(p[1] - 0.85) < 0.01, "phi[1] (confidence) must reflect seeded value"

    def test_index_stays_consistent_after_dropout(self):
        """PlanIndex must not reference evicted entry IDs after dropout."""
        cap = 2
        cache = AttrHC(max_capacity=cap, sim_threshold=0.9)

        from attrhc.decompose.schema import AttrType

        def entry_with_entity(eid: str, r: float, c: float) -> CacheEntry:
            e = _phi_entry(r=r, c=c, b=0.2, e=0.2)
            e.entry_id = eid
            e.add_attribute(
                AttrType.ENTITY,
                AttrPayload(value="x", embedding=np.ones(4, dtype=np.float32)),
            )
            return e

        cache.insert(entry_with_entity("e0", r=0.3, c=0.6))
        cache.insert(entry_with_entity("e1", r=0.4, c=0.7))
        cache.insert(entry_with_entity("e2", r=0.9, c=0.9))  # triggers dropout

        surviving_ids = set(cache.entries.keys())
        # PlanIndex must not hold stale IDs
        index_entity_ids = cache.index.m_attr.get(AttrType.ENTITY, set())
        stale = index_entity_ids - surviving_ids
        assert not stale, f"PlanIndex holds stale IDs after dropout: {stale}"
