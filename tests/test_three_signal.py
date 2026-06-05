"""Unit tests for attrhc/cache/three_signal.py canonical three-signal helpers.

Note: pareto_filter_3d was removed when lookup_three_signal was deprecated.
The three-signal helpers below are still used by:
  - attrhc.cache.tier2_lookup  (φ_attr, φ_pres, omega for adaptive threshold)
  - attrhc.cache.warmup_calibrator  (population model fit)
  - attrhc.cache.attrhc._dropout  (static matrix for capacity management)
"""
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry, AttrPayload
from attrhc.cache.three_signal import (
    omega,
    omega_static,
    phi_attr_static,
    phi_pres_static,
    phi_attr,
    phi_pres,
    three_signal_matrix_static,
)
from attrhc.decompose.schema import AttrType, EntitySubGoal, TimeSubGoal, GeoSubGoal


def _entry(query: str, q_emb: np.ndarray, entity: str | None = None,
           has_time: bool = False) -> CacheEntry:
    e = CacheEntry(query=query, answer="x", query_embedding=q_emb)
    if entity:
        e.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value=entity, embedding=np.ones(4, dtype=np.float32), raw_text=entity),
        )
    if has_time:
        e.add_attribute(
            AttrType.TIME,
            AttrPayload(value=(1.0, 2.0), embedding=np.zeros(1, dtype=np.float32), raw_text="2020"),
        )
    return e


# ── omega_static ──────────────────────────────────────────────────────────────

def test_omega_static_returns_half_when_no_centroid():
    e = _entry("q", np.array([1.0, 0.0], dtype=np.float32))
    assert omega_static(e, centroid=None) == 0.5


def test_omega_static_perfect_alignment():
    emb = np.array([1.0, 0.0], dtype=np.float32)
    e = _entry("q", emb)
    assert omega_static(e, centroid=emb, B=10) == 1.0


def test_omega_static_orthogonal():
    e = _entry("q", np.array([1.0, 0.0], dtype=np.float32))
    centroid = np.array([0.0, 1.0], dtype=np.float32)
    assert omega_static(e, centroid=centroid, B=10) == 0.5


def test_omega_static_anti_parallel():
    emb = np.array([1.0, 0.0], dtype=np.float32)
    centroid = np.array([-1.0, 0.0], dtype=np.float32)
    e = _entry("q", emb)
    # cos=-1.0 → (1-1)/2=0.0 → binned to 0.0
    assert omega_static(e, centroid=centroid, B=10) == 0.0


def test_omega_live_query_perfect_alignment():
    emb = np.array([1.0, 0.0], dtype=np.float32)
    e = _entry("q", emb)
    # cos(emb, emb)=1.0 → plateau-binned to 1.0
    assert omega(e, emb, B=10) == 1.0


# ── phi_attr_static ────────────────────────────────────────────────────────────

def test_phi_attr_static_empty_buckets():
    e = _entry("q", np.ones(4, dtype=np.float32))
    assert phi_attr_static(e) == 0.0


def test_phi_attr_static_one_bucket():
    e = _entry("q", np.ones(4, dtype=np.float32), entity="Apple")
    assert abs(phi_attr_static(e) - 0.25) < 1e-9


def test_phi_attr_static_two_buckets():
    e = _entry("q", np.ones(4, dtype=np.float32), entity="Apple", has_time=True)
    assert abs(phi_attr_static(e) - 0.5) < 1e-9


# ── phi_pres_static ────────────────────────────────────────────────────────────

def test_phi_pres_static_short_query():
    e = _entry("What is", np.ones(2, dtype=np.float32))
    assert phi_pres_static(e) == 0.0


def test_phi_pres_static_rich_query():
    e = _entry("photosynthesis chlorophyll sunlight carbon dioxide oxygen glucose water temperature", np.ones(2, dtype=np.float32))
    assert phi_pres_static(e) == 1.0


def test_phi_pres_static_partial():
    e = _entry("apple google amazon microsoft", np.ones(2, dtype=np.float32))
    val = phi_pres_static(e)
    assert 0.0 < val <= 1.0


# ── phi_attr (dynamic, with sub-goals) ────────────────────────────────────────

def test_phi_attr_dynamic_entity_covered():
    e = _entry("q", np.ones(4, dtype=np.float32), entity="Apple")
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    assert phi_attr(e, [sg]) == 1.0


def test_phi_attr_dynamic_entity_missing():
    e = _entry("q", np.ones(4, dtype=np.float32))
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    assert phi_attr(e, [sg]) == 0.0


def test_phi_attr_dynamic_empty_subgoals():
    e = _entry("q", np.ones(4, dtype=np.float32))
    assert phi_attr(e, []) == 1.0


def test_phi_attr_dynamic_category_subgoal():
    e = _entry("q", np.ones(4, dtype=np.float32))
    e.add_attribute(
        AttrType.CATEGORY,
        AttrPayload(value="sports", embedding=np.ones(4, dtype=np.float32), raw_text="sports"),
    )
    sg = EntitySubGoal(type=AttrType.CATEGORY, value="sports")
    assert phi_attr(e, [sg]) == 1.0


# ── phi_pres (dynamic, with key terms) ────────────────────────────────────────

def test_phi_pres_dynamic_term_present():
    e = _entry("What year was Apple founded?", np.ones(4, dtype=np.float32))
    assert phi_pres(e, ["apple"]) == 1.0


def test_phi_pres_dynamic_term_missing():
    e = _entry("What year was Google founded?", np.ones(4, dtype=np.float32))
    assert phi_pres(e, ["apple"]) == 0.0


def test_phi_pres_dynamic_empty_terms():
    e = _entry("q", np.ones(4, dtype=np.float32))
    assert phi_pres(e, []) == 1.0


# ── three_signal_matrix_static ────────────────────────────────────────────────

def test_three_signal_matrix_shape():
    emb = np.array([1.0, 0.0], dtype=np.float32)
    entries = [_entry("q1", emb, entity="Apple"), _entry("q2", emb)]
    mat = three_signal_matrix_static(entries, centroid=None)
    assert mat.shape == (2, 3)
    assert (mat >= 0.0).all() and (mat <= 1.0).all()


def test_three_signal_matrix_empty():
    mat = three_signal_matrix_static([], centroid=None)
    assert mat.shape == (0, 3)


def test_three_signal_matrix_with_centroid():
    emb = np.array([1.0, 0.0], dtype=np.float32)
    entries = [_entry("q1 apple entity", emb, entity="Apple")]
    mat = three_signal_matrix_static(entries, centroid=emb)
    assert mat.shape == (1, 3)
    # omega_static with centroid=emb should be 1.0 (perfect alignment)
    assert mat[0, 0] == 1.0


# ── SkylineMaintainer with three-signal (regression tests added ahead of Task 2) ──

def test_skyline_maintainer_returns_all_when_under_limit():
    from attrhc.cache.skyline.maintainer import SkylineMaintainer
    maint = SkylineMaintainer(max_size=100)
    emb = np.array([1.0, 0.0], dtype=np.float32)
    entries = [_entry(f"q{i}", emb) for i in range(5)]
    kept = maint.maybe_dropout(entries)
    assert len(kept) == 5


def test_attrhc_dropout_pareto_mode():
    """AttrHC in pareto mode prunes to max_capacity via three-signal Pareto dropout."""
    from attrhc.cache.attrhc import AttrHC
    cache = AttrHC(max_capacity=3)
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for i in range(10):
        e = CacheEntry(
            query=f"q{i} entity word{i}",
            answer=f"a{i}",
            query_embedding=emb,
        )
        cache.insert(e)
    assert len(cache.entries) <= 3
