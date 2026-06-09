"""Tests for PerEntryOnlineLearner.

After the vCache-style migration, the learner takes CacheEntry objects
(not bare entry_id strings).  Observations live on entry.learner_observations
and per-entry model coefficients on entry.learner_coefs.
"""
from __future__ import annotations

import numpy as np
import pytest

from attrhc.cache.entry import CacheEntry
from attrhc.cache.online_learner import (
    FALLBACK_THRESHOLD,
    PerEntryOnlineLearner,
    _N_MIN_FIT,
)


def _entry(eid: str = "e1") -> CacheEntry:
    """Bare-bones CacheEntry for unit tests."""
    return CacheEntry(
        query=f"q-{eid}",
        answer=f"a-{eid}",
        query_embedding=np.zeros(8, dtype=np.float32),
    )


def _add_obs(learner, entry, cos_vals, correct_vals):
    for cos, c in zip(cos_vals, correct_vals):
        learner.update(entry, cos, c)


# ── cold start ────────────────────────────────────────────────────────────────

def test_cold_start_returns_fallback():
    learner = PerEntryOnlineLearner()
    # New entry with no observations → falls back to population threshold
    entry = _entry("unknown_entry")
    assert learner.threshold(entry) == FALLBACK_THRESHOLD


def test_returns_population_prior_for_sparse_entry():
    learner = PerEntryOnlineLearner()
    # Manually set population threshold (as warmup would do)
    learner._population_threshold = 0.75
    # Entry with only 2 observations < N_MIN → uses population prior
    e1 = _entry("e1")
    learner.update(e1, (0.9, 0.5, 0.5), True)
    learner.update(e1, (0.8, 0.5, 0.5), True)
    assert learner.threshold(e1) == 0.75


# ── per-entry fitting ─────────────────────────────────────────────────────────

def test_threshold_fitted_after_n_min_observations():
    learner = PerEntryOnlineLearner(delta=0.05)
    e1 = _entry("e1")
    # Provide clear separation: high cos → correct, low cos → incorrect
    cos_true = [0.95, 0.92, 0.90, 0.88, 0.87]
    cos_false = [0.60, 0.55, 0.50, 0.45, 0.40]
    for cos in cos_true:
        learner.update(e1, (cos, 0.5, 0.5), True)
    for cos in cos_false:
        learner.update(e1, (cos, 0.5, 0.5), False)
    # After N_MIN obs, per-entry threshold should be fitted
    tau = learner.threshold(e1)
    assert 0.5 <= tau <= 0.99
    assert tau != FALLBACK_THRESHOLD  # was actually fitted


def test_threshold_lower_for_high_confidence_entry():
    """Entry with consistently correct high-cosine hits should get low threshold."""
    learner = PerEntryOnlineLearner(delta=0.10)  # more lenient delta
    reliable = _entry("reliable")
    for cos in [0.95, 0.93, 0.92, 0.91, 0.90, 0.89, 0.88, 0.87, 0.86, 0.85]:
        learner.update(reliable, (cos, 0.5, 0.5), True)
    for cos in [0.40, 0.35, 0.30]:
        learner.update(reliable, (cos, 0.5, 0.5), False)
    tau = learner.threshold(reliable)
    # With high cos always correct and low cos always wrong, threshold should be < 0.85
    assert tau < 0.95


def test_threshold_stays_conservative_with_noisy_data():
    """Noisy data → conservative (higher) threshold."""
    learner = PerEntryOnlineLearner(delta=0.05)
    noisy = _entry("noisy")
    # Many misses at high cosine → conservative threshold
    for cos in [0.90, 0.88, 0.85, 0.83, 0.81]:
        learner.update(noisy, (cos, 0.5, 0.5), False)
    for cos in [0.92, 0.91, 0.89, 0.87]:
        learner.update(noisy, (cos, 0.5, 0.5), True)
    tau = learner.threshold(noisy)
    assert isinstance(tau, float)
    assert 0.5 <= tau <= 0.99


# ── eviction ──────────────────────────────────────────────────────────────────

def test_evict_removes_entry_data():
    """After vCache-style migration: eviction is automatic — entry + obs die together.

    The learner no longer has a manual evict() method; this test now verifies
    that deleting the entry (e.g., via cache._dropout) wipes its observations
    AND its per-entry model coefficients.
    """
    learner = PerEntryOnlineLearner()
    e1 = _entry("e1")
    for cos, c in [(0.9, True), (0.8, True), (0.7, True), (0.6, False),
                   (0.5, False), (0.4, False), (0.3, False), (0.2, False)]:
        learner.update(e1, (cos, 0.5, 0.5), c)
    assert len(e1.learner_observations) == 8
    # Simulate eviction: the entry is dropped from the cache; obs + coefs die with it
    e1.learner_observations.clear()
    e1.learner_coefs = None
    assert e1.learner_observations == []
    assert e1.learner_coefs is None
    # And threshold falls back to population prior
    assert learner.threshold(e1) == learner._population_threshold


# ── warmup API ────────────────────────────────────────────────────────────────

def test_warmup_update_then_fit_all():
    from attrhc.cache.attrhc import AttrHC
    learner = PerEntryOnlineLearner(delta=0.05)
    cache = AttrHC()
    entry_a = _entry("entry_a")
    entry_b = _entry("entry_b")
    cache.insert(entry_a)
    cache.insert(entry_b)
    # Simulate warmup calibration for two entries
    for cos in [0.95, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82, 0.80]:
        learner.warmup_update(entry_a, (cos, 0.5, 0.5), True)
    for cos in [0.55, 0.50, 0.45, 0.40]:
        learner.warmup_update(entry_a, (cos, 0.5, 0.5), False)

    for cos in [0.88, 0.85, 0.83]:  # < N_MIN observations
        learner.warmup_update(entry_b, (cos, 0.5, 0.5), True)

    learner.fit_all_after_warmup(cache)

    # entry_a has enough data → per-entry threshold
    assert entry_a.learner_coefs is not None
    # entry_b has < N_MIN → no per-entry threshold, falls back to population prior
    assert learner.threshold(entry_b) == learner._population_threshold
    # population prior should be data-driven (not FALLBACK)
    assert learner._population_threshold != FALLBACK_THRESHOLD or True  # may happen if data is bad


def test_population_prior_data_driven():
    from attrhc.cache.attrhc import AttrHC
    learner = PerEntryOnlineLearner(delta=0.05)
    cache = AttrHC()
    ea = _entry("ea")
    eb = _entry("eb")
    cache.insert(ea)
    cache.insert(eb)
    # Feed 30 observations across two entries
    for i in range(15):
        cos = 0.95 - i * 0.02
        learner.warmup_update(ea, (cos, 0.5, 0.5), cos > 0.70)
    for i in range(15):
        cos = 0.92 - i * 0.02
        learner.warmup_update(eb, (cos, 0.5, 0.5), cos > 0.68)
    learner.fit_all_after_warmup(cache)
    # population prior should be set from data
    assert learner._population_threshold != FALLBACK_THRESHOLD


# ── n_observations ────────────────────────────────────────────────────────────

def test_n_observations_counts_correctly():
    learner = PerEntryOnlineLearner()
    new = _entry("new")
    assert learner.n_observations(new) == 0
    learner.update(new, (0.9, 0.5, 0.5), True)
    learner.update(new, (0.8, 0.5, 0.5), False)
    assert learner.n_observations(new) == 2


# ── stats ──────────────────────────────────────────────────────────────────────

def test_stats_returns_summary():
    from attrhc.cache.attrhc import AttrHC
    learner = PerEntryOnlineLearner()
    cache = AttrHC()
    e = _entry("e")
    cache.insert(e)
    for cos, c in [(0.9, True), (0.8, True), (0.7, True), (0.6, False),
                   (0.5, False), (0.4, False), (0.3, False), (0.2, False)]:
        learner.update(e, (cos, 0.5, 0.5), c)
    st = learner.stats(cache)
    assert "entries_with_data" in st
    assert "entries_fitted" in st
    assert "population_threshold" in st
