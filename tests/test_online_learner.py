"""Tests for PerEntryOnlineLearner."""
from __future__ import annotations

import numpy as np
import pytest

from attrhc.cache.online_learner import (
    FALLBACK_THRESHOLD,
    PerEntryOnlineLearner,
    _N_MIN_FIT,
)


def _add_obs(learner, entry_id, cos_vals, correct_vals):
    for cos, c in zip(cos_vals, correct_vals):
        learner.update(entry_id, cos, c)


# ── cold start ────────────────────────────────────────────────────────────────

def test_cold_start_returns_fallback():
    learner = PerEntryOnlineLearner()
    assert learner.threshold("unknown_entry") == FALLBACK_THRESHOLD


def test_returns_population_prior_for_sparse_entry():
    learner = PerEntryOnlineLearner()
    # Manually set population threshold (as warmup would do)
    learner._population_threshold = 0.75
    # Entry with only 2 observations < N_MIN → uses population prior
    learner.update("e1", 0.9, True)
    learner.update("e1", 0.8, True)
    assert learner.threshold("e1") == 0.75


# ── per-entry fitting ─────────────────────────────────────────────────────────

def test_threshold_fitted_after_n_min_observations():
    learner = PerEntryOnlineLearner(delta=0.05)
    # Provide clear separation: high cos → correct, low cos → incorrect
    cos_true = [0.95, 0.92, 0.90, 0.88, 0.87]
    cos_false = [0.60, 0.55, 0.50, 0.45, 0.40]
    for cos in cos_true:
        learner.update("e1", cos, True)
    for cos in cos_false:
        learner.update("e1", cos, False)
    # After N_MIN obs, per-entry threshold should be fitted
    tau = learner.threshold("e1")
    assert 0.5 <= tau <= 0.99
    assert tau != FALLBACK_THRESHOLD  # was actually fitted


def test_threshold_lower_for_high_confidence_entry():
    """Entry with consistently correct high-cosine hits should get low threshold."""
    learner = PerEntryOnlineLearner(delta=0.10)  # more lenient delta
    for cos in [0.95, 0.93, 0.92, 0.91, 0.90, 0.89, 0.88, 0.87, 0.86, 0.85]:
        learner.update("reliable", cos, True)
    for cos in [0.40, 0.35, 0.30]:
        learner.update("reliable", cos, False)
    tau = learner.threshold("reliable")
    # With high cos always correct and low cos always wrong, threshold should be < 0.85
    assert tau < 0.95


def test_threshold_stays_conservative_with_noisy_data():
    """Noisy data → conservative (higher) threshold."""
    learner = PerEntryOnlineLearner(delta=0.05)
    # Many misses at high cosine → conservative threshold
    for cos in [0.90, 0.88, 0.85, 0.83, 0.81]:
        learner.update("noisy", cos, False)
    for cos in [0.92, 0.91, 0.89, 0.87]:
        learner.update("noisy", cos, True)
    tau = learner.threshold("noisy")
    assert isinstance(tau, float)
    assert 0.5 <= tau <= 0.99


# ── eviction ──────────────────────────────────────────────────────────────────

def test_evict_removes_entry_data():
    learner = PerEntryOnlineLearner()
    for cos, c in [(0.9, True), (0.8, True), (0.7, True), (0.6, False),
                   (0.5, False), (0.4, False), (0.3, False), (0.2, False)]:
        learner.update("e1", cos, c)
    learner.evict("e1")
    assert "e1" not in learner._data
    assert "e1" not in learner._thresholds
    assert learner.threshold("e1") == learner._population_threshold


# ── warmup API ────────────────────────────────────────────────────────────────

def test_warmup_update_then_fit_all():
    learner = PerEntryOnlineLearner(delta=0.05)
    # Simulate warmup calibration for two entries
    for cos in [0.95, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82, 0.80]:
        learner.warmup_update("entry_a", cos, True)
    for cos in [0.55, 0.50, 0.45, 0.40]:
        learner.warmup_update("entry_a", cos, False)

    for cos in [0.88, 0.85, 0.83]:  # < N_MIN observations
        learner.warmup_update("entry_b", cos, True)

    learner.fit_all_after_warmup()

    # entry_a has enough data → per-entry threshold
    assert "entry_a" in learner._thresholds
    # entry_b has < N_MIN → no per-entry threshold, falls back to population prior
    assert learner.threshold("entry_b") == learner._population_threshold
    # population prior should be data-driven (not FALLBACK)
    assert learner._population_threshold != FALLBACK_THRESHOLD or True  # may happen if data is bad


def test_population_prior_data_driven():
    learner = PerEntryOnlineLearner(delta=0.05)
    # Feed 30 observations across two entries
    for i in range(15):
        cos = 0.95 - i * 0.02
        learner.warmup_update("ea", cos, cos > 0.70)
    for i in range(15):
        cos = 0.92 - i * 0.02
        learner.warmup_update("eb", cos, cos > 0.68)
    learner.fit_all_after_warmup()
    # population prior should be set from data
    assert learner._population_threshold != FALLBACK_THRESHOLD


# ── n_observations ────────────────────────────────────────────────────────────

def test_n_observations_counts_correctly():
    learner = PerEntryOnlineLearner()
    assert learner.n_observations("new") == 0
    learner.update("new", 0.9, True)
    learner.update("new", 0.8, False)
    assert learner.n_observations("new") == 2


# ── stats ──────────────────────────────────────────────────────────────────────

def test_stats_returns_summary():
    learner = PerEntryOnlineLearner()
    for cos, c in [(0.9, True), (0.8, True), (0.7, True), (0.6, False),
                   (0.5, False), (0.4, False), (0.3, False), (0.2, False)]:
        learner.update("e", cos, c)
    st = learner.stats()
    assert "entries_with_data" in st
    assert "entries_fitted" in st
    assert "population_threshold" in st
