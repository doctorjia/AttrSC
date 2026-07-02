from __future__ import annotations

import numpy as np
import pytest

from experiments.gptcache_wrapper import GPTCacheWrapper


def test_insert_and_hit():
    """Identical question should hit with score ≈ 1.0."""
    cache = GPTCacheWrapper(capacity=10, threshold=0.85)
    cache.insert("Who directed Inception?", "Christopher Nolan")
    result = cache.lookup("Who directed Inception?")
    assert result is not None
    answer, score = result
    assert answer == "Christopher Nolan"
    assert score > 0.99


def test_miss_returns_none():
    """Completely unrelated question must miss."""
    cache = GPTCacheWrapper(capacity=10, threshold=0.85)
    cache.insert("Who directed Inception?", "Christopher Nolan")
    result = cache.lookup("What is the capital of Brazil?")
    assert result is None


def test_stats_tracked():
    cache = GPTCacheWrapper(capacity=10, threshold=0.85)
    cache.insert("Who directed Inception?", "Christopher Nolan")
    cache.lookup("Who directed Inception?")   # hit
    cache.lookup("What is the capital of Brazil?")  # miss
    assert cache.hits == 1
    assert cache.misses == 1
    assert cache.inserts == 1
    assert abs(cache.hit_rate - 0.5) < 1e-6


def test_capacity_eviction():
    """Oldest entry is evicted when capacity exceeded (FIFO)."""
    cache = GPTCacheWrapper(capacity=2, threshold=0.85)
    cache.insert("Question alpha", "Answer alpha")
    cache.insert("Question beta", "Answer beta")
    cache.insert("Question gamma", "Answer gamma")  # evicts alpha
    assert len(cache._queries) == 2
    assert "Question alpha" not in cache._queries
    assert "Question beta" in cache._queries
    assert "Question gamma" in cache._queries


def test_reset_clears_state():
    cache = GPTCacheWrapper(capacity=10, threshold=0.85)
    cache.insert("Who directed Inception?", "Christopher Nolan")
    cache.lookup("Who directed Inception?")
    cache.reset()
    assert cache._embs == []
    assert cache.hits == 0
    assert cache.misses == 0
    assert cache.inserts == 0


def test_best_match_below_threshold():
    """best_match returns best regardless of threshold."""
    cache = GPTCacheWrapper(capacity=10, threshold=0.99)  # strict threshold
    cache.insert("Who directed Inception?", "Christopher Nolan")
    result = cache.best_match("Who is the director of Inception?")
    assert result is not None
    answer, cosine, matched_q = result
    assert answer == "Christopher Nolan"
    assert 0.5 < cosine < 0.99
    assert matched_q == "Who directed Inception?"


def test_high_cosine_different_year():
    """Same question structure with different year: cosine > 0.85 (the FP trap)."""
    cache = GPTCacheWrapper(capacity=10, threshold=0.85)
    cache.insert(
        "Who won the Oscar for Best Picture in 2019?",
        "Green Book"
    )
    result = cache.lookup("Who won the Oscar for Best Picture in 2020?")
    # cosine ≈ 0.91 → hits despite different year → false positive
    assert result is not None
    answer, score = result
    assert answer == "Green Book"   # WRONG answer, but cache returns it
    assert score > 0.85


def test_exp_motive_fp_importable():
    """exp_motive_fp.py was moved to deprecated/experiments/ on 2026-06-12
    (consolidation: v5 + cache_eviction_theory + retrieval_theory are
    source of truth). The import path is updated accordingly."""
    import importlib
    mod = importlib.import_module("deprecated.experiments.exp_motive_fp")
    assert hasattr(mod, "classify_mismatch")
    assert hasattr(mod, "run_fp_analysis")
    assert hasattr(mod, "main")
