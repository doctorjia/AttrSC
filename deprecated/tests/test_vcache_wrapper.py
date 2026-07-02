from __future__ import annotations

import pytest

from baselines.vcache import VCacheWrapper


# ── helpers ───────────────────────────────────────────────────────────────────

def _static(capacity: int = 20, threshold: float = 0.85) -> VCacheWrapper:
    return VCacheWrapper(capacity=capacity, policy="static", threshold=threshold)


def _verified(capacity: int = 0, delta: float = 0.02) -> VCacheWrapper:
    return VCacheWrapper(capacity=capacity, policy="verified", delta=delta)


# ── static policy: basic correctness ─────────────────────────────────────────

def test_static_insert_and_hit():
    """Paraphrase of warmup query must hit in static mode."""
    cache = _static()
    cache.insert("Who directed Inception?", "Christopher Nolan")
    result = cache.lookup("Who directed the film Inception?", "Christopher Nolan")
    assert result is not None
    answer, score = result
    assert answer == "Christopher Nolan"
    assert score == 1.0  # sentinel — vCache does not expose raw score


def test_static_miss_unrelated():
    """Completely unrelated query must miss in static mode."""
    cache = _static()
    cache.insert("Who directed Inception?", "Christopher Nolan")
    result = cache.lookup("What is the capital of Brazil?", "Brasília")
    assert result is None


def test_static_stats_tracked():
    cache = _static()
    cache.insert("Who directed Inception?", "Christopher Nolan")
    cache.lookup("Who directed the film Inception?", "Christopher Nolan")   # hit
    cache.lookup("What is the capital of Brazil?", "Brasília")              # miss
    assert cache.hits == 1
    assert cache.misses == 1
    assert cache.inserts == 1
    assert abs(cache.hit_rate - 0.5) < 1e-6


def test_size_matches_inserts():
    cache = _static()
    assert cache.size == 0
    cache.insert("What is photosynthesis?", "Conversion of light to energy")
    assert cache.size == 1
    cache.insert("What is osmosis?", "Movement of water across a membrane")
    assert cache.size == 2


def test_reset_clears_state():
    cache = _static()
    cache.insert("Who directed Inception?", "Christopher Nolan")
    cache.lookup("Who directed the film Inception?", "Christopher Nolan")
    cache.reset()
    assert cache.size == 0
    assert cache.hits == 0
    assert cache.misses == 0
    assert cache.inserts == 0
    # After reset, the same lookup should miss (empty cache)
    result = cache.lookup("Who directed the film Inception?", "Christopher Nolan")
    assert result is None


def test_capacity_wiring():
    """capacity=0 → NoEvictionPolicy; capacity>0 → FIFOEvictionPolicy with correct max_size."""
    from vcache.vcache_core.cache.eviction_policy.strategies.no_eviction import NoEvictionPolicy
    from vcache.vcache_core.cache.eviction_policy.strategies.fifo import FIFOEvictionPolicy

    unlimited = _static(capacity=0)
    assert isinstance(unlimited._vcache.vcache_config.eviction_policy, NoEvictionPolicy)

    bounded = _static(capacity=50)
    policy = bounded._vcache.vcache_config.eviction_policy
    assert isinstance(policy, FIFOEvictionPolicy)
    assert policy.max_size == 50
    # eviction_percentage must be large enough to evict ≥1 item (handles small capacities)
    assert int(policy.max_size * policy.eviction_percentage) >= 1


# ── verified policy: ramp-up behaviour ───────────────────────────────────────

def test_verified_rampup_six_misses():
    """VerifiedDecisionPolicy needs ≥6 total observations before first exploit.

    The warmup insert() counts as observation 1.  So 5 explore queries complete
    the required 6, and the 6th query (or later) should hit (EXPLOIT).
    We insert one topic then send 8 paraphrases and verify ≥5 misses before hits.
    """
    cache = _verified()
    original = "Who invented the telephone?"
    answer = "Alexander Graham Bell"
    cache.insert(original, answer)  # observation 1

    paraphrases = [
        "Who is the inventor of the telephone?",
        "Who created the telephone?",
        "Who first invented the telephone?",
        "Who developed the telephone?",
        "The telephone was invented by whom?",
        "Who made the first telephone?",
        "Who is credited with inventing the telephone?",
        "Which person invented the telephone?",
    ]

    misses = 0
    hits = 0
    for para in paraphrases:
        result = cache.lookup(para, answer)
        if result is None:
            misses += 1
        else:
            hits += 1

    # Insert = obs 1; 5 explores = obs 2–6; exploit starts at obs 7+
    assert misses >= 5, f"Expected ≥5 misses during ramp-up, got {misses}"
    assert hits >= 1, f"Expected ≥1 hit after ramp-up, got {hits}"


# ── best_match unsupported ────────────────────────────────────────────────────

def test_best_match_raises():
    cache = _static()
    cache.insert("Who directed Inception?", "Christopher Nolan")
    with pytest.raises(NotImplementedError):
        cache.best_match("Who directed Inception?")
