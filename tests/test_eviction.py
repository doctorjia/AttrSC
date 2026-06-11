import math, time
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry
from attrhc.decompose.schema import AttrType
from attrhc.cache.eviction import eviction_score, evict_to_capacity


def _entry(priority="derived", last_hit_offset=0, hit_count=0, entry_id=None,
           tier2_exposure_count=0, tier2_cos_sum=0.0):
    e = CacheEntry(
        query="q", answer="a",
        query_embedding=np.ones(8, dtype=np.float32),
    )
    e.last_hit_at = time.time() - last_hit_offset
    e.hit_count = hit_count
    e.priority = priority
    e.tier2_exposure_count = tier2_exposure_count
    e.tier2_cos_sum = tier2_cos_sum
    if entry_id:
        e.entry_id = entry_id
    return e


def test_new_fields_exist():
    e = CacheEntry(query="q", answer="a", query_embedding=np.ones(8, dtype=np.float32))
    assert hasattr(e, "tier2_exposure_count")
    assert hasattr(e, "tier2_cos_sum")
    assert e.tier2_exposure_count == 0
    assert e.tier2_cos_sum == 0.0


def test_eviction_score_cold_start_neutral():
    """New entry (no observations) gets utility=0.5*0.5=0.25, score in (0,1.5)."""
    e = _entry()
    score = eviction_score(e, global_lookup_count=10, cache_type_counts={},
                           total_entries=5, now=time.time())
    assert 0.0 < score < 1.5


def test_eviction_score_high_utility_beats_low():
    now = time.time()
    e_good = _entry(tier2_exposure_count=8, tier2_cos_sum=7.2)  # avg_cos=0.9, pass_rate=0.8
    e_bad  = _entry(tier2_exposure_count=8, tier2_cos_sum=3.2)  # avg_cos=0.4, pass_rate=0.8
    s_good = eviction_score(e_good, global_lookup_count=10, cache_type_counts={},
                            total_entries=5, now=now)
    s_bad  = eviction_score(e_bad,  global_lookup_count=10, cache_type_counts={},
                            total_entries=5, now=now)
    assert s_good > s_bad


def test_original_bonus_beats_derived():
    now = time.time()
    e_orig    = _entry(priority="original")
    e_derived = _entry(priority="derived")
    s_orig    = eviction_score(e_orig,    global_lookup_count=0, cache_type_counts={},
                               total_entries=2, now=now, delta=1.0)
    s_derived = eviction_score(e_derived, global_lookup_count=0, cache_type_counts={},
                               total_entries=2, now=now, delta=1.0)
    assert s_orig > s_derived


def test_evict_to_capacity_removes_worst():
    e_keep = _entry(tier2_exposure_count=10, tier2_cos_sum=9.0, entry_id="keep")
    e_evict = _entry(tier2_exposure_count=10, tier2_cos_sum=1.0,
                     last_hit_offset=9999, entry_id="evict")
    entries = {"keep": e_keep, "evict": e_evict}
    to_remove = evict_to_capacity(entries, max_capacity=1, global_lookup_count=10)
    assert to_remove == {"evict"}


def test_evict_to_capacity_no_op_when_under():
    entries = {"a": _entry(entry_id="a"), "b": _entry(entry_id="b")}
    assert evict_to_capacity(entries, max_capacity=5, global_lookup_count=0) == set()


def test_diversity_bonus_increases_score():
    """Entry covering a rare type gets higher score due to diversity bonus."""
    from attrhc.cache.entry import AttributeBucket, AttrPayload
    now = time.time()
    e = _entry()
    # Give entry an ENTITY bucket so types_covered() returns {AttrType.ENTITY}
    bucket = AttributeBucket(attr_type=AttrType.ENTITY)
    bucket.add(AttrPayload(value="X", embedding=np.zeros(8, dtype=np.float32)))
    e.buckets[AttrType.ENTITY] = bucket

    # rare type: only 1 out of 10 entries covers ENTITY → rarity ≈ 0.9
    cache_type_counts = {AttrType.ENTITY: 1}
    total_entries = 10

    score_with_diversity = eviction_score(
        e, global_lookup_count=0, cache_type_counts=cache_type_counts,
        total_entries=total_entries, now=now, gamma=0.2
    )
    score_no_diversity = eviction_score(
        e, global_lookup_count=0, cache_type_counts={},
        total_entries=0, now=now, gamma=0.2
    )
    assert score_with_diversity > score_no_diversity
