import math, time
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry
from attrhc.decompose.schema import AttrType
from attrhc.cache.eviction import eviction_score, evict_to_capacity


def _entry(priority="derived", last_hit_offset=0, hit_count=0, entry_id=None,
           tier2_exposure_count=0, tier2_cos_sum=0.0, types_covered=None):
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
