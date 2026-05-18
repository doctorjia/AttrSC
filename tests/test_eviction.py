"""Tests for confidence-weighted LRU eviction."""
import time
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry
from attrhc.cache.eviction import eviction_priority, evict_to_capacity


def _entry(confidence=0.5, last_hit_offset_sec=0, entry_id=None):
    e = CacheEntry(
        query="q", answer="a",
        query_embedding=np.ones(768, dtype=np.float32),
        confidence=confidence,
    )
    e.last_hit_at = time.time() - last_hit_offset_sec
    if entry_id:
        e.entry_id = entry_id
    return e


def test_older_entry_lower_priority():
    now = time.time()
    e_old = _entry(confidence=0.5, last_hit_offset_sec=1000)
    e_new = _entry(confidence=0.5, last_hit_offset_sec=10)
    p_old = eviction_priority(e_old, now)
    p_new = eviction_priority(e_new, now)
    assert p_old < p_new  # older → evict first


def test_higher_confidence_higher_priority():
    now = time.time()
    e_low = _entry(confidence=0.1, last_hit_offset_sec=100)
    e_high = _entry(confidence=0.9, last_hit_offset_sec=100)
    p_low = eviction_priority(e_low, now)
    p_high = eviction_priority(e_high, now)
    assert p_high > p_low  # higher conf → harder to evict


def test_evict_to_capacity_removes_lowest_priority():
    e_keep1 = _entry(confidence=0.9, last_hit_offset_sec=10, entry_id="keep1")
    e_keep2 = _entry(confidence=0.8, last_hit_offset_sec=20, entry_id="keep2")
    e_evict = _entry(confidence=0.1, last_hit_offset_sec=500, entry_id="evict")
    entries = {"keep1": e_keep1, "keep2": e_keep2, "evict": e_evict}
    to_remove = evict_to_capacity(entries, max_capacity=2)
    assert "evict" in to_remove
    assert len(to_remove) == 1


def test_evict_to_capacity_no_action_when_under_limit():
    entries = {"a": _entry(entry_id="a"), "b": _entry(entry_id="b")}
    to_remove = evict_to_capacity(entries, max_capacity=5)
    assert to_remove == set()
