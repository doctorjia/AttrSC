"""Confidence-weighted LRU eviction for AttrHC v2.

eviction_priority(E_i) = -age + alpha * confidence * LAMBDA

Entries with lower priority are evicted first when the cache exceeds capacity.
This is completely independent of the skyline retrieval mechanism.
"""
from __future__ import annotations

import time

from .entry import CacheEntry

# Scale factor so confidence boost is meaningful relative to typical age values
_LAMBDA = 3600.0  # 1 hour equivalent boost per unit confidence


def eviction_priority(entry: CacheEntry, now: float, alpha: float = 0.3) -> float:
    """Return priority score. Lower = evict sooner."""
    age = max(0.0, now - entry.last_hit_at)
    return -age + alpha * entry.confidence * _LAMBDA


def evict_to_capacity(
    entries: dict[str, CacheEntry],
    max_capacity: int,
    *,
    alpha: float = 0.3,
) -> set[str]:
    """Return entry_ids to remove so len(entries) - |removed| <= max_capacity.

    Removes entries with the lowest eviction_priority first.
    """
    n_excess = len(entries) - max_capacity
    if n_excess <= 0:
        return set()
    now = time.time()
    ranked = sorted(entries.values(), key=lambda e: eviction_priority(e, now, alpha))
    return {e.entry_id for e in ranked[:n_excess]}
