"""Confidence-weighted LRU eviction for AttrHC v2.

eviction_priority(E_i) = -age + alpha * confidence * LAMBDA + priority_bonus

Entries with lower priority are evicted first when the cache exceeds capacity.
This is completely independent of the skyline retrieval mechanism.

v7-main redesign: `priority` field on CacheEntry ('original' | 'derived').
'original' entries get a large positive bonus so they're evicted last when the
cache is overloaded with derived entries (paraphrase / hard_neg).
"""
from __future__ import annotations

import time

from .entry import CacheEntry

# Scale factor so confidence boost is meaningful relative to typical age values
_LAMBDA = 3600.0  # 1 hour equivalent boost per unit confidence

# v7-main: bonus applied to 'original' entries so derived entries evict first.
# Sized at 24h-equivalent so original entries survive one full day of
# derived-injection pressure (200 originals vs 2400 derived → still all originals
# remain after 200-entry cap is reached and only 200 derived can be retained).
_ORIGINAL_BONUS = 24.0 * _LAMBDA  # ~24h equivalent boost


def eviction_priority(entry: CacheEntry, now: float, alpha: float = 0.3) -> float:
    """Return priority score. Lower = evict sooner.

    v7-main: 'original' entries get +24h boost so 'derived' (paraphrase/hn)
    is evicted first under capacity pressure. The bonus is large enough that
    even an old (low-recency) original is preferred to a brand-new derived.
    """
    age = max(0.0, now - entry.last_hit_at)
    bonus = _ORIGINAL_BONUS if getattr(entry, "priority", "derived") == "original" else 0.0
    return -age + alpha * entry.confidence * _LAMBDA + bonus


def evict_to_capacity(
    entries: dict[str, CacheEntry],
    max_capacity: int,
    *,
    alpha: float = 0.3,
) -> set[str]:
    """Return entry_ids to remove so len(entries) - |removed| <= max_capacity.

    Removes entries with the lowest eviction_priority first.
    'original' entries are biased to stay (priority bonus) so 'derived'
    entries are evicted first when capacity is exceeded.
    """
    n_excess = len(entries) - max_capacity
    if n_excess <= 0:
        return set()
    now = time.time()
    ranked = sorted(entries.values(), key=lambda e: eviction_priority(e, now, alpha))
    return {e.entry_id for e in ranked[:n_excess]}
