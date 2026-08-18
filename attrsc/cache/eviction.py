"""Lookup-aligned eviction for AttrSC.

score(e) = utility(e) * recency(e) + diversity_bonus(e) + original_bonus(e)

  utility    = tier1_pass_rate * avg_tier2_cos  (both from online Tier-1/2 stats)
  recency    = exp(-lambda * age / (1 + log(1 + hit_count)))
  diversity  = gamma * max rarity(t) over covered attr types
  original   = delta if entry.priority == 'original' else 0

Lower score → evicted first.
"""
from __future__ import annotations

import math
import random
import time

from .entry import CacheEntry


def eviction_score(
    entry: CacheEntry,
    global_lookup_count: int,
    cache_type_counts: dict,
    total_entries: int,
    *,
    now: float,
    gamma: float = 0.2,
    delta: float = 1.0,
    decay_lambda: float = 1e-4,
) -> float:
    """Return retention score. Higher = keep longer."""
    # utility: tier1_pass_rate * avg_tier2_cos
    if entry.tier2_exposure_count > 0:
        tier1_pass_rate = min(1.0, entry.tier2_exposure_count / max(global_lookup_count, 1))
        avg_cos = entry.tier2_cos_sum / entry.tier2_exposure_count
    else:
        tier1_pass_rate = avg_cos = 0.5
    utility = tier1_pass_rate * avg_cos

    # recency: hit-weighted exponential decay
    age = max(0.0, now - entry.last_hit_at)
    recency = math.exp(-decay_lambda * age / (1.0 + math.log1p(entry.hit_count)))

    # diversity: rarity of entry's rarest covered attr type
    types = entry.types_covered()
    if total_entries > 0 and types:
        rarity = max(
            1.0 - cache_type_counts.get(t, 0) / total_entries
            for t in types
        )
    else:
        rarity = 0.0

    original_bonus = delta if getattr(entry, "priority", "derived") == "original" else 0.0

    return utility * recency + gamma * rarity + original_bonus


def evict_to_capacity(
    entries: dict[str, CacheEntry],
    max_capacity: int,
    *,
    global_lookup_count: int,
    gamma: float = 0.2,
    delta: float = 1.0,
    decay_lambda: float = 1e-4,
    policy: str = "lookup_aligned",
) -> set[str]:
    """Return entry_ids to remove so len(entries) - |removed| <= max_capacity."""
    n_excess = len(entries) - max_capacity
    if n_excess <= 0:
        return set()

    policy = policy.replace("-", "_").lower()
    if policy in {"lookup", "lookup_aligned", "attrsc"}:
        policy = "lookup_aligned"
    valid = {"lookup_aligned", "fifo", "lru", "lfu", "random"}
    if policy not in valid:
        raise ValueError(f"Unknown eviction policy: {policy!r}; expected one of {sorted(valid)}")

    if policy == "fifo":
        ranked = sorted(entries.values(), key=lambda e: (e.created_at, e.entry_id))
        return {e.entry_id for e in ranked[:n_excess]}
    if policy == "lru":
        ranked = sorted(entries.values(), key=lambda e: (e.last_hit_at, e.created_at, e.entry_id))
        return {e.entry_id for e in ranked[:n_excess]}
    if policy == "lfu":
        ranked = sorted(entries.values(), key=lambda e: (e.hit_count, e.last_hit_at, e.created_at, e.entry_id))
        return {e.entry_id for e in ranked[:n_excess]}
    if policy == "random":
        ids = sorted(entries)
        rng = random.Random(global_lookup_count + len(entries))
        return set(rng.sample(ids, n_excess))

    now = time.time()
    cache_type_counts: dict = {}
    for e in entries.values():
        for t in e.types_covered():
            cache_type_counts[t] = cache_type_counts.get(t, 0) + 1
    total = len(entries)
    ranked = sorted(
        entries.values(),
        key=lambda e: eviction_score(
            e, global_lookup_count, cache_type_counts, total,
            now=now, gamma=gamma, delta=delta, decay_lambda=decay_lambda,
        ),
    )
    return {e.entry_id for e in ranked[:n_excess]}
