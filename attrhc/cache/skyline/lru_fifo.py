"""LRU and FIFO eviction maintainers (A10 ablation).

Skyline (Pareto) is the v6 default.  A10 compares with simpler baselines:
  - LRU  : evict the entry with smallest recency-weighted hit score.
  - FIFO : evict the entry inserted earliest.
  - linear (existing): the geometric-mean variant.

Both LRU and FIFO are simple hooks: same insert/evict interface as
SkylineMaintainer.maybe_dropout.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from .maintainer import SkylineMaintainer

if TYPE_CHECKING:
    from ..entry import CacheEntry


class LRUSkylineMaintainer(SkylineMaintainer):
    """Evict the entry with smallest recency-weighted hit score.

    Recency-weighted score = hit_count * exp(-λ · age / (1 + log(1 + hit_count))).
    Eviction: drop the entry with the smallest score.
    """

    def __init__(self, max_size: int = 1000, decay_lambda: float = 1e-4, **kwargs):
        super().__init__(max_size=max_size)
        self.decay_lambda = decay_lambda

    def maybe_dropout(
        self,
        entries: list["CacheEntry"],
        centroid=None,
    ) -> list["CacheEntry"]:
        if len(entries) <= self.max_size:
            return entries
        # Compute recency-weighted scores
        now = time.time()
        scored = []
        for i, e in enumerate(entries):
            r = e.recency(now=now, decay_lambda=self.decay_lambda)
            # higher recency = more important to keep
            scored.append((r, i))
        # Keep top max_size by score
        scored.sort(key=lambda x: -x[0])
        keep_idx = sorted(i for _, i in scored[: self.max_size])
        return [entries[i] for i in keep_idx]


class FIFOSkylineMaintainer(SkylineMaintainer):
    """Evict the entry inserted earliest (FIFO queue)."""

    def __init__(self, max_size: int = 1000, **kwargs):
        super().__init__(max_size=max_size)

    def maybe_dropout(
        self,
        entries: list["CacheEntry"],
        centroid=None,
    ) -> list["CacheEntry"]:
        if len(entries) <= self.max_size:
            return entries
        # Evict earliest inserted (smallest created_at)
        scored = [(e.created_at, i) for i, e in enumerate(entries)]
        scored.sort()  # ascending: earliest first
        keep_idx = sorted(i for _, i in scored[-self.max_size :])
        return [entries[i] for i in keep_idx]
