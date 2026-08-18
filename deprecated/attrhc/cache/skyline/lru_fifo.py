"""DEPRECATED for per-insert path — kept for v5 §3.2 bulk capacity
management (A10 ablation baselines).

Reason: LRU-K and FIFO maintainers are pre-v5/v6v2 simple baselines
used by A10 ablation. v5's production per-insert path is
`attrhc.cache.eviction` (lookup-aligned score σ(e) = utility·recency +
γ·rarity + δ·priority). The LRU/FIFO maintainers are still used as
*ablation baselines* alongside the bulk capacity path (v5 §3.2).

Kept in place because `experiments/exp_v7_main.py` and other ablation
paths still construct `RecencyWeightedSkylineMaintainer` /
`FIFOSkylineMaintainer`. Do not use in new per-insert code.

---

LRU-K (recency-weighted) and FIFO eviction maintainers (A10 ablation) —
historical reference.

Skyline (Pareto) is the v6 default. A10 compares with simpler baselines:
  - lru-k : evict the entry with smallest recency-weighted hit score
            (hit-weighted recency = exp(-λ·age/(1+log(1+hit_count))))
            This is LRU-K-style, not pure LRU. Pure LRU (sort on
            last_hit_at) would not weight by hit_count.
  - fifo  : evict the entry inserted earliest.

Both implement the same `maybe_dropout(entries, centroid)` interface
as SkylineMaintainer.
"""
from __future__ import annotations

import time
import warnings
from typing import TYPE_CHECKING

warnings.warn(
    "attrhc.cache.skyline.lru_fifo is DEPRECATED for the per-insert "
    "path — kept for v5 §3.2 bulk capacity management and A10 ablation "
    "baselines only (see docs/AttrSC_design_v5.md).",
    DeprecationWarning,
    stacklevel=2,
)

from .maintainer import SkylineMaintainer

if TYPE_CHECKING:
    from ..entry import CacheEntry


class RecencyWeightedSkylineMaintainer(SkylineMaintainer):
    """Evict the entry with smallest recency-weighted hit score.

    Score = exp(-λ · age / (1 + log(1 + hit_count)))
            (hit-weighted recency, LRU-K-style)

    For hit_count=0 this reduces to pure age-decay (≈FIFO).
    """

    def __init__(self, max_size: int = 1000, decay_lambda: float = 1e-4):
        super().__init__(max_size=max_size)
        self.decay_lambda = decay_lambda

    def maybe_dropout(
        self,
        entries: list["CacheEntry"],
        centroid=None,
    ) -> list["CacheEntry"]:
        if len(entries) <= self.max_size:
            return entries
        if self.max_size <= 0:
            return []
        now = time.time()
        scored = []
        for i, e in enumerate(entries):
            r = e.recency(now=now, decay_lambda=self.decay_lambda)
            scored.append((r, i))
        # Keep top max_size by score
        scored.sort(key=lambda x: -x[0])
        keep_idx = sorted(i for _, i in scored[: self.max_size])
        return [entries[i] for i in keep_idx]


class FIFOSkylineMaintainer(SkylineMaintainer):
    """Evict the entry inserted earliest (FIFO queue)."""

    def __init__(self, max_size: int = 1000):
        super().__init__(max_size=max_size)

    def maybe_dropout(
        self,
        entries: list["CacheEntry"],
        centroid=None,
    ) -> list["CacheEntry"]:
        if len(entries) <= self.max_size:
            return entries
        if self.max_size <= 0:
            return []
        # Evict earliest inserted (smallest created_at)
        scored = [(e.created_at, i) for i, e in enumerate(entries)]
        scored.sort()  # ascending: earliest first
        keep_idx = sorted(i for _, i in scored[-self.max_size :])
        return [entries[i] for i in keep_idx]
