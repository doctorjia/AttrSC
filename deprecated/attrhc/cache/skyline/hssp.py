"""DEPRECATED for per-insert path — kept for v5 §3.2 bulk capacity management.

Reason: HSSP is the hypervolume-subset-selection problem, used in the
pre-v5/v6v2 Pareto-HV dropout path. v5's production per-insert path is
`attrhc.cache.eviction` (lookup-aligned score σ(e) = utility·recency +
γ·rarity + δ·priority). The HSSP oracle is still used by
`attrhc/cache/skyline/maintainer.py` for bulk capacity management (v5
§3.2) and by tests as a small-n oracle.

Kept in place because `attrhc/cache/skyline/maintainer.py` and the
unit tests still call `hssp_exact`. Do not use in new per-insert code.

---

Exact HSSP for small candidate sets (used as oracle in unit tests) —
historical reference.

For n > ~16 this is infeasible; production path uses greedy_hv_dropout.
"""

from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np

warnings.warn(
    "attrhc.cache.skyline.hssp is DEPRECATED for the per-insert path — "
    "kept for v5 §3.2 bulk capacity management only (see "
    "docs/AttrSC_design_v5.md).",
    DeprecationWarning,
    stacklevel=2,
)

from .greedy_hv import hypervolume


def hssp_exact(points: np.ndarray, ref: np.ndarray, k: int) -> list[int]:
    n = points.shape[0]
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []
    best_hv = -1.0
    best: tuple[int, ...] = ()
    for combo in combinations(range(n), k):
        hv = hypervolume(points[list(combo)], ref)
        if hv > best_hv:
            best_hv = hv
            best = combo
    return list(best)
