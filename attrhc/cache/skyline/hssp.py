"""Exact HSSP for small candidate sets (used as oracle in unit tests).

For n > ~16 this is infeasible; production path uses greedy_hv_dropout.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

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
