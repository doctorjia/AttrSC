"""Pareto dominance & skyline extraction over phi(C) in R^d (PDF slide 14).

Convention: maximization in every coordinate.
A dominates B iff A_i >= B_i for all i and A_j > B_j for some j.
"""

from __future__ import annotations

import numpy as np


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return bool(np.all(a >= b) and np.any(a > b))


def pareto_skyline(points: np.ndarray) -> np.ndarray:
    """Return boolean mask of skyline (non-dominated) points.

    points: (n, d) array, maximization on every axis.
    """
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        # any j strictly dominates i?
        diff = points - points[i]
        ge = np.all(diff >= 0, axis=1)
        gt = np.any(diff > 0, axis=1)
        dominated_by = ge & gt
        dominated_by[i] = False
        if np.any(dominated_by & keep):
            keep[i] = False
    return keep
