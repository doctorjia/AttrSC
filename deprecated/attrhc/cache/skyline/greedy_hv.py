"""DEPRECATED for per-insert path — kept for v5 §3.2 bulk capacity management.

Reason: HV-driven greedy dropout is the pre-v5/v6v2 Pareto-HV bulk
dropout path. v5's production per-insert path is
`attrhc.cache.eviction` (lookup-aligned score σ(e) = utility·recency +
γ·rarity + δ·priority). The greedy HV routine is still used by
`attrhc/cache/skyline/maintainer.py` for bulk capacity management (v5
§3.2) and by `hssp_exact` as the small-n oracle.

Kept in place because `attrhc/cache/skyline/maintainer.py` still calls
`greedy_hv_dropout` and `hypervolume`. Do not use in new per-insert code.

---

Hypervolume-driven greedy dropout (PDF slide 15-16) — historical reference.

HSSP is #P-hard exactly; we use the standard (1 - 1/e - epsilon) greedy
approximation: repeatedly drop the point whose removal yields the largest
remaining hypervolume (equivalently the smallest exclusive HV contribution).

For small d (we have d=4) we compute hypervolume by inclusion-exclusion via
a direct sweep on a grid of unique coordinates. Acceptable for n <= ~1000.
"""

from __future__ import annotations

import warnings

import numpy as np

warnings.warn(
    "attrhc.cache.skyline.greedy_hv is DEPRECATED for the per-insert "
    "path — kept for v5 §3.2 bulk capacity management only (see "
    "docs/AttrSC_design_v5.md).",
    DeprecationWarning,
    stacklevel=2,
)


def hypervolume(points: np.ndarray, ref: np.ndarray) -> float:
    """Hypervolume of the dominated region above `ref` for max-objectives.

    Implementation: WFG-style recursive inclusion-exclusion. Adequate for
    d<=4 and the cache sizes we work with.
    """
    points = np.asarray(points, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if points.size == 0:
        return 0.0
    # filter strictly dominating ref
    mask = np.all(points > ref, axis=1)
    pts = points[mask]
    if pts.shape[0] == 0:
        return 0.0
    return _hv_recursive(pts, ref)


def _hv_recursive(pts: np.ndarray, ref: np.ndarray) -> float:
    d = pts.shape[1]
    if d == 1:
        return float(np.max(pts[:, 0]) - ref[0])
    if d == 2:
        return _hv_2d(pts, ref)
    # sort by last coordinate descending, sweep
    order = np.argsort(-pts[:, -1])
    pts_sorted = pts[order]
    hv = 0.0
    prev_z = pts_sorted[0, -1]
    front: list[np.ndarray] = []
    for i, p in enumerate(pts_sorted):
        z = p[-1]
        if z < prev_z:
            sub = _filter_nondominated(np.array(front)[:, :-1]) if front else np.zeros((0, d - 1))
            slab_hv = _hv_recursive(sub, ref[:-1]) if sub.shape[0] else 0.0
            hv += slab_hv * (prev_z - z)
            prev_z = z
        front.append(p)
    sub = _filter_nondominated(np.array(front)[:, :-1])
    if sub.shape[0]:
        hv += _hv_recursive(sub, ref[:-1]) * (prev_z - ref[-1])
    return float(hv)


def _hv_2d(pts: np.ndarray, ref: np.ndarray) -> float:
    order = np.argsort(-pts[:, 0])
    p = pts[order]
    hv = 0.0
    prev_y = ref[1]
    for x, y in p:
        if y > prev_y:
            hv += (x - ref[0]) * (y - prev_y)
            prev_y = y
    return float(hv)


def _filter_nondominated(pts: np.ndarray) -> np.ndarray:
    if pts.shape[0] <= 1:
        return pts
    keep = np.ones(pts.shape[0], dtype=bool)
    for i in range(pts.shape[0]):
        if not keep[i]:
            continue
        diff = pts - pts[i]
        ge = np.all(diff >= 0, axis=1)
        gt = np.any(diff > 0, axis=1)
        dom_by = ge & gt
        dom_by[i] = False
        if np.any(dom_by & keep):
            keep[i] = False
    return pts[keep]


def greedy_hv_dropout(
    points: np.ndarray,
    ref: np.ndarray,
    target_size: int,
) -> list[int]:
    """Greedy HSSP: keep `target_size` points maximizing hypervolume.

    Returns indices into `points` to KEEP. Greedy adds the point with the
    largest marginal HV contribution given the current selection.
    """
    points = np.asarray(points, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    n = points.shape[0]
    if target_size >= n:
        return list(range(n))
    if target_size <= 0:
        return []

    selected: list[int] = []
    remaining = set(range(n))
    cur_hv = 0.0
    while len(selected) < target_size and remaining:
        best_i = -1
        best_hv = -1.0
        for i in remaining:
            cand = points[selected + [i]]
            hv = hypervolume(cand, ref)
            if hv > best_hv:
                best_hv = hv
                best_i = i
        if best_i < 0:
            break
        selected.append(best_i)
        remaining.remove(best_i)
        cur_hv = best_hv
    return selected
