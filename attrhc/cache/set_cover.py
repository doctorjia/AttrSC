"""Cost-scaled greedy set cover (PDF slide 17).

Goal: given a query's sub-goals G = {g_1,...,g_m}, select a minimum-cost set
of cache entries S subset of the cache such that the union of the entries'
covered sub-goals equals G.

We use the classical H(|G|)-approximation greedy: at each step pick the
entry maximizing newly-covered-elements / cost(C). Cost here is 1 by default
but can be overridden (e.g., by 1/phi or staleness).
"""

from __future__ import annotations

from collections.abc import Callable

from .entry import CacheEntry


def set_cover_greedy(
    candidates: list[CacheEntry],
    sub_goal_ids: list[int],
    coverage_fn: Callable[[CacheEntry, int], bool],
    cost_fn: Callable[[CacheEntry], float] | None = None,
    max_picks: int | None = None,
) -> tuple[list[CacheEntry], set[int]]:
    """Greedy set cover.

    Returns (chosen entries in pick order, set of sub-goal ids actually covered).
    """
    needed = set(sub_goal_ids)
    if not needed or not candidates:
        return [], set()

    cost_fn = cost_fn or (lambda c: 1.0)

    # precompute coverage sets
    cov_sets: list[set[int]] = []
    for c in candidates:
        cov = {gid for gid in needed if coverage_fn(c, gid)}
        cov_sets.append(cov)

    chosen: list[CacheEntry] = []
    covered: set[int] = set()
    used = [False] * len(candidates)
    while needed - covered:
        if max_picks is not None and len(chosen) >= max_picks:
            break
        best_i = -1
        best_score = -1.0
        for i, c in enumerate(candidates):
            if used[i]:
                continue
            new = (cov_sets[i] - covered)
            if not new:
                continue
            score = len(new) / max(1e-9, cost_fn(c))
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break
        chosen.append(candidates[best_i])
        covered |= cov_sets[best_i]
        used[best_i] = True
    return chosen, covered & needed
