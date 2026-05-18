"""Greedy Batch Cache Merge (Algorithm 2 from AttrHC v2 spec).

Given a set of (query_idx, subgoal_idx) pairs and a dict of pre-computed
skyline entry sets per pair, selects the minimum-token-cost set of cache
entries that covers all pairs (or as many as possible).

Cost model: entry.answer_token_len (= T(E_i) from the spec).

Approximation guarantee (inherited from Theorem 3.9 of Zhu et al. 2026):
    E[ALG] ≤ H(N · K̄) / p_min · OPT
where H is the harmonic number Θ(log n).
"""
from __future__ import annotations

from collections.abc import Callable

from .entry import CacheEntry


def compute_covers(
    entry: CacheEntry,
    all_pairs: set[tuple[int, int]],
    phi_fn: Callable[[CacheEntry, int, int], float],
    omega_fn: Callable[[CacheEntry, int], float],
    *,
    theta_tau: float = 0.5,
    theta_omega: float = 0.7,
) -> set[tuple[int, int]]:
    """Return the subset of all_pairs that this entry covers.

    A pair (j, k) is covered iff:
        phi_fn(entry, j, k) >= theta_tau  AND  omega_fn(entry, j) >= theta_omega
    """
    covered = set()
    for (j, k) in all_pairs:
        if phi_fn(entry, j, k) >= theta_tau and omega_fn(entry, j) >= theta_omega:
            covered.add((j, k))
    return covered


def greedy_batch_merge(
    candidates: list[CacheEntry],
    all_pairs: set[tuple[int, int]],
    *,
    precomputed_covers: dict[str, set[tuple[int, int]]] | None = None,
    phi_fn: Callable[[CacheEntry, int, int], float] | None = None,
    omega_fn: Callable[[CacheEntry, int], float] | None = None,
    theta_tau: float = 0.5,
    theta_omega: float = 0.7,
) -> list[CacheEntry]:
    """Greedy weighted set cover over (query_idx, subgoal_idx) pairs.

    Either pass `precomputed_covers` (dict of entry_id -> set of covered pairs)
    for fast testing, or pass `phi_fn` and `omega_fn` for live computation.

    Returns chosen entries in pick order.
    """
    if not all_pairs or not candidates:
        return []

    # Build covers for each candidate
    if precomputed_covers is not None:
        covers: dict[str, set[tuple[int, int]]] = {
            e.entry_id: precomputed_covers.get(e.entry_id, set())
            for e in candidates
        }
    else:
        assert phi_fn is not None and omega_fn is not None
        covers = {
            e.entry_id: compute_covers(e, all_pairs, phi_fn, omega_fn,
                                       theta_tau=theta_tau, theta_omega=theta_omega)
            for e in candidates
        }

    remaining = set(all_pairs)
    chosen: list[CacheEntry] = []
    used: set[str] = set()

    while remaining and len(used) < len(candidates):
        best: CacheEntry | None = None
        best_score = -1.0

        for e in candidates:
            if e.entry_id in used:
                continue
            newly = covers[e.entry_id] & remaining
            if not newly:
                continue
            cost = max(1, e.answer_token_len)
            score = len(newly) / cost
            if score > best_score:
                best_score = score
                best = e

        if best is None:
            break

        chosen.append(best)
        remaining -= covers[best.entry_id]
        used.add(best.entry_id)

    return chosen
