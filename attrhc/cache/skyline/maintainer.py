"""Skyline maintainer: incremental insertion + capacity-bounded HV dropout.

Wraps a list of cache entries and maintains:
- the current Pareto skyline mask over phi(C)
- a capacity bound `max_size`; when exceeded, runs greedy HV to keep the most
  diverse subset of size `max_size`.

Per PDF slide 16: dropout favors corner-points (extreme single-criterion winners)
and diverse interior trade-offs over redundant near-duplicates.
"""

from __future__ import annotations

import time

import numpy as np

from ..entry import CacheEntry
from .dominance import pareto_skyline
from .greedy_hv import greedy_hv_dropout


class SkylineMaintainer:
    def __init__(
        self,
        max_size: int = 1000,
        ref: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0),
        decay_lambda: float = 1e-4,
        evidence_norm: float = 50.0,
    ) -> None:
        self.max_size = max_size
        self.ref = np.asarray(ref, dtype=np.float64)
        self.decay_lambda = decay_lambda
        self.evidence_norm = evidence_norm

    def phi_matrix(self, entries: list[CacheEntry], now: float | None = None) -> np.ndarray:
        if not entries:
            return np.zeros((0, len(self.ref)), dtype=np.float64)
        now = time.time() if now is None else now
        rows = [
            e.phi(now=now, decay_lambda=self.decay_lambda, evidence_norm=self.evidence_norm)
            for e in entries
        ]
        return np.stack(rows).astype(np.float64)

    def skyline_mask(self, entries: list[CacheEntry]) -> np.ndarray:
        phis = self.phi_matrix(entries)
        return pareto_skyline(phis)

    def maybe_dropout(self, entries: list[CacheEntry]) -> list[CacheEntry]:
        """Return a new list pruned to <= max_size, preserving Pareto-skyline diversity."""
        if len(entries) <= self.max_size:
            return entries
        phis = self.phi_matrix(entries)
        # 1) always keep skyline points (capped by max_size)
        sky_mask = pareto_skyline(phis)
        sky_idx = np.where(sky_mask)[0].tolist()
        if len(sky_idx) >= self.max_size:
            keep_idx = greedy_hv_dropout(phis[sky_idx], self.ref, self.max_size)
            return [entries[sky_idx[i]] for i in keep_idx]
        # 2) fill remaining quota from non-skyline by greedy HV against the
        # already-selected skyline (reduces redundancy).
        non_sky_idx = np.where(~sky_mask)[0].tolist()
        quota = self.max_size - len(sky_idx)
        # build ranking: marginal HV gain of each non-skyline point given skyline
        from .greedy_hv import hypervolume

        base_hv = hypervolume(phis[sky_idx], self.ref)
        gains = []
        for i in non_sky_idx:
            cand = np.vstack([phis[sky_idx], phis[i : i + 1]])
            gains.append(hypervolume(cand, self.ref) - base_hv)
        order = np.argsort(-np.asarray(gains))
        chosen = [non_sky_idx[i] for i in order[:quota]]
        keep = sorted(sky_idx + chosen)
        return [entries[i] for i in keep]
