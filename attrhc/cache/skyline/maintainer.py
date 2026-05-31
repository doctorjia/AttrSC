"""Skyline maintainer: incremental insertion + capacity-bounded HV dropout.

Uses three-signal static proxies (ω_static, φ_attr_static, φ_pres_static) to
maintain Pareto diversity at eviction time — no live query context needed.
"""
from __future__ import annotations

import numpy as np

from ..entry import CacheEntry
from ..three_signal import three_signal_matrix_static
from .dominance import pareto_skyline
from .greedy_hv import greedy_hv_dropout, hypervolume


class SkylineMaintainer:
    def __init__(
        self,
        max_size: int = 1000,
        ref: tuple[float, ...] = (0.0, 0.0, 0.0),
        decay_lambda: float = 1e-4,
        evidence_norm: float = 50.0,
    ) -> None:
        self.max_size = max_size
        self.ref = np.asarray(ref, dtype=np.float64)
        self.decay_lambda = decay_lambda
        self.evidence_norm = evidence_norm

    def phi_matrix(
        self,
        entries: list[CacheEntry],
        centroid: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build (N, 3) three-signal static matrix for Pareto computation."""
        return three_signal_matrix_static(entries, centroid)

    def maybe_dropout(
        self,
        entries: list[CacheEntry],
        centroid: np.ndarray | None = None,
    ) -> list[CacheEntry]:
        """Return pruned list <= max_size, preserving three-signal Pareto diversity."""
        if len(entries) <= self.max_size:
            return entries
        phis = self.phi_matrix(entries, centroid)
        ref = self.ref if len(self.ref) == phis.shape[1] else np.zeros(phis.shape[1])
        # 1) always keep skyline points (capped by max_size)
        sky_mask = pareto_skyline(phis)
        sky_idx = np.where(sky_mask)[0].tolist()
        if len(sky_idx) >= self.max_size:
            keep_idx = greedy_hv_dropout(phis[sky_idx], ref, self.max_size)
            return [entries[sky_idx[i]] for i in keep_idx]
        # 2) fill remaining quota from non-skyline by marginal HV gain
        non_sky_idx = np.where(~sky_mask)[0].tolist()
        quota = self.max_size - len(sky_idx)
        base_hv = hypervolume(phis[sky_idx], ref) if sky_idx else 0.0
        gains = []
        for i in non_sky_idx:
            cand = np.vstack([phis[sky_idx], phis[i : i + 1]]) if sky_idx else phis[i : i + 1]
            gains.append(hypervolume(cand, ref) - base_hv)
        order = np.argsort(-np.asarray(gains))
        chosen = [non_sky_idx[i] for i in order[:quota]]
        keep = sorted(sky_idx + chosen)
        return [entries[i] for i in keep]
