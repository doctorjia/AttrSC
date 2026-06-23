"""DEPRECATED for per-insert path — kept for v5 §3.2 bulk capacity management.

Reason: `SkylineMaintainer` is the pre-v5/v6v2 3-signal Pareto dropout
maintainer. v5's production per-insert path is
`attrhc.cache.eviction` (lookup-aligned score σ(e) = utility·recency +
γ·rarity + δ·priority). The Pareto-skyline maintainer is still used
for *bulk capacity management* under v5 §3.2.

Kept in place because v5 §3.2 retains it for bulk capacity and because
`experiments/exp_v7_main.py` ablation paths still construct it. Do not
use in new per-insert code.

---

Skyline maintainer: incremental insertion + capacity-bounded HV dropout
— historical reference.

Uses three-signal static proxies (ω_static, φ_attr_static, φ_pres_static) to
maintain Pareto diversity at eviction time — no live query context needed.
"""
from __future__ import annotations

import warnings

import numpy as np

warnings.warn(
    "attrhc.cache.skyline.maintainer is DEPRECATED for the per-insert "
    "path — kept for v5 §3.2 bulk capacity management only (see "
    "docs/AttrSC_design_v5.md).",
    DeprecationWarning,
    stacklevel=2,
)

from ..entry import CacheEntry
from ..three_signal import three_signal_matrix_static
from .dominance import pareto_skyline
from .greedy_hv import greedy_hv_dropout, hypervolume


class SkylineMaintainer:
    def __init__(
        self,
        max_size: int = 1000,
        ref: tuple[float, ...] = (0.0, 0.0, 0.0),
    ) -> None:
        self.max_size = max_size
        self.ref = np.asarray(ref, dtype=np.float64)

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
        """Return pruned list <= max_size, preserving three-signal Pareto diversity.

        v7-main: when the cache exceeds capacity and 'original' vs 'derived'
        priority is set on entries, 'original' entries are biased to remain.
        Concretely: in step 2, when filling the remaining quota from non-skyline
        entries, 'derived' entries receive a large negative HV-gain penalty so
        they rank last. This guarantees that if any 'original' non-skyline
        entry would fit in the quota, it is preferred over any 'derived' one.
        """
        if len(entries) <= self.max_size:
            return entries
        phis = self.phi_matrix(entries, centroid)
        ref = self.ref if len(self.ref) == phis.shape[1] else np.zeros(phis.shape[1])
        # 1) always keep skyline points (capped by max_size)
        sky_mask = pareto_skyline(phis)
        sky_idx = np.where(sky_mask)[0].tolist()
        if len(sky_idx) >= self.max_size:
            # If even the skyline alone overflows max_size, prefer 'original'
            # entries in the greedy HV dropout. Strategy: partition sky_idx
            # into (originals, derived), then greedily pick max_size by HV
            # but bias against dropping 'original' (they get a free slot if
            # the candidate list can fit them).
            sky_orig = [i for i in sky_idx if getattr(entries[i], "priority", "derived") == "original"]
            sky_deriv = [i for i in sky_idx if getattr(entries[i], "priority", "derived") != "original"]
            # First, take all originals (capped by max_size).
            kept = sky_orig[: self.max_size]
            quota_left = self.max_size - len(kept)
            if quota_left > 0 and sky_deriv:
                # Fill remaining quota by greedy HV from 'derived' candidates.
                # Use HV among the (kept + candidate) point set, but kept are
                # all originals, so we rank 'derived' by their standalone HV.
                phis_deriv = phis[sky_deriv]
                deriv_keep_local = greedy_hv_dropout(phis_deriv, ref, quota_left)
                kept.extend(sky_deriv[i] for i in deriv_keep_local)
            elif quota_left > 0:
                # All-skyline-originals, but cap still has room. Fill with
                # the next-best HV originals beyond the first max_size.
                phis_orig_extra = phis[sky_orig[self.max_size:]]
                if len(phis_orig_extra) > 0:
                    extra_keep = greedy_hv_dropout(phis_orig_extra, ref, quota_left)
                    kept.extend(sky_orig[self.max_size + i] for i in extra_keep)
            return [entries[i] for i in kept]
        # 2) fill remaining quota from non-skyline by marginal HV gain,
        #    with a large negative bias for 'derived' so 'original' ranks first.
        non_sky_idx = np.where(~sky_mask)[0].tolist()
        quota = self.max_size - len(sky_idx)
        base_hv = hypervolume(phis[sky_idx], ref) if sky_idx else 0.0
        # Large enough to push any 'derived' below any 'original' under realistic
        # gain magnitudes (HV is bounded by ref^3, well below 1e6 for unit ref).
        _DERIVED_PENALTY = -1.0e6
        gains = []
        for i in non_sky_idx:
            cand = np.vstack([phis[sky_idx], phis[i : i + 1]]) if sky_idx else phis[i : i + 1]
            g = hypervolume(cand, ref) - base_hv
            if getattr(entries[i], "priority", "derived") == "derived":
                g = _DERIVED_PENALTY
            gains.append(g)
        order = np.argsort(-np.asarray(gains))
        chosen = [non_sky_idx[i] for i in order[:quota]]
        keep = sorted(sky_idx + chosen)
        return [entries[i] for i in keep]
