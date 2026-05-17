"""Linear (extremal) skyline maintainer.

Design contrast with Pareto skyline
------------------------------------
Pareto: keep points that are NOT dominated in all dimensions simultaneously
        (maximization only).  An entry with r≈1.0 is almost impossible to
        dominate in the recency dimension, so every freshly inserted entry
        lands on the Pareto skyline — making recency a "free ticket" that
        undermines real quality discrimination.

Linear: keep entries that are the MINIMUM or MAXIMUM in at least ONE dimension.
        Both extremes are the most "representative" boundary points of the
        feature distribution and are worth retaining for different reasons:

        Dimension   Max extreme             Min extreme
        ---------   -----------             -----------
        c_eff       Confident+popular       Uncertain/niche (only entry for
                    entry; answers most     rare query pattern; removing it
                    future queries.         leaves a coverage gap)
        b           Multi-attr (complex     Single-attr specialist (focused
                    queries)                narrow queries)
        e           Evidence-rich           Concise/precise (minimal evidence
                    (authoritative)         but high-precision)
        diversity   Balanced attr mix       Concentrated specialist

Recency as decay (not a skyline dimension)
------------------------------------------
Recency r = exp(-λ·age) is used exclusively as an EVICTION FILTER:
  • entries with r < eviction_floor are eagerly evicted before the skyline
    is computed — "the cache cannot contain data with low recency"
  • this decouples freshness from quality: a high-quality entry that hasn't
    been hit recently is evicted; a quality entry that is hit regularly
    stays fresh regardless of absolute age.

Update rule
-----------
"When a new maximum or minimum appears, update cache contents."
  • insert(): O(d) scan to see if the new entry sets a new extreme in any
    dimension; if so it is immediately marked as a skyline member.
  • maybe_dropout(): full batch recomputation when capacity is exceeded.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

from ..entry import CacheEntry

log = logging.getLogger(__name__)


class BoundaryTracker:
    """Per-dimension min/max boundary tracker for O(d) extremal detection.

    Maintains the minimum and maximum observed value and the set of entry IDs
    at those extremes for each dimension. When the sole occupant of a boundary
    is evicted, the tracker signals that a full rebuild (O(n·d)) is required.
    """

    def __init__(self, d: int) -> None:
        self.d = d
        self._min_vals: np.ndarray = np.full(d, np.inf, dtype=np.float64)
        self._max_vals: np.ndarray = np.full(d, -np.inf, dtype=np.float64)
        self._min_ids: list[set[str]] = [set() for _ in range(d)]
        self._max_ids: list[set[str]] = [set() for _ in range(d)]

    def is_extreme(self, entry_id: str, phi: np.ndarray) -> bool:
        """O(d): True if phi sets a new extreme (< current min or > current max) in any dim."""
        if not self._is_initialized():
            return True
        for j in range(self.d):
            if phi[j] < self._min_vals[j] or phi[j] > self._max_vals[j]:
                return True
        return False

    def update(self, entry_id: str, phi: np.ndarray) -> None:
        """Record entry_id's phi values; update boundaries if new extremes are set."""
        for j in range(self.d):
            v = float(phi[j])
            if v < self._min_vals[j]:
                self._min_vals[j] = v
                self._min_ids[j] = {entry_id}
            elif v == self._min_vals[j]:
                self._min_ids[j].add(entry_id)
            if v > self._max_vals[j]:
                self._max_vals[j] = v
                self._max_ids[j] = {entry_id}
            elif v == self._max_vals[j]:
                self._max_ids[j].add(entry_id)

    def remove(self, entry_id: str, phi: np.ndarray) -> bool:
        """Remove entry; return True if any dimension boundary is now empty (needs rebuild)."""
        needs_rebuild = False
        for j in range(self.d):
            v = float(phi[j])
            if v == self._min_vals[j]:
                self._min_ids[j].discard(entry_id)
                if not self._min_ids[j]:
                    needs_rebuild = True
            if v == self._max_vals[j]:
                self._max_ids[j].discard(entry_id)
                if not self._max_ids[j]:
                    needs_rebuild = True
        return needs_rebuild

    def rebuild(self, features: np.ndarray, entry_ids: list[str]) -> None:
        """O(n·d) full recomputation; called only when a boundary entry is evicted."""
        if features.shape[0] == 0:
            self._min_vals = np.full(self.d, np.inf, dtype=np.float64)
            self._max_vals = np.full(self.d, -np.inf, dtype=np.float64)
            self._min_ids = [set() for _ in range(self.d)]
            self._max_ids = [set() for _ in range(self.d)]
            return
        self._min_vals = features.min(axis=0).astype(np.float64)
        self._max_vals = features.max(axis=0).astype(np.float64)
        self._min_ids = [set() for _ in range(self.d)]
        self._max_ids = [set() for _ in range(self.d)]
        for i, eid in enumerate(entry_ids):
            for j in range(self.d):
                if features[i, j] <= self._min_vals[j]:
                    self._min_ids[j].add(eid)
                if features[i, j] >= self._max_vals[j]:
                    self._max_ids[j].add(eid)

    def _is_initialized(self) -> bool:
        return not np.any(np.isinf(self._min_vals))


def linear_skyline_mask(features: np.ndarray) -> np.ndarray:
    """Return bool mask of entries that are extreme (min OR max) in >= 1 dim.

    Each dimension independently contributes at most TWO representative
    entries (its argmin and its argmax).  Ties at a boundary are ALL included
    since they are equally representative.

    features: (n, d) float array — rows are entries, columns are dimensions.
    Returns:  (n,) bool array.
    """
    n, d = features.shape
    if n == 0:
        return np.zeros(0, dtype=bool)
    if n == 1:
        return np.ones(1, dtype=bool)
    mask = np.zeros(n, dtype=bool)
    for j in range(d):
        col = features[:, j]
        col_range = col.max() - col.min()
        if col_range < 1e-9:
            # Constant dimension — all points are equally extreme; skip to avoid
            # marking every entry as skyline on a degenerate axis.
            continue
        col_min = col.min()
        col_max = col.max()
        mask |= col == col_min
        mask |= col == col_max
    return mask


class LinearSkylineMaintainer:
    """Manages cache dropout using a linear (extremal) skyline over task_phi.

    Parameters
    ----------
    max_size          : hard cap on number of cache entries
    decay_lambda      : recency decay rate λ (same unit as time.time())
    eviction_floor    : entries with recency < floor are eagerly evicted;
                        value ∈ (0, 1).  Default 0.05 ≈ entry not accessed for
                        ~30 000 s (~8 h) at default λ=1e-4.
    evidence_norm     : normalization constant for evidence richness
    hit_norm          : normalization constant for hit-frequency score
    fill_by_c_eff     : if True (default), fill the non-skyline quota by
                        descending c_eff (quality-first).  If False, fill by
                        marginal hypervolume gain in task_phi space (slower).
    """

    def __init__(
        self,
        max_size: int = 1000,
        decay_lambda: float = 1e-4,
        eviction_floor: float = 0.05,
        evidence_norm: float = 50.0,
        hit_norm: float = 10.0,
        fill_by_c_eff: bool = True,
    ) -> None:
        self.max_size = max_size
        self.decay_lambda = decay_lambda
        self.eviction_floor = eviction_floor
        self.evidence_norm = evidence_norm
        self.hit_norm = hit_norm
        self.fill_by_c_eff = fill_by_c_eff

    # ------------------------------------------------------------------
    # Incremental update helper (called by AttrHC.insert)
    # ------------------------------------------------------------------

    def is_new_extreme(
        self,
        entry: CacheEntry,
        existing_features: np.ndarray,
        centroid: np.ndarray | None = None,
        answer_centroid: np.ndarray | None = None,
        kw_centroid: np.ndarray | None = None,
        global_attr_dist: np.ndarray | None = None,
    ) -> bool:
        """O(d) check: does `entry` set a new extreme in any dimension?

        Used at insert time so newly arriving extreme entries are flagged
        without a full batch recomputation.

        existing_features: (n, d) matrix of current cache task_phi values.
        Returns True if entry joins the linear skyline immediately.
        """
        if existing_features.shape[0] == 0:
            return True  # first entry is trivially extreme
        phi = entry.task_phi(
            centroid=centroid,
            answer_centroid=answer_centroid,
            kw_centroid=kw_centroid,
            global_attr_dist=global_attr_dist,
            hit_norm=self.hit_norm,
            evidence_norm=self.evidence_norm,
        ).astype(np.float64)
        for j in range(phi.shape[0]):
            col = existing_features[:, j]
            col_range = col.max() - col.min()
            if col_range < 1e-9:
                continue
            if phi[j] < col.min() or phi[j] > col.max():
                return True
        return False

    # ------------------------------------------------------------------
    # Batch dropout (called by AttrHC._dropout when over capacity)
    # ------------------------------------------------------------------

    def maybe_dropout(
        self,
        entries: list[CacheEntry],
        centroid: np.ndarray | None = None,
        answer_centroid: np.ndarray | None = None,
        kw_centroid: np.ndarray | None = None,
        global_attr_dist: np.ndarray | None = None,
        now: float | None = None,
    ) -> list[CacheEntry]:
        """Prune to <= max_size, protecting linear skyline entries.

        Algorithm
        ---------
        1. Proactive eviction: remove entries with recency < eviction_floor.
           Keep a safety minimum of max_size//2 entries even if all are stale,
           preferring the least-stale ones.
        2. If still over capacity: compute linear skyline on surviving entries.
           Always retain all skyline entries.
        3. Fill remaining quota from non-skyline survivors, ranked by:
           - c_eff descending (fill_by_c_eff=True)
           - or marginal HV gain (fill_by_c_eff=False, slower)
        """
        if len(entries) <= self.max_size:
            return entries

        now = time.time() if now is None else now
        n_orig = len(entries)

        # ---- Step 1: proactive recency eviction --------------------------------
        recencies = np.array(
            [e.recency(now=now, decay_lambda=self.decay_lambda) for e in entries],
            dtype=np.float64,
        )
        alive_mask = recencies >= self.eviction_floor
        alive_idx = np.where(alive_mask)[0].tolist()

        # Safety floor: never evict so many that we fall below max_size//2
        min_alive = max(self.max_size // 2, 1)
        if len(alive_idx) < min_alive:
            dead_idx = np.where(~alive_mask)[0].tolist()
            # readmit least-stale dead entries
            dead_idx.sort(key=lambda i: -recencies[i])
            for i in dead_idx:
                if len(alive_idx) >= min_alive:
                    break
                alive_idx.append(i)
            alive_idx.sort()

        surviving = [entries[i] for i in alive_idx]
        n_evicted = n_orig - len(surviving)
        if n_evicted:
            log.debug("recency eviction: removed %d stale entries", n_evicted)

        if len(surviving) <= self.max_size:
            return surviving

        # ---- Step 2: compute task_phi matrix and linear skyline ----------------
        features = self._task_phi_matrix(surviving, centroid, answer_centroid, kw_centroid, global_attr_dist)
        sky_mask = linear_skyline_mask(features)
        sky_idx = np.where(sky_mask)[0].tolist()
        non_sky_idx = np.where(~sky_mask)[0].tolist()

        if len(sky_idx) >= self.max_size:
            # More skyline entries than capacity — pick by c_eff (highest quality)
            sky_ceff = [(i, features[i, 0]) for i in sky_idx]
            sky_ceff.sort(key=lambda x: -x[1])
            keep = [i for i, _ in sky_ceff[: self.max_size]]
            keep.sort()
            log.debug(
                "linear dropout: skyline(%d) > max_size(%d); kept top-%d by c_eff",
                len(sky_idx),
                self.max_size,
                self.max_size,
            )
            return [surviving[i] for i in keep]

        # ---- Step 3: fill remaining quota from non-skyline ---------------------
        quota = self.max_size - len(sky_idx)
        if self.fill_by_c_eff:
            non_sky_ranked = sorted(non_sky_idx, key=lambda i: -features[i, 0])
            chosen = non_sky_ranked[:quota]
        else:
            chosen = self._fill_by_hv(features, sky_idx, non_sky_idx, quota)

        keep = sorted(sky_idx + chosen)
        log.debug(
            "linear dropout: skyline=%d fill=%d total=%d",
            len(sky_idx),
            len(chosen),
            len(keep),
        )
        return [surviving[i] for i in keep]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _task_phi_matrix(
        self,
        entries: list[CacheEntry],
        centroid: np.ndarray | None,
        answer_centroid: np.ndarray | None = None,
        kw_centroid: np.ndarray | None = None,
        global_attr_dist: np.ndarray | None = None,
    ) -> np.ndarray:
        if not entries:
            return np.zeros((0, 4), dtype=np.float64)
        rows = [
            e.task_phi(
                centroid=centroid,
                answer_centroid=answer_centroid,
                kw_centroid=kw_centroid,
                global_attr_dist=global_attr_dist,
                hit_norm=self.hit_norm,
                evidence_norm=self.evidence_norm,
            )
            for e in entries
        ]
        return np.stack(rows).astype(np.float64)

    def _fill_by_hv(
        self,
        features: np.ndarray,
        sky_idx: list[int],
        non_sky_idx: list[int],
        quota: int,
    ) -> list[int]:
        """Fill quota from non-skyline by marginal hypervolume gain."""
        from .greedy_hv import hypervolume

        ref = np.zeros(features.shape[1], dtype=np.float64)
        base_hv = hypervolume(features[sky_idx], ref) if sky_idx else 0.0
        gains = []
        for i in non_sky_idx:
            cand = np.vstack([features[sky_idx], features[i: i + 1]])
            gains.append(hypervolume(cand, ref) - base_hv)
        order = np.argsort(-np.asarray(gains))
        return [non_sky_idx[k] for k in order[:quota]]
