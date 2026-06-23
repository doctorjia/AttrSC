"""DEPRECATED for per-insert path — kept for v5 §3.2 bulk capacity management.

Reason: `compute_omega`, `phi_per_type`, etc. are the per-type attribute
scoring primitives for the pre-v5/v6v2 3-signal Pareto skyline. v5's
production lookup path uses the closed-form τ(e, q) from
`attrhc.cache.tau_v5`; v5's per-insert path uses
`attrhc.cache.eviction`. The typed-skyline functions are still used
for bulk capacity (v5 §3.2) and by `attrhc.cache.three_signal` for the
plateau-binned ω.

Kept in place because `attrhc/cache/three_signal.py` (lazy import) and
the bulk capacity path still call `compute_omega`. Do not use in new
per-insert / per-lookup code.

---

Per-type attribute presence (φ_τ) and semantic (ω) scoring for v2 skyline
retrieval — historical reference.

For each AttrType, φ_τ ∈ [0,1] has a type-specific definition:
  ENTITY / GEO / CATEGORY : max cosine similarity to payloads in that bucket, mapped to [0,1]
  TIME                    : Jaccard overlap of Unix-timestamp intervals
  NUMERIC                 : proximity 1 / (1 + |Δ| / scale)

ω ∈ [0,1] is always cosine(entry.query_embedding, incoming_query_emb) mapped to [0,1],
then discretized into B bins (score plateau) to retain near-ties.
"""
from __future__ import annotations

import warnings
from typing import Any, TYPE_CHECKING

import numpy as np

warnings.warn(
    "attrhc.cache.skyline.typed_skyline is DEPRECATED for the per-insert "
    "/ per-lookup path — kept for v5 §3.2 bulk capacity management only "
    "(see docs/AttrSC_design_v5.md).",
    DeprecationWarning,
    stacklevel=2,
)

from ...decompose.schema import AttrType

if TYPE_CHECKING:
    from ..entry import CacheEntry


# ── helpers ──────────────────────────────────────────────────────────────────

def _cosine_to_01(u: np.ndarray, v: np.ndarray) -> float:
    un = u / (np.linalg.norm(u) + 1e-9)
    vn = v / (np.linalg.norm(v) + 1e-9)
    return (float(np.dot(un, vn)) + 1.0) / 2.0


def _max_cosine_phi(entry: "CacheEntry", tau: AttrType, goal_emb: np.ndarray) -> float:
    """Max cosine similarity across text-space payloads in bucket τ, mapped to [0,1]."""
    bucket = entry.buckets.get(tau)
    if bucket is None or not bucket.payloads:
        return 0.0
    parts = [
        p.embedding for p in bucket.payloads
        if p.embedding is not None and p.embedding.ndim == 1 and p.embedding.size >= 64
    ]
    if not parts:
        return 0.0
    M = np.stack(parts).astype(np.float64)
    g = np.asarray(goal_emb, dtype=np.float64)
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    gn = g / (np.linalg.norm(g) + 1e-9)
    sims = Mn @ gn
    return (float(np.max(sims)) + 1.0) / 2.0


def _jaccard_interval(a0: float, a1: float, b0: float, b1: float) -> float:
    """Jaccard overlap of intervals [a0, a1] and [b0, b1]."""
    # Normalize to ensure start <= end
    a_lo, a_hi = min(a0, a1), max(a0, a1)
    b_lo, b_hi = min(b0, b1), max(b0, b1)
    inter = max(0.0, min(a_hi, b_hi) - max(a_lo, b_lo))
    len_a = a_hi - a_lo
    len_b = b_hi - b_lo
    union = len_a + len_b - inter
    if union <= 0:
        return 1.0 if inter > 0 else 0.0
    return inter / union


def _parse_iso_to_ts(s: str | None) -> float | None:
    """Parse ISO datetime string to Unix timestamp."""
    if s is None:
        return None
    from datetime import datetime, timezone
    try:
        if len(s) == 4:
            return datetime(int(s), 1, 1, tzinfo=timezone.utc).timestamp()
        if len(s) == 7:
            y, m = s.split("-")
            return datetime(int(y), int(m), 1, tzinfo=timezone.utc).timestamp()
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


# ── public API ────────────────────────────────────────────────────────────────

def compute_phi(
    tau: AttrType,
    entry: "CacheEntry",
    subgoal: Any,
    *,
    numeric_scale: float = 1.0,
) -> float:
    """Compute φ_τ(entry, subgoal) ∈ [0, 1].

    subgoal must expose:
      .embedding  (np.ndarray | None)  — for ENTITY/GEO/CATEGORY
      .start, .end (str | None)        — for TIME
      .value (float | None)            — for NUMERIC
    """
    if tau in (AttrType.ENTITY, AttrType.CATEGORY):
        emb = getattr(subgoal, "embedding", None)
        if emb is None:
            return 0.0
        return _max_cosine_phi(entry, tau, emb)

    if tau == AttrType.GEO:
        emb = getattr(subgoal, "embedding", None)
        if emb is None:
            return 0.0
        return _max_cosine_phi(entry, AttrType.GEO, emb)

    if tau == AttrType.TIME:
        # Merge time ranges from both storage paths:
        # - entry.time_ranges: v2 direct field (set at construction time)
        # - entry.buckets[TIME].payloads: v1 payload path (set via add_attribute)
        time_ranges: list[tuple[float, float]] = list(getattr(entry, "time_ranges", []) or [])
        time_bucket = entry.buckets.get(AttrType.TIME)
        if time_bucket:
            for p in time_bucket.payloads:
                try:
                    a0, a1 = float(p.value[0]), float(p.value[1])
                    time_ranges.append((a0, a1))
                except Exception:
                    pass
        if not time_ranges:
            return 0.0
        t0 = _parse_iso_to_ts(getattr(subgoal, "start", None))
        t1 = _parse_iso_to_ts(getattr(subgoal, "end", None))
        if t0 is None and t1 is None:
            return 0.0
        if t0 is None:
            t0 = t1
        if t1 is None:
            t1 = t0
        return max(
            _jaccard_interval(a0, a1, float(t0), float(t1))
            for (a0, a1) in time_ranges
        )

    if tau == AttrType.NUMERIC:
        # Merge numeric values from both storage paths:
        # - entry.numeric_vals: v2 direct field (set at construction time)
        # - entry.buckets[NUMERIC].payloads: v1 payload path (set via add_attribute)
        numeric_vals: list[float] = list(getattr(entry, "numeric_vals", []) or [])
        num_bucket = entry.buckets.get(AttrType.NUMERIC)
        if num_bucket:
            for p in num_bucket.payloads:
                try:
                    numeric_vals.append(float(p.value))
                except Exception:
                    pass
        if not numeric_vals:
            return 0.0
        goal_val = getattr(subgoal, "value", None)
        if goal_val is None:
            return 0.0
        goal_val = float(goal_val)
        return max(
            1.0 / (1.0 + abs(goal_val - v) / max(1e-9, numeric_scale))
            for v in numeric_vals
        )

    # RAW or unknown: return neutral 0.5
    return 0.5


def compute_omega(entry: "CacheEntry", query_emb: np.ndarray, B: int = 10) -> float:
    """Semantic score ω ∈ [0,1] with score plateau (discretised into B bins).

    The plateau prevents minor cosine differences from splitting near-identical entries
    into different Pareto tiers, as described in the paper §3.3.
    """
    raw = _cosine_to_01(
        entry.query_embedding.astype(np.float64),
        np.asarray(query_emb, dtype=np.float64),
    )
    # Discretise: map [0,1] → {0/B, 1/B, ..., B/B}
    # Use round() so near-identical values land in the same bin (score plateau).
    return round(raw * B) / B


def pareto_filter(
    scored: list[tuple["CacheEntry", float, float]],
) -> list["CacheEntry"]:
    """Return entries not dominated by any other in (phi, omega) space.

    An entry E_i is dominated by E_j iff:
        phi_j >= phi_i AND omega_j >= omega_i AND at least one strict.
    """
    result = []
    for i, (e_i, phi_i, omega_i) in enumerate(scored):
        dominated = False
        for j, (e_j, phi_j, omega_j) in enumerate(scored):
            if j == i:
                continue
            if phi_j >= phi_i and omega_j >= omega_i and (phi_j > phi_i or omega_j > omega_i):
                dominated = True
                break
        if not dominated:
            result.append(e_i)
    return result


def skyline_retrieve(
    entries: list["CacheEntry"],
    subgoal: Any,
    query_emb: np.ndarray,
    *,
    B: int = 10,
    numeric_scale: float = 1.0,
) -> list["CacheEntry"]:
    """Retrieve Pareto-optimal entries for a single sub-goal.

    Returns the set of entries in `entries` not dominated in (φ_τ, ω_binned) space.
    """
    tau = subgoal.type
    scored: list[tuple["CacheEntry", float, float]] = []
    for e in entries:
        phi = compute_phi(tau, e, subgoal, numeric_scale=numeric_scale)
        omega = compute_omega(e, query_emb, B=B)
        scored.append((e, phi, omega))
    return pareto_filter(scored)
