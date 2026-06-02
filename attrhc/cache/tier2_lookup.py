"""Tier 2 adaptive lookup — wraps AttrHC._passes_hard_gate with per-entry
online-learned cosine threshold from PerEntryOnlineLearner.

This module is a thin coordination layer:
  - Tier 1 hard gate lives in AttrHC._passes_hard_gate (entity/geo/time/numeric)
  - Tier 2 threshold comes from PerEntryOnlineLearner.threshold(entry_id)
  - Tier2Result carries (entry, cos, phi, threshold) for the AEJ + learner to use
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .attrhc import LookupResult, LookupState

if TYPE_CHECKING:
    from .attrhc import AttrHC
    from .entry import CacheEntry
    from .online_learner import PerEntryOnlineLearner
    from ..decompose.schema import SubGoal


@dataclass
class Tier2Result:
    """Result from lookup_tier2_adaptive, used by AEJ and OnlineLearner."""
    state: LookupState
    entry: "CacheEntry | None"     # best matched entry (even on MISS)
    cos: float                     # raw cosine similarity to best entry
    phi: float                     # phi_attr score (attribute match quality)
    threshold: float               # τ_i used for this decision
    evidence_ids: list[str] = field(default_factory=list)
    answer: str = ""


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    an = a / (np.linalg.norm(a) + 1e-9)
    bn = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(an, bn))


def lookup_tier2_adaptive(
    cache: "AttrHC",
    sub_goals: list["SubGoal"],
    query_emb: np.ndarray,
    learner: "PerEntryOnlineLearner",
) -> Tier2Result:
    """Two-tier lookup with per-entry adaptive threshold.

    Tier 1: cache._passes_hard_gate filters candidates (entity/geo/time/numeric).
    Tier 2: best candidate by cosine is accepted iff cos >= learner.threshold(entry_id).

    Always returns the best entry even on MISS so that the caller can submit
    an AEJ observation for that entry (online learning on misses too).
    """
    q_emb = np.asarray(query_emb, dtype=np.float32)

    candidates = [
        e for e in cache.entries.values()
        if cache._passes_hard_gate(e, sub_goals)
    ]
    if not candidates:
        return Tier2Result(
            state=LookupState.NONE,
            entry=None, cos=0.0, phi=0.0, threshold=1.0,
        )

    best_entry: "CacheEntry | None" = None
    best_cos = -2.0
    for entry in candidates:
        cos = _cosine(q_emb, entry.query_embedding)
        if cos > best_cos:
            best_cos, best_entry = cos, entry

    assert best_entry is not None
    phi = cache._compute_phi_attr_score(best_entry, sub_goals)
    threshold = learner.threshold(best_entry.entry_id)

    if best_cos >= threshold:
        best_entry.touch()
        return Tier2Result(
            state=LookupState.ALL,
            entry=best_entry,
            cos=best_cos,
            phi=phi,
            threshold=threshold,
            evidence_ids=list(best_entry.evidence_ids),
            answer=best_entry.answer,
        )
    return Tier2Result(
        state=LookupState.NONE,
        entry=best_entry,
        cos=best_cos,
        phi=phi,
        threshold=threshold,
    )


def tier2_to_lookup_result(result: Tier2Result, n_sub_goals: int) -> LookupResult:
    """Convert Tier2Result into the standard LookupResult used by the pipeline."""
    if result.state == LookupState.ALL:
        return LookupResult(
            state=LookupState.ALL,
            chosen_entries=[result.entry],
            covered_goal_idx=set(range(n_sub_goals)),
            residual_goals=[],
            evidence_ids=result.evidence_ids,
            answer=result.answer,
            debug={"cos": result.cos, "phi": result.phi,
                   "threshold": result.threshold},
        )
    return LookupResult(
        state=LookupState.NONE,
        residual_goals=[],
        debug={"cos": result.cos, "phi": result.phi,
               "threshold": result.threshold},
    )
