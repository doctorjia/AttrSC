"""DEPRECATED — demoted to ablation-only by AttrSC v5
(`docs/AttrSC_design_v5.md` §2.2 / §2.2.6).

Reason: `lookup_tier2_adaptive` is the per-entry logistic learner path
that v5 demotes to ablation. The production lookup is
`lookup_tier2_v5` (closed-form τ(e, q)).

Kept in place because `experiments/exp_v7_main.py` and
`experiments/exp_crag_adaptive_demo.py` (now under `deprecated/experiments/`)
still call `lookup_tier2_adaptive` for ablation comparison. Do not use
in new code.

---

Tier 2 adaptive lookup — wraps AttrSC._passes_hard_gate with per-entry
online-learned threshold from PerEntryOnlineLearner (3-signal version).

This module is a thin coordination layer:
  - Tier 1 hard gate lives in AttrSC._passes_hard_gate (entity/geo/time/numeric)
  - Tier 2 threshold comes from PerEntryOnlineLearner.threshold(entry, phi_attr, phi_pres)
    conditioned on the three signals (ω, φ_attr, φ_pres) for the current query;
    the per-entry model lives on entry.learner_coefs (set during fit)
  - Tier2Result carries (entry, omega, phi_attr, phi_pres, threshold) for AEJ + learner
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

warnings.warn(
    "attrhc.cache.tier2_lookup is DEPRECATED for production — use "
    "attrhc.cache.tier2_lookup_v5 instead (per docs/AttrSC_design_v5.md).",
    DeprecationWarning,
    stacklevel=2,
)

import numpy as np

from .attrhc import LookupResult, LookupState

if TYPE_CHECKING:
    from .attrhc import AttrSC
    from .entry import CacheEntry
    from .online_learner import PerEntryOnlineLearner
    from ..decompose.schema import SubGoal


@dataclass
class Tier2Result:
    """Result from lookup_tier2_adaptive, used by AEJ and OnlineLearner."""
    state: LookupState
    entry: "CacheEntry | None"     # best matched entry (even on MISS)
    cos: float                     # raw cosine similarity (= ω before plateau binning)
    phi: float                     # φ_attr score (attribute match quality)
    phi_pres: float                # φ_pres score (key-term presence in entry query)
    threshold: float               # τ used for this decision
    evidence_ids: list[str] = field(default_factory=list)
    answer: str = ""

    @property
    def features(self) -> tuple[float, float, float]:
        """Three-signal feature tuple (ω, φ_attr, φ_pres) for learner.update()."""
        return (self.cos, self.phi, self.phi_pres)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    an = a / (np.linalg.norm(a) + 1e-9)
    bn = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(an, bn))


def lookup_tier2_adaptive(
    cache: "AttrSC",
    sub_goals: list["SubGoal"],
    query_emb: np.ndarray,
    learner: "PerEntryOnlineLearner",
    test_content_tokens: set[str] | None = None,
) -> Tier2Result:
    """Two-tier lookup with per-entry adaptive threshold (3-signal version).

    Tier 1: cache._passes_hard_gate filters candidates (entity/geo/time/numeric).
            v2: noun-overlap Jaccard check (POS-based content tokens) catches
            hn where typed sub-goals match coincidentally.
    Tier 2: best candidate by cosine is accepted iff
              cos >= learner.threshold(entry, phi_attr, phi_pres)
            where the threshold is conditioned on the 3-signal feature vector
            and the per-entry model lives on entry.learner_coefs.

    Always returns the best entry even on MISS so that the caller can submit
    a (features, correct) observation for online learning.
    """
    from .three_signal import phi_attr as compute_phi_attr, phi_pres as compute_phi_pres
    from ..retrieval.skyline_retriever import _key_terms

    q_emb = np.asarray(query_emb, dtype=np.float32)

    candidates = [
        e for e in cache.entries.values()
        if cache._passes_hard_gate(e, sub_goals, test_content_tokens=test_content_tokens)
    ]
    if not candidates:
        return Tier2Result(
            state=LookupState.NONE,
            entry=None, cos=0.0, phi=0.0, phi_pres=0.0, threshold=1.0,
        )

    best_entry: "CacheEntry | None" = None
    best_cos = -2.0
    for entry in candidates:
        cos = _cosine(q_emb, entry.query_embedding)
        if cos > best_cos:
            best_cos, best_entry = cos, entry

    assert best_entry is not None

    # Compute all three signals for the best entry
    phi_a = cache._compute_phi_attr_score(best_entry, sub_goals)
    terms = _key_terms(sub_goals)
    phi_p = compute_phi_pres(best_entry, terms)

    threshold = learner.threshold(best_entry, phi_attr=phi_a, phi_pres=phi_p)

    if best_cos >= threshold:
        best_entry.touch()
        return Tier2Result(
            state=LookupState.ALL,
            entry=best_entry,
            cos=best_cos,
            phi=phi_a,
            phi_pres=phi_p,
            threshold=threshold,
            evidence_ids=list(best_entry.evidence_ids),
            answer=best_entry.answer,
        )
    return Tier2Result(
        state=LookupState.NONE,
        entry=best_entry,
        cos=best_cos,
        phi=phi_a,
        phi_pres=phi_p,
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
                   "phi_pres": result.phi_pres, "threshold": result.threshold},
        )
    return LookupResult(
        state=LookupState.NONE,
        residual_goals=[],
        debug={"cos": result.cos, "phi": result.phi,
               "phi_pres": result.phi_pres, "threshold": result.threshold},
    )
