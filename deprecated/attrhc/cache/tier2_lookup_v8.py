"""DEPRECATED — v8 stacking is not in AttrSC v5.

Reason: `lookup_tier2_v8` is the v8 stacking-EXPLORE/EXPLOIT path used
by `attrsc_adaptive_v8` in `experiments/exp_v7_main.py`. AttrSC v5
replaces it with the closed-form τ(e, q) in `tier2_lookup_v5`.

Kept in place because the v7 main experiment still imports
`lookup_tier2_v8`. Do not use in new code.

---

Tier 2 v8 lookup — per-signal stacking vCache-verified EXPLORE/EXPLOIT
(historical reference).

Replaces lookup_tier2_adaptive's hard-threshold decision with a probabilistic
EXPLORE/EXPLOIT decision from PerEntryOnlineLearnerV8.

  EXPLORE: AEJ verification needed before serving.
  EXPLOIT: Serve cached answer directly (background AEJ scheduled by caller).

Returns Tier2V8Result even on NONE (no Tier-1 candidates), so callers
can track that no match was found.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

warnings.warn(
    "attrhc.cache.tier2_lookup_v8 is DEPRECATED — v8 stacking is not "
    "in AttrSC v5. Use attrhc.cache.tier2_lookup_v5 instead.",
    DeprecationWarning,
    stacklevel=2,
)

import numpy as np

from .attrhc import LookupState

if TYPE_CHECKING:
    from .attrhc import AttrSC
    from .entry import CacheEntry
    from .online_learner_v8 import PerEntryOnlineLearnerV8
    from ..decompose.schema import SubGoal


@dataclass
class Tier2V8Result:
    """Result from lookup_tier2_v8."""
    state: LookupState
    action: str                  # 'EXPLORE' | 'EXPLOIT' | 'NONE'
    entry: "CacheEntry | None"
    cos: float
    phi: float                   # phi_attr
    phi_pres: float
    p_correct: float             # combined noisy-OR P(correct)
    evidence_ids: list[str] = field(default_factory=list)
    answer: str = ""

    @property
    def features(self) -> tuple[float, float, float]:
        return (self.cos, self.phi, self.phi_pres)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    an = a / (np.linalg.norm(a) + 1e-9)
    bn = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(an, bn))


def lookup_tier2_v8(
    cache: "AttrSC",
    sub_goals: "list[SubGoal]",
    query_emb: np.ndarray,
    learner: "PerEntryOnlineLearnerV8",
    test_content_tokens: set[str] | None = None,
) -> "Tier2V8Result":
    """Two-tier lookup with v8 per-signal stacking EXPLORE/EXPLOIT decision.

    Tier 1: same hard gate as lookup_tier2_adaptive.
    Tier 2: learner.decide(entry, (cos, phi_attr, phi_pres)) -> EXPLORE or EXPLOIT.
      EXPLOIT -> HIT immediately (caller should schedule background AEJ).
      EXPLORE -> caller must run AEJ; if AEJ accepts -> HIT, else -> MISS.
    """
    from .three_signal import phi_pres as compute_phi_pres
    from ..retrieval.skyline_retriever import _key_terms

    q_emb = np.asarray(query_emb, dtype=np.float32)

    candidates = [
        e for e in cache.entries.values()
        if cache._passes_hard_gate(e, sub_goals, test_content_tokens=test_content_tokens)
    ]
    if not candidates:
        return Tier2V8Result(
            state=LookupState.NONE, action="NONE",
            entry=None, cos=0.0, phi=0.0, phi_pres=0.0, p_correct=0.0,
        )

    best_entry: "CacheEntry | None" = None
    best_cos = -2.0
    for e in candidates:
        c = _cosine(q_emb, e.query_embedding)
        if c > best_cos:
            best_cos, best_entry = c, e

    assert best_entry is not None
    phi_a = cache._compute_phi_attr_score(best_entry, sub_goals)
    terms = _key_terms(sub_goals)
    phi_p = float(compute_phi_pres(best_entry, terms))

    action, p_correct = learner.decide(best_entry, (best_cos, phi_a, phi_p))

    if action == "EXPLOIT":
        best_entry.touch()
        return Tier2V8Result(
            state=LookupState.ALL, action="EXPLOIT",
            entry=best_entry,
            cos=best_cos, phi=phi_a, phi_pres=phi_p, p_correct=p_correct,
            evidence_ids=list(best_entry.evidence_ids),
            answer=best_entry.answer,
        )

    # EXPLORE: return entry + features for caller to run AEJ
    return Tier2V8Result(
        state=LookupState.NONE, action="EXPLORE",
        entry=best_entry,
        cos=best_cos, phi=phi_a, phi_pres=phi_p, p_correct=p_correct,
    )
