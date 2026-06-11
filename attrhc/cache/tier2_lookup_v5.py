"""Tier 2 v5 lookup — closed-form τ(e, q) threshold (no online learning).

τ(e, q) = clip(τ_base + α·Ψ_exp(e,q) + β·V(e)·(1−A_exp(q)), τ_min, τ_max)

Unlike lookup_tier2_adaptive (online logistic learner) or lookup_tier2_v8
(EXPLORE/EXPLOIT stacking), this module uses only the subgoal decomposition
and entry buckets — no training labels, no warmup calibration required.

Diagnostic fields on Tier2V5Result (psi_exp, v_e, a_exp, tau) allow
post-hoc analysis of threshold components per query.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .attrhc import LookupState
from .tau_v5 import TAU_BASE, ALPHA, BETA, GAMMA, TAU_MIN, TAU_MAX, compute_tau_v5

if TYPE_CHECKING:
    from .attrhc import AttrHC
    from .entry import CacheEntry
    from ..decompose.schema import SubGoal


@dataclass
class Tier2V5Result:
    """Result from lookup_tier2_v5."""
    state: LookupState
    entry: "CacheEntry | None"
    cos: float
    phi: float          # φ_attr (attribute match quality, for diagnostics)
    phi_pres: float     # φ_pres (key-term presence, for diagnostics)
    tau: float          # computed τ(e, q) threshold
    psi_exp: float      # Ψ_exp component (explicit conflict)
    v_e: float          # V(e) domain volatility
    a_exp: float        # A_exp(q) explicit anchoring
    psi_struct: float   # Ψ_struct component (structural/Op-class conflict)
    evidence_ids: list[str] = field(default_factory=list)
    answer: str = ""

    @property
    def features(self) -> tuple[float, float, float]:
        return (self.cos, self.phi, self.phi_pres)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    an = a / (np.linalg.norm(a) + 1e-9)
    bn = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(an, bn))


def lookup_tier2_v5(
    cache: "AttrHC",
    sub_goals: "list[SubGoal]",
    query_emb: np.ndarray,
    query: str = "",
    *,
    tau_base: float = TAU_BASE,
    alpha: float = ALPHA,
    beta: float = BETA,
    gamma: float = GAMMA,
    tau_min: float = TAU_MIN,
    tau_max: float = TAU_MAX,
    test_content_tokens: set[str] | None = None,
    enabled_checks: "set[str] | None" = None,
) -> Tier2V5Result:
    """Two-tier lookup with closed-form τ(e, q) threshold (AttrHC v5).

    Tier 1: same hard gate as lookup_tier2_adaptive.
    Tier 2: HIT iff cos(q, e_best) >= τ(e_best, q)
            where τ is computed from explicit conflict + domain volatility.

    Returns Tier2V5Result with diagnostic components (psi_exp, v_e, a_exp).
    Even on MISS, the best entry is returned for logging / future use.
    """
    from .three_signal import phi_attr as compute_phi_attr, phi_pres as compute_phi_pres
    from ..retrieval.skyline_retriever import _key_terms

    q_emb = np.asarray(query_emb, dtype=np.float32)

    candidates = [
        e for e in cache.entries.values()
        if cache._passes_hard_gate(
            e, sub_goals,
            test_content_tokens=test_content_tokens,
            enabled_checks=enabled_checks,
        )
    ]
    if not candidates:
        return Tier2V5Result(
            state=LookupState.NONE,
            entry=None, cos=0.0, phi=0.0, phi_pres=0.0,
            tau=tau_max, psi_exp=0.0, v_e=0.0, a_exp=0.0, psi_struct=0.0,
        )

    # Find best candidate by cosine
    best_entry: "CacheEntry | None" = None
    best_cos = -2.0
    for e in candidates:
        c = _cosine(q_emb, e.query_embedding)
        if c > best_cos:
            best_cos, best_entry = c, e

    assert best_entry is not None

    # Compute τ(e, q) and diagnostic components
    tau, psi_exp, v_e, a_exp, psi_struct = compute_tau_v5(
        best_entry, sub_goals, query,
        tau_base=tau_base, alpha=alpha, beta=beta, gamma=gamma,
        tau_min=tau_min, tau_max=tau_max,
    )

    # Compute φ signals for diagnostics / logging
    phi_a = cache._compute_phi_attr_score(best_entry, sub_goals)
    terms = _key_terms(sub_goals)
    phi_p = float(compute_phi_pres(best_entry, terms))

    if best_cos >= tau:
        best_entry.touch()
        return Tier2V5Result(
            state=LookupState.ALL,
            entry=best_entry,
            cos=best_cos,
            phi=phi_a,
            phi_pres=phi_p,
            tau=tau,
            psi_exp=psi_exp,
            v_e=v_e,
            a_exp=a_exp,
            psi_struct=psi_struct,
            evidence_ids=list(best_entry.evidence_ids),
            answer=best_entry.answer,
        )

    return Tier2V5Result(
        state=LookupState.NONE,
        entry=best_entry,
        cos=best_cos,
        phi=phi_a,
        phi_pres=phi_p,
        tau=tau,
        psi_exp=psi_exp,
        v_e=v_e,
        a_exp=a_exp,
        psi_struct=psi_struct,
    )
