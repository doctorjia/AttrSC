"""DEPRECATED — demoted to ablation-only by AttrSC v5
(`docs/AttrSC_design_v5.md` §2.2 / §2.2.6).

Reason: the per-entry online logistic learner is infeasible at CRAG data
density (median 3.8 queries per warmup entry → ≥86.5% of entries fall back
to τ_pop=0.925, causing 161 paraphrase regressions). v5 replaces it with
the closed-form τ(e, q) formula in `attrhc.cache.tau_v5`.

Kept in place because `experiments/exp_v7_main.py` still uses the
`attrsc_adaptive` ablation path that depends on this learner. Do not use
in new code.

---

Per-entry online logistic regression threshold learner — 3-signal version
(historical reference).

Follows vCache's MLE + delta-method CI approach but uses the three AttrSC
signals as features instead of cosine alone, and uses AEJ-derived labels
instead of LLM-as-judge to eliminate extra LLM overhead.

Feature vector per observation:
  x = (ω, φ_attr, φ_pres)
  ω       — cosine(query_emb, entry.query_emb), plateau-binned
  φ_attr  — fraction of sub-goal attribute types covered by entry buckets
  φ_pres  — fraction of sub-goal key terms present in entry.query text

Model per entry:
  P(correct | x) = σ(γ₁·ω + γ₂·φ_attr + γ₃·φ_pres + β)

Effective ω threshold conditioned on current (φ_attr, φ_pres):
  τ(φ_attr, φ_pres) = (logit(1−δ) − β − γ₂·φ_attr − γ₃·φ_pres) / γ₁  +  CI

This means the required cosine lowers when attribute/term signals confirm the
query is a true match, and rises when they indicate a likely false positive.

Storage model (v4-migrated):
  Observations are stored ON the CacheEntry itself (entry.learner_observations
  and entry.learner_coefs), not in the learner.  This makes eviction naturally
  consistent: when the cache drops an entry, its observations drop with it.
  The learner keeps only the population-level model + threshold.

Cold-start elimination:
  During warmup, WarmupCalibrator calls warmup_update() for all calibration
  observations, then fit_all_after_warmup() to compute per-entry and population
  prior coefficients.  Entries with < N_MIN observations fall back to τ_pop
  computed from population-level model coefficients.
"""
from __future__ import annotations

import warnings

warnings.warn(
    "attrhc.cache.online_learner is DEPRECATED for production — use "
    "attrhc.cache.tau_v5 instead (per docs/AttrSC_design_v5.md §2.2).",
    DeprecationWarning,
    stacklevel=2,
)

import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import logit as sp_logit

log = logging.getLogger(__name__)

FALLBACK_THRESHOLD: float = 0.85
_N_MIN_FIT: int = 4        # min observations before fitting per-entry model
_N_REFIT_EVERY: int = 3    # refit every N new observations (amortise cost)
_MAX_OBS_WINDOW: int = 100 # sliding window cap per entry

# Type alias for 3-signal feature tuple
Features = tuple[float, float, float]  # (omega, phi_attr, phi_pres)

if TYPE_CHECKING:
    from .entry import CacheEntry
    from .attrhc import AttrSC


def _fit_logistic_2d(
    X: np.ndarray,
    labels: np.ndarray,
    delta: float,
) -> tuple[float, float, float, int] | None:
    """Fit 2D logistic regression on (ω, φ_attr); return (γ₁, γ₂, β, n) or None.

    方案A: drop the φ_pres (key-term presence) feature. vCache-style
    design uses just 1 feature (cos); we're at 2 (cos + attribute
    coverage). Dropping the 3rd feature reduces model parameters from
    4 to 3, which (a) raises per-entry fit success rate (fewer classes
    needed for sklearn to converge), and (b) reduces overfitting risk
    on the 14:1 paraphrase:hn calibration set.

    γ₁ = omega coefficient (must be > 0 for threshold to be well-defined)
    γ₂ = phi_attr coefficient
    β  = intercept
    n  = sample count (for CI margin)

    X is expected to have shape (n, 3) from the call sites; we slice to
    the first 2 columns. (phi_pres is still computed and stored for
    AEJ verification downstream — only the per-entry logistic drops it.)
    """
    if labels.sum() < 2 or (1 - labels).sum() < 2:
        return None

    # Drop phi_pres: 3-feature → 2-feature. Reduces params 4→3, eases
    # convergence on small per-entry samples.
    X_2d = X[:, :2]

    try:
        from sklearn.linear_model import LogisticRegression
        # A: mild class weighting — paraphrase:hn ≈ 14:1 in calibration data.
        # "balanced" (14×) over-shoots and rejects true paraphrases (EHR
        # drops 0.103 → 0.060). {0: 3, 1: 1} upweights hn 3× as a milder
        # middle-ground that should shift the boundary up without
        # sacrificing the paraphrase pass-through.
        lr = LogisticRegression(
            solver="lbfgs", max_iter=300, C=1e4, class_weight={0: 3, 1: 1},
        )
        lr.fit(X_2d, labels)
    except Exception as exc:
        log.debug("logistic fit failed: %s", exc)
        return None

    gamma1 = float(lr.coef_[0][0])  # omega
    gamma2 = float(lr.coef_[0][1])  # phi_attr
    beta   = float(lr.intercept_[0])

    if gamma1 <= 0:
        return None  # threshold undefined when omega coefficient non-positive

    return gamma1, gamma2, beta, len(labels)


def _effective_threshold(
    coefs: tuple[float, float, float, int],
    phi_attr: float,
    phi_pres: float,
    delta: float,
) -> float:
    """Compute effective ω threshold conditioned on φ_attr.

    方案A: dropped the φ_pres term from the threshold formula. The
    per-entry logistic now only uses (ω, φ_attr) as features; the
    φ_pres value is passed in by callers (for backward compatibility)
    but is no longer part of the threshold calculation.

    τ(φ_attr) = (logit(1−δ) − β − γ₂·φ_attr) / γ₁ + CI_margin
    """
    gamma1, gamma2, beta, n = coefs
    tau = (sp_logit(1.0 - delta) - beta - gamma2 * phi_attr) / gamma1
    ci_margin = 1.96 / (gamma1 * np.sqrt(n))
    return float(np.clip(tau + ci_margin, 0.50, 0.97))


class PerEntryOnlineLearner:
    """Per-entry adaptive threshold with 2-signal logistic and population prior.

    Observations are stored on the CacheEntry (vCache-style). The learner holds
    only the population-level model + aggregate stats.

    Usage:
        learner = PerEntryOnlineLearner(delta=0.05)
        # during serving:
        learner.update(entry, (omega, phi_attr, phi_pres), correct)  # phi_pres unused in fit
        tau = learner.threshold(entry, phi_attr, phi_pres)  # phi_pres unused in threshold
        # on cache eviction: nothing to do — obs follow the entry
    """

    def __init__(self, delta: float = 0.05, fallback_threshold: float = FALLBACK_THRESHOLD) -> None:
        self.delta = delta
        self._fallback = fallback_threshold
        # population-level model (fallback for cold-start entries) — the only
        # learner-owned state now
        self._pop_coefs: tuple[float, float, float, int] | None = None
        self._population_threshold: float = fallback_threshold

    # ── per-entry ops (take entry, not entry_id) ─────────────────────────────

    def update(self, entry: "CacheEntry", features: Features, correct: bool) -> None:
        """Add (features, correct) observation to entry's observations list; refit if needed."""
        entry.learner_observations.append((features, int(correct)))
        if len(entry.learner_observations) > _MAX_OBS_WINDOW:
            # Keep only the last _MAX_OBS_WINDOW observations
            entry.learner_observations[:] = entry.learner_observations[-_MAX_OBS_WINDOW:]
        entry.learner_pending += 1
        n = len(entry.learner_observations)
        if n >= _N_MIN_FIT and entry.learner_pending >= _N_REFIT_EVERY:
            self._refit_entry(entry)
            entry.learner_pending = 0

    def warmup_update(self, entry: "CacheEntry", features: Features, correct: bool) -> None:
        """Add observation during warmup; does NOT trigger refit (batch later)."""
        entry.learner_observations.append((features, int(correct)))
        # No refit scheduling — fit_all_after_warmup handles it

    def threshold(
        self,
        entry: "CacheEntry",
        phi_attr: float = 0.5,
        phi_pres: float = 0.5,
    ) -> float:
        """Return effective ω threshold conditioned on (phi_attr, phi_pres)."""
        coefs = entry.learner_coefs or self._pop_coefs
        if coefs is not None:
            return _effective_threshold(coefs, phi_attr, phi_pres, self.delta)
        return self._population_threshold

    def n_observations(self, entry: "CacheEntry") -> int:
        return len(entry.learner_observations)

    # ── bulk ops (iterate the cache) ──────────────────────────────────────────

    def fit_all_after_warmup(self, cache: "AttrSC") -> None:
        """Fit per-entry models for entries with >= N_MIN obs, then fit population.

        Iterates cache.entries.values() — caller passes the cache.
        """
        for entry in list(cache.entries.values()):
            if len(entry.learner_observations) >= _N_MIN_FIT:
                self._refit_entry(entry)

        all_obs = [obs for entry in cache.entries.values() for obs in entry.learner_observations]
        self._fit_population(all_obs)

        st = self.stats(cache)
        log.info(
            "Warmup fit: %d entries with data, %d fitted per-entry, "
            "τ_pop(0.5,0.5)=%.4f, pop_model=%s",
            st["entries_with_data"], st["entries_fitted"],
            st["population_threshold"], st["has_pop_model"],
        )

    def stats(self, cache: "AttrSC") -> dict:
        """Diagnostic summary — iterates cache.entries."""
        fitted = sum(1 for e in cache.entries.values() if e.learner_coefs is not None)
        with_data = sum(1 for e in cache.entries.values() if e.learner_observations)
        return {
            "entries_with_data": with_data,
            "entries_fitted": fitted,
            "population_threshold": self._population_threshold,
            "has_pop_model": self._pop_coefs is not None,
        }

    # ── internals ─────────────────────────────────────────────────────────────

    def _refit_entry(self, entry: "CacheEntry") -> None:
        data = entry.learner_observations
        if not data:
            return
        X = np.array([list(f) for f, _ in data], dtype=np.float64)
        labels = np.array([c for _, c in data], dtype=np.float64)
        coefs = _fit_logistic_2d(X, labels, self.delta)
        if coefs is not None:
            entry.learner_coefs = coefs

    def _fit_population(self, all_obs: list[tuple[Features, int]]) -> None:
        if len(all_obs) < 20:
            return
        X = np.array([list(f) for f, _ in all_obs], dtype=np.float64)
        labels = np.array([c for _, c in all_obs], dtype=np.float64)
        coefs = _fit_logistic_2d(X, labels, self.delta)
        if coefs is not None:
            self._pop_coefs = coefs
            # Report population threshold at mid-range phi values as reference
            tau_mid = _effective_threshold(coefs, 0.5, 0.5, self.delta)
            self._population_threshold = tau_mid
            log.info(
                "Population model fitted (n=%d): γ=(%.3f,%.3f,%.3f) β=%.3f  "
                "τ_pop(0.5,0.5)=%.4f",
                len(all_obs), coefs[0], coefs[1], coefs[2], coefs[3], tau_mid,
            )
