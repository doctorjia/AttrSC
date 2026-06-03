"""Per-entry online logistic regression threshold learner — 3-signal version.

Follows vCache's MLE + delta-method CI approach but uses the three AttrHC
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

Cold-start elimination:
  During warmup, WarmupCalibrator calls warmup_update() for all calibration
  observations, then fit_all_after_warmup() to compute per-entry and population
  prior coefficients.  Entries with < N_MIN observations fall back to τ_pop
  computed from population-level model coefficients.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.special import logit as sp_logit

log = logging.getLogger(__name__)

FALLBACK_THRESHOLD: float = 0.85
_N_MIN_FIT: int = 8        # min observations before fitting per-entry model
_N_REFIT_EVERY: int = 3    # refit every N new observations (amortise cost)
_MAX_OBS_WINDOW: int = 100 # sliding window cap per entry

# Type alias for 3-signal feature tuple
Features = tuple[float, float, float]  # (omega, phi_attr, phi_pres)


def _fit_logistic_3d(
    X: np.ndarray,
    labels: np.ndarray,
    delta: float,
) -> tuple[float, float, float, float, int] | None:
    """Fit 3D logistic regression; return (γ₁, γ₂, γ₃, β, n) or None.

    γ₁ = omega coefficient (must be > 0 for threshold to be well-defined)
    γ₂ = phi_attr coefficient
    γ₃ = phi_pres coefficient
    β  = intercept
    n  = sample count (for CI margin)

    Returns None when fitting is not possible: too few samples, single class,
    or non-positive omega coefficient.
    """
    if labels.sum() < 2 or (1 - labels).sum() < 2:
        return None

    try:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(solver="lbfgs", max_iter=300, C=1e4)
        lr.fit(X, labels)
    except Exception as exc:
        log.debug("logistic fit failed: %s", exc)
        return None

    gamma1 = float(lr.coef_[0][0])  # omega
    gamma2 = float(lr.coef_[0][1])  # phi_attr
    gamma3 = float(lr.coef_[0][2])  # phi_pres
    beta   = float(lr.intercept_[0])

    if gamma1 <= 0:
        return None  # threshold undefined when omega coefficient non-positive

    return gamma1, gamma2, gamma3, beta, len(labels)


def _effective_threshold(
    coefs: tuple[float, float, float, float, int],
    phi_attr: float,
    phi_pres: float,
    delta: float,
) -> float:
    """Compute effective ω threshold conditioned on (φ_attr, φ_pres).

    τ(φ_attr, φ_pres) = (logit(1−δ) − β − γ₂·φ_attr − γ₃·φ_pres) / γ₁
                      + CI_margin
    """
    gamma1, gamma2, gamma3, beta, n = coefs
    tau = (sp_logit(1.0 - delta) - beta - gamma2 * phi_attr - gamma3 * phi_pres) / gamma1
    ci_margin = 1.96 / (gamma1 * np.sqrt(n))
    return float(np.clip(tau + ci_margin, 0.50, 0.99))


class PerEntryOnlineLearner:
    """Per-entry adaptive threshold with 3-signal logistic and population prior.

    Usage:
        learner = PerEntryOnlineLearner(delta=0.05)
        # during serving:
        learner.update(entry_id, (omega, phi_attr, phi_pres), correct)
        tau = learner.threshold(entry_id, phi_attr, phi_pres)
        # on eviction:
        learner.evict(entry_id)
    """

    def __init__(self, delta: float = 0.05, fallback_threshold: float = FALLBACK_THRESHOLD) -> None:
        self.delta = delta
        self._fallback = fallback_threshold
        # observations: entry_id → list of ((omega, phi_attr, phi_pres), label)
        self._data: dict[str, list[tuple[Features, int]]] = {}
        # fitted model coefficients: entry_id → (γ₁, γ₂, γ₃, β, n)
        self._coefs: dict[str, tuple[float, float, float, float, int]] = {}
        # population-level model (fallback for cold-start entries)
        self._pop_coefs: tuple[float, float, float, float, int] | None = None
        self._population_threshold: float = fallback_threshold
        self._pending: dict[str, int] = {}  # new obs since last refit

    # ── public API ───────────────────────────────────────────────────────────

    def threshold(self, entry_id: str, phi_attr: float = 0.5, phi_pres: float = 0.5) -> float:
        """Return effective ω threshold for entry conditioned on (φ_attr, φ_pres).

        Uses per-entry model if fitted; else population model; else fallback.
        """
        coefs = self._coefs.get(entry_id) or self._pop_coefs
        if coefs is not None:
            return _effective_threshold(coefs, phi_attr, phi_pres, self.delta)
        return self._population_threshold

    def update(self, entry_id: str, features: Features, correct: bool) -> None:
        """Add (features, correct) observation; refit if enough data accumulated."""
        buf = self._data.setdefault(entry_id, [])
        buf.append((features, int(correct)))
        if len(buf) > _MAX_OBS_WINDOW:
            self._data[entry_id] = buf[-_MAX_OBS_WINDOW:]
        self._pending[entry_id] = self._pending.get(entry_id, 0) + 1

        n = len(self._data[entry_id])
        if n >= _N_MIN_FIT and self._pending.get(entry_id, 0) >= _N_REFIT_EVERY:
            self._refit(entry_id)
            self._pending[entry_id] = 0

    def evict(self, entry_id: str) -> None:
        """Release per-entry data when cache entry is evicted."""
        for d in (self._data, self._coefs, self._pending):
            d.pop(entry_id, None)

    def n_observations(self, entry_id: str) -> int:
        return len(self._data.get(entry_id, []))

    def stats(self) -> dict:
        """Diagnostic summary."""
        fitted = len(self._coefs)
        total = len(self._data)
        return {
            "entries_with_data": total,
            "entries_fitted": fitted,
            "population_threshold": self._population_threshold,
            "has_pop_model": self._pop_coefs is not None,
        }

    # ── warmup API (called by WarmupCalibrator) ───────────────────────────────

    def warmup_update(self, entry_id: str, features: Features, correct: bool) -> None:
        """Add observation during warmup; does NOT trigger refit (batch later)."""
        buf = self._data.setdefault(entry_id, [])
        buf.append((features, int(correct)))

    def fit_all_after_warmup(self) -> None:
        """Fit per-entry models for entries with >= N_MIN obs, then fit population.

        Called once after WarmupCalibrator.run() completes.
        """
        for entry_id in list(self._data.keys()):
            if len(self._data[entry_id]) >= _N_MIN_FIT:
                self._refit(entry_id)

        all_obs = [obs for buf in self._data.values() for obs in buf]
        self._fit_population(all_obs)

        st = self.stats()
        log.info(
            "Warmup fit: %d entries with data, %d fitted per-entry, "
            "τ_pop(0.5,0.5)=%.4f, pop_model=%s",
            st["entries_with_data"], st["entries_fitted"],
            st["population_threshold"], st["has_pop_model"],
        )

    # ── internals ─────────────────────────────────────────────────────────────

    def _refit(self, entry_id: str) -> None:
        data = self._data.get(entry_id, [])
        if not data:
            return
        X = np.array([list(f) for f, _ in data], dtype=np.float64)
        labels = np.array([c for _, c in data], dtype=np.float64)
        coefs = _fit_logistic_3d(X, labels, self.delta)
        if coefs is not None:
            self._coefs[entry_id] = coefs

    def _fit_population(self, all_obs: list[tuple[Features, int]]) -> None:
        if len(all_obs) < 20:
            return
        X = np.array([list(f) for f, _ in all_obs], dtype=np.float64)
        labels = np.array([c for _, c in all_obs], dtype=np.float64)
        coefs = _fit_logistic_3d(X, labels, self.delta)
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
