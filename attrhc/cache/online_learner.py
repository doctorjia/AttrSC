"""Per-entry online logistic regression threshold learner.

Follows vCache's MLE + delta-method CI approach but uses AEJ-derived labels
instead of LLM-as-judge, eliminating extra LLM overhead.

Key mechanism:
  - Each CacheEntry accumulates (cos, correct) observations via AEJ.
  - A logistic model P(correct|cos) = σ(γ·cos + β) is re-fit every N
    new observations using sklearn's L-BFGS solver.
  - τ_i = (logit(1-δ) - β̂) / γ̂  +  1.96 / (γ̂ · √n)
    guarantees Pr(correct | cos ≥ τ_i) ≥ 1-δ  asymptotically (CLT).

Cold-start elimination:
  During warmup, WarmupCalibrator calls warmup_update() for all calibration
  observations, then fit_population() to compute a population-level prior τ_pop.
  Entries with < N_MIN observations use τ_pop instead of FALLBACK_THRESHOLD.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.special import logit as sp_logit

log = logging.getLogger(__name__)

FALLBACK_THRESHOLD: float = 0.85
_N_MIN_FIT: int = 8        # min observations before fitting per-entry threshold
_N_REFIT_EVERY: int = 3    # refit every N new observations (amortise cost)
_MAX_OBS_WINDOW: int = 100 # sliding window cap per entry


def _fit_logistic(
    cos_vals: np.ndarray,
    labels: np.ndarray,
    delta: float,
) -> float | None:
    """Fit logistic regression and return threshold τ with CI margin.

    Returns None when fitting is not possible (too few samples, single class,
    or non-positive slope).
    """
    if labels.sum() < 2 or (1 - labels).sum() < 2:
        return None

    try:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(solver="lbfgs", max_iter=300, C=1e4)
        lr.fit(cos_vals.reshape(-1, 1), labels)
    except Exception as exc:
        log.debug("logistic fit failed: %s", exc)
        return None

    gamma = float(lr.coef_[0][0])
    beta = float(lr.intercept_[0])

    if gamma <= 0:
        return None

    tau_point = (sp_logit(1.0 - delta) - beta) / gamma
    ci_margin = 1.96 / (gamma * np.sqrt(len(cos_vals)))
    return float(np.clip(tau_point + ci_margin, 0.50, 0.99))


class PerEntryOnlineLearner:
    """Per-entry adaptive cosine threshold with population-level cold-start prior.

    Usage:
        learner = PerEntryOnlineLearner(delta=0.05)
        # during serving:
        learner.update(entry_id, cos, correct)
        threshold = learner.threshold(entry_id)
        # on eviction:
        learner.evict(entry_id)
    """

    def __init__(self, delta: float = 0.05, fallback_threshold: float = FALLBACK_THRESHOLD) -> None:
        self.delta = delta
        self._data: dict[str, list[tuple[float, int]]] = {}
        self._thresholds: dict[str, float] = {}
        self._population_threshold: float = fallback_threshold
        self._pending: dict[str, int] = {}  # new obs since last refit

    # ── public API ───────────────────────────────────────────────────────────

    def threshold(self, entry_id: str) -> float:
        """Return per-entry τ_i if fitted; else population prior τ_pop."""
        return self._thresholds.get(entry_id, self._population_threshold)

    def update(self, entry_id: str, cos: float, correct: bool) -> None:
        """Add (cos, correct) observation; refit if enough data accumulated."""
        buf = self._data.setdefault(entry_id, [])
        buf.append((cos, int(correct)))
        # sliding window
        if len(buf) > _MAX_OBS_WINDOW:
            self._data[entry_id] = buf[-_MAX_OBS_WINDOW:]
        self._pending[entry_id] = self._pending.get(entry_id, 0) + 1

        n = len(self._data[entry_id])
        if n >= _N_MIN_FIT and self._pending.get(entry_id, 0) >= _N_REFIT_EVERY:
            self._refit(entry_id)
            self._pending[entry_id] = 0

    def evict(self, entry_id: str) -> None:
        """Release per-entry data when cache entry is evicted."""
        for d in (self._data, self._thresholds, self._pending):
            d.pop(entry_id, None)

    def n_observations(self, entry_id: str) -> int:
        return len(self._data.get(entry_id, []))

    def stats(self) -> dict:
        """Diagnostic summary."""
        fitted = sum(1 for eid in self._data if eid in self._thresholds)
        total = len(self._data)
        return {
            "entries_with_data": total,
            "entries_fitted": fitted,
            "population_threshold": self._population_threshold,
        }

    # ── warmup API (called by WarmupCalibrator) ───────────────────────────────

    def warmup_update(self, entry_id: str, cos: float, correct: bool) -> None:
        """Add observation during warmup; does NOT trigger refit (batch later)."""
        buf = self._data.setdefault(entry_id, [])
        buf.append((cos, int(correct)))

    def fit_all_after_warmup(self) -> None:
        """Fit per-entry thresholds for all entries that have >= N_MIN obs,
        then compute population prior from the full observation pool.
        Called once after WarmupCalibrator.run() completes.
        """
        for entry_id in list(self._data.keys()):
            if len(self._data[entry_id]) >= _N_MIN_FIT:
                self._refit(entry_id)

        all_obs = [obs for buf in self._data.values() for obs in buf]
        self._fit_population(all_obs)

        st = self.stats()
        log.info(
            "Warmup fit: %d entries with data, %d fitted per-entry, τ_pop=%.4f",
            st["entries_with_data"], st["entries_fitted"],
            st["population_threshold"],
        )

    # ── internals ─────────────────────────────────────────────────────────────

    def _refit(self, entry_id: str) -> None:
        data = self._data.get(entry_id, [])
        if not data:
            return
        cos_v = np.array([x for x, _ in data])
        labels = np.array([c for _, c in data])
        tau = _fit_logistic(cos_v, labels, self.delta)
        if tau is not None:
            self._thresholds[entry_id] = tau

    def _fit_population(self, all_obs: list[tuple[float, int]]) -> None:
        if len(all_obs) < 20:
            return
        cos_v = np.array([x for x, _ in all_obs])
        labels = np.array([c for _, c in all_obs])
        tau = _fit_logistic(cos_v, labels, self.delta)
        if tau is not None:
            self._population_threshold = tau
            log.info("Population prior τ_pop=%.4f (n=%d)", tau, len(all_obs))
