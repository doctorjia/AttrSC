"""DEPRECATED — v8 stacking learner is not in AttrSC v5.

Reason: AttrSC v5 (`docs/AttrSC_design_v5.md`) replaces the per-entry
learner with the closed-form τ(e, q) formula. v8 is only kept for the
`attrsc_adaptive_v8` ablation path in `experiments/exp_v7_main.py`.

Kept in place because the v7 main experiment still imports
`PerEntryOnlineLearnerV8` and `lookup_tier2_v8`. Do not use in new code.

---

Per-signal stacking verified learner (v8) — historical reference.

Three independent 1-feature logistic learners — one each for cosine (ω),
attribute coverage (φ_attr), and key-term presence (φ_pres).

Decision rule (noisy-OR, per spec §2.1):
    P_correct = 1 - Π_k (1 - σ(γ_k·s_k + β_k))
    tau = 1 - P_correct
    random() <= tau → EXPLORE (call AEJ), else EXPLOIT (serve cached answer)

Cold-start: any per-entry learner with n < 6 observations → always EXPLORE.
Population fallback: if per-entry not fitted but population model is → use pop.

Each _SignalLearner also exposes predict_tau() (vCache epsilon-grid UCB-corrected
tau) and var_t (Fisher-info delta-method variance) for potential future use —
these are NOT used by the current decide() path, which uses predict_p_correct().
"""
from __future__ import annotations

import logging
import random
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

warnings.warn(
    "attrhc.cache.online_learner_v8 is DEPRECATED — v8 stacking is not "
    "in AttrSC v5. Use attrhc.cache.tau_v5 instead.",
    DeprecationWarning,
    stacklevel=2,
)

import numpy as np
from scipy.special import expit
from scipy.stats import norm

log = logging.getLogger(__name__)

# vCache's hardcoded variance_map — var_t for n = 6..48 observations
_VARIANCE_MAP: dict[int, float] = {
    6: 0.035445, 7: 0.028285, 8: 0.026436, 9: 0.021349, 10: 0.019371,
    11: 0.012615, 12: 0.011433, 13: 0.010228, 14: 0.009963, 15: 0.009253,
    16: 0.011674, 17: 0.013015, 18: 0.010897, 19: 0.011841, 20: 0.013081,
    21: 0.010585, 22: 0.014255, 23: 0.012058, 24: 0.013002, 25: 0.011715,
    26: 0.00839,  27: 0.008839, 28: 0.010628, 29: 0.009899, 30: 0.008033,
    31: 0.00457,  32: 0.007335, 33: 0.008932, 34: 0.00729,  35: 0.007445,
    36: 0.00761,  37: 0.011423, 38: 0.011233, 39: 0.006783, 40: 0.005233,
    41: 0.00872,  42: 0.010005, 43: 0.01199,  44: 0.00977,  45: 0.01891,
    46: 0.01513,  47: 0.02109,  48: 0.01531,
}
_MAX_VARIANCE_MAP_KEY = max(_VARIANCE_MAP.keys())

_EPSILON_GRID = np.linspace(1e-6, 1 - 1e-6, 50)
_N_MIN_FIT = 6      # vCache uses 6; must have BOTH classes
_N_REFIT_EVERY = 3  # amortise sklearn fit cost

if TYPE_CHECKING:
    from .entry import CacheEntry
    from .attrhc import AttrSC


def _compute_var_t(
    X: np.ndarray, labels: np.ndarray, gamma: float, beta: float, lr,
) -> float:
    """Delta-method var_t, with variance_map fallback for perfect separation."""
    similarities_col = X[:, 1]  # column 1 is the raw signal (col 0 is constant)
    pos_min = np.min(similarities_col[labels == 1]) if labels.sum() > 0 else 0.0
    neg_max = np.max(similarities_col[labels == 0]) if (1 - labels).sum() > 0 else 1.0
    if pos_min > neg_max:
        n = len(X)
        return _VARIANCE_MAP.get(n, _VARIANCE_MAP[_MAX_VARIANCE_MAP_KEY])
    p = lr.predict_proba(X)[:, 1]
    W = p * (1.0 - p)
    H = X.T @ (W[:, None] * X)
    try:
        cov_beta = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        n = len(X)
        return _VARIANCE_MAP.get(n, _VARIANCE_MAP[_MAX_VARIANCE_MAP_KEY])
    grad = np.array([-1.0 / gamma, beta / (gamma ** 2)])
    var_t = float(grad @ cov_beta @ grad)
    return max(0.0, var_t)


def _compute_tau(t_hat: float, var_t: float, s: float, gamma: float, delta: float) -> float:
    """Compute vCache-style tau (P(EXPLORE)) at signal value s.

    Replicates vCache's _get_tau + _get_t_primes + _likelihood verbatim.
    """
    P_c = 1.0 - delta
    t_primes = np.array([
        float(np.clip(t_hat + norm.ppf(1.0 - eps) * np.sqrt(var_t), 0.0, 1.0))
        for eps in _EPSILON_GRID
    ])
    likelihoods = expit(gamma * (s - t_primes))
    alpha_lower = (1.0 - _EPSILON_GRID) * likelihoods
    with np.errstate(divide="ignore", invalid="ignore"):
        taus = 1.0 - (1.0 - P_c) / np.where(alpha_lower < 1.0, 1.0 - alpha_lower, 1e-9)
    return float(np.clip(np.min(taus), 0.0, 1.0))


@dataclass
class _SignalLearner:
    """1-feature vCache verified learner for a single signal (ω, φ_attr, or φ_pres)."""

    signal_name: str
    observations: list[tuple[float, int]] = field(default_factory=list)
    t_hat: float | None = None
    gamma: float | None = None
    beta: float | None = None
    var_t: float | None = None
    _pending: int = field(default=0, repr=False)

    def update(self, signal_value: float, label: int) -> None:
        """Append observation; refit when n >= _N_MIN_FIT and pending >= _N_REFIT_EVERY."""
        self.observations.append((round(float(signal_value), 3), int(label)))
        self._pending += 1
        n = len(self.observations)
        if n >= _N_MIN_FIT and self._pending >= _N_REFIT_EVERY:
            self._refit()
            self._pending = 0

    def predict_p_correct(self, signal_value: float) -> float:
        """P(correct | signal_value). Returns 0.5 (uninformative) if not fitted."""
        if self.gamma is None or self.beta is None:
            return 0.5
        return float(expit(self.gamma * float(signal_value) + self.beta))

    def predict_tau(self, signal_value: float, delta: float = 0.05) -> float:
        """P(EXPLORE) via vCache epsilon-grid. Returns 1.0 if not fitted."""
        if self.t_hat is None or self.gamma is None or self.var_t is None:
            return 1.0
        return _compute_tau(self.t_hat, self.var_t, float(signal_value), self.gamma, delta)

    def _refit(self) -> None:
        """Fit 1-feature logistic; update t_hat/gamma/beta/var_t or leave unchanged."""
        if len(self.observations) < _N_MIN_FIT:
            return
        sims = np.array([s for s, _ in self.observations], dtype=float)
        labels = np.array([y for _, y in self.observations], dtype=float)
        if labels.sum() < 2 or (1 - labels).sum() < 2:
            return
        try:
            import statsmodels.api as sm
            from sklearn.linear_model import LogisticRegression
            X = sm.add_constant(sims)
            lr = LogisticRegression(
                penalty=None, solver="lbfgs", fit_intercept=False,
                tol=1e-8, max_iter=1000, class_weight="balanced",
            )
            lr.fit(X, labels)
            beta_, gamma_ = float(lr.coef_[0][0]), float(lr.coef_[0][1])
            if gamma_ <= 0:
                log.debug("_SignalLearner(%s) gamma=%.4f non-positive; refit skipped", self.signal_name, gamma_)
                return
            t_hat_ = float(np.clip(-beta_ / gamma_, 0.0, 1.0))
            var_t_ = _compute_var_t(X, labels, gamma_, beta_, lr)
            self.beta, self.gamma = beta_, gamma_
            self.t_hat = round(t_hat_, 3)
            self.var_t = var_t_
        except Exception as exc:
            log.debug("_SignalLearner(%s) refit failed: %s", self.signal_name, exc)


class PerEntryOnlineLearnerV8:
    """Per-entry stacking vCache-verified learner with 3 independent signals.

    Decision rule:
        P_correct = 1 - (1-P_cos)(1-P_attr)(1-P_pres)   [noisy-OR]
        tau       = 1 - P_correct
        u ~ U(0,1); u <= tau → EXPLORE (call AEJ), else EXPLOIT (serve directly)

    Cold start: any signal learner with n < 6 → always EXPLORE.
    """

    def __init__(self, delta: float = 0.05) -> None:
        self.delta = delta
        # population-level fallback models (one per signal)
        self._pop_cos: _SignalLearner = _SignalLearner("pop_cos")
        self._pop_attr: _SignalLearner = _SignalLearner("pop_attr")
        self._pop_pres: _SignalLearner = _SignalLearner("pop_pres")

    def decide(self, entry: "CacheEntry", features: tuple[float, float, float]) -> tuple[str, float]:
        """Return ('EXPLORE'|'EXPLOIT', p_correct_combined).

        Cold start (any per-entry learner n < 6 AND no population model): always EXPLORE.
        If per-entry n < 6 but population model is fitted, use population model.
        Fitted: noisy-OR combination + random threshold.
        """
        cos, phi_attr, phi_pres = features
        per_entry = [entry.learner_v8_cos, entry.learner_v8_attr, entry.learner_v8_pres]
        pop_models = [self._pop_cos, self._pop_attr, self._pop_pres]
        signal_vals = [cos, phi_attr, phi_pres]

        # Use per-entry if fitted, else population, else cold start
        p_corrects: list[float] = []
        for sl_entry, sl_pop, s in zip(per_entry, pop_models, signal_vals):
            if len(sl_entry.observations) >= _N_MIN_FIT and sl_entry.t_hat is not None:
                p_corrects.append(sl_entry.predict_p_correct(s))
            elif sl_pop.t_hat is not None:
                p_corrects.append(sl_pop.predict_p_correct(s))
            else:
                # cold start: contribute tau=1 (force EXPLORE)
                return ("EXPLORE", 0.0)

        # noisy-OR
        p_correct = 1.0 - float(np.prod([1.0 - p for p in p_corrects]))
        tau = 1.0 - p_correct
        action = "EXPLORE" if random.random() <= tau else "EXPLOIT"
        return action, p_correct

    def update(self, entry: "CacheEntry", features: tuple[float, float, float], correct: bool) -> None:
        """Append (signal, label) to all 3 per-entry learners; refit if due."""
        cos, phi_attr, phi_pres = features
        label = int(correct)
        entry.learner_v8_cos.update(cos, label)
        entry.learner_v8_attr.update(phi_attr, label)
        entry.learner_v8_pres.update(phi_pres, label)

    def warmup_update(self, entry: "CacheEntry", features: tuple[float, float, float], correct: bool) -> None:
        """Append observation during warmup; no refit triggered (batch via fit_all_after_warmup)."""
        cos, phi_attr, phi_pres = features
        label = int(correct)
        entry.learner_v8_cos.observations.append((round(cos, 3), label))
        entry.learner_v8_attr.observations.append((round(phi_attr, 3), label))
        entry.learner_v8_pres.observations.append((round(phi_pres, 3), label))

    def fit_all_after_warmup(self, cache: "AttrSC") -> None:
        """Refit per-entry learners for entries with >= _N_MIN_FIT obs; then fit population."""
        fitted = 0
        for entry in cache.entries.values():
            for sl in (entry.learner_v8_cos, entry.learner_v8_attr, entry.learner_v8_pres):
                if len(sl.observations) >= _N_MIN_FIT:
                    sl._refit()
            if entry.learner_v8_cos.t_hat is not None:
                fitted += 1

        # Fit population models from all observations pooled
        for signal_name, sl_pop, attr in [
            ("cos",  self._pop_cos,  "learner_v8_cos"),
            ("attr", self._pop_attr, "learner_v8_attr"),
            ("pres", self._pop_pres, "learner_v8_pres"),
        ]:
            all_obs: list[tuple[float, int]] = []
            for entry in cache.entries.values():
                all_obs.extend(getattr(entry, attr).observations)
            if len(all_obs) >= 20:
                sl_pop.observations = all_obs
                sl_pop._refit()

        st = self.stats(cache)
        log.info(
            "V8 warmup fit: entries_fitted=%d/%d  pop_cos_t_hat=%s  pop_attr_t_hat=%s  pop_pres_t_hat=%s",
            st["entries_fitted"], st["entries_with_data"],
            f"{self._pop_cos.t_hat:.3f}" if self._pop_cos.t_hat else "None",
            f"{self._pop_attr.t_hat:.3f}" if self._pop_attr.t_hat else "None",
            f"{self._pop_pres.t_hat:.3f}" if self._pop_pres.t_hat else "None",
        )

    def stats(self, cache: "AttrSC") -> dict:
        fitted = sum(
            1 for e in cache.entries.values()
            if e.learner_v8_cos.t_hat is not None
        )
        with_data = sum(
            1 for e in cache.entries.values()
            if e.learner_v8_cos.observations
        )
        return {
            "entries_fitted": fitted,
            "entries_with_data": with_data,
            "has_pop_cos": self._pop_cos.t_hat is not None,
            "has_pop_attr": self._pop_attr.t_hat is not None,
            "has_pop_pres": self._pop_pres.t_hat is not None,
        }
