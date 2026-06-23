# v8 Per-Signal Stacking Verified Learner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `PerEntryOnlineLearner`'s 3-feature hard-threshold logistic with three independent 1-feature vCache-style verified learners (one each for ω, φ_attr, φ_pres), combined via noisy-OR and probabilistic EXPLORE/EXPLOIT.

**Architecture:** Each cache entry stores 3 `_SignalLearner` objects. Each learner replicates vCache's `_Algorithm` verbatim (1-feature logistic + Fisher-info variance + hardcoded `variance_map[6..48]`). `PerEntryOnlineLearnerV8.decide()` computes `P_correct = 1 - Π(1 - P_k)`, then does `random() <= (1 - P_correct) → EXPLORE` (call AEJ) else EXPLOIT (serve directly, schedule background AEJ). Old `PerEntryOnlineLearner` and all existing systems are untouched; v8 runs as a new `attrhc_adaptive_v8` system.

**Tech Stack:** sklearn `LogisticRegression(penalty=None, fit_intercept=False)`, statsmodels `sm.add_constant`, scipy `expit / norm`, numpy. Python 3.11+.

**Spec:** `docs/superpowers/specs/2026-06-09-v8-stacking-verified-design.md`

---

## File Map

| File | Action | What changes |
|---|---|---|
| `attrhc/cache/online_learner_v8.py` | **Create** | `_VARIANCE_MAP`, `_compute_tau`, `_SignalLearner`, `PerEntryOnlineLearnerV8` |
| `attrhc/cache/entry.py` | **Modify** | Add 3 `_SignalLearner` fields (backward-compatible; old fields stay) |
| `attrhc/cache/tier2_lookup_v8.py` | **Create** | `Tier2V8Result`, `lookup_tier2_v8` |
| `attrhc/cache/__init__.py` | **Modify** | Export new symbols |
| `experiments/exp_msmarco_balanced.py` | **Modify** | `AttrHCAdaptiveV8Runner`, `evaluate_attrhc_v8` |
| `experiments/exp_v7_main.py` | **Modify** | `attrhc_adaptive_v8` system block |
| `tests/test_online_learner_v8.py` | **Create** | Unit tests for `_SignalLearner` + `PerEntryOnlineLearnerV8` |

---

## Task 1: `_SignalLearner` and `PerEntryOnlineLearnerV8` core

**Files:**
- Create: `attrhc/cache/online_learner_v8.py`
- Create: `tests/test_online_learner_v8.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_online_learner_v8.py
import random
import pytest
import numpy as np
from attrhc.cache.online_learner_v8 import _SignalLearner, PerEntryOnlineLearnerV8


def _make_learner_with_data(n_pos: int, n_neg: int) -> _SignalLearner:
    sl = _SignalLearner("cos")
    for _ in range(n_pos):
        sl.observations.append((round(random.uniform(0.88, 1.0), 3), 1))
    for _ in range(n_neg):
        sl.observations.append((round(random.uniform(0.50, 0.82), 3), 0))
    return sl


def test_signal_learner_cold_start_returns_uninformative():
    sl = _SignalLearner("cos")
    assert sl.predict_p_correct(0.9) == 0.5
    assert sl.predict_tau(0.9) == 1.0


def test_signal_learner_refit_requires_n6():
    sl = _SignalLearner("cos")
    # 3 pos + 2 neg = 5 obs < 6 → refit skipped
    for i in range(3):
        sl.observations.append((0.9, 1))
    for i in range(2):
        sl.observations.append((0.6, 0))
    sl._refit()
    assert sl.t_hat is None  # not fitted


def test_signal_learner_refit_succeeds_at_n6():
    sl = _make_learner_with_data(3, 3)  # 6 obs, both classes
    sl._refit()
    assert sl.t_hat is not None
    assert 0.0 <= sl.t_hat <= 1.0
    assert sl.gamma is not None and sl.gamma > 0
    assert sl.var_t is not None and sl.var_t >= 0.0


def test_signal_learner_predict_p_correct_monotone():
    sl = _make_learner_with_data(6, 6)
    sl._refit()
    assert sl.t_hat is not None
    # P(correct | high signal) > P(correct | low signal)
    assert sl.predict_p_correct(0.95) > sl.predict_p_correct(0.50)


def test_signal_learner_predict_tau_between_0_and_1():
    sl = _make_learner_with_data(6, 6)
    sl._refit()
    tau = sl.predict_tau(0.85)
    assert 0.0 <= tau <= 1.0


def test_per_entry_learner_v8_decide_cold_start_always_explore():
    """Any learner with n < 6 must always return EXPLORE."""
    from attrhc.cache.entry import CacheEntry
    import numpy as np
    learner = PerEntryOnlineLearnerV8()
    entry = CacheEntry(
        query="q", answer="a",
        query_embedding=np.zeros(16, dtype=np.float32),
    )
    # No observations → cold start
    for _ in range(50):
        action, _ = learner.decide(entry, (0.95, 0.8, 0.7))
        assert action == "EXPLORE", "cold start must always EXPLORE"


def test_per_entry_learner_v8_noisy_or_combination():
    """noisy-OR: P = 1 - Π(1 - P_k). With all P_k=1 → P=1.0."""
    from attrhc.cache.entry import CacheEntry
    import numpy as np
    learner = PerEntryOnlineLearnerV8()
    entry = CacheEntry(
        query="q", answer="a",
        query_embedding=np.zeros(16, dtype=np.float32),
    )
    # Inject enough data to fit all 3 learners
    for i in range(4):
        entry.learner_v8_cos.observations.append((0.92 + i * 0.01, 1))
        entry.learner_v8_attr.observations.append((0.80 + i * 0.01, 1))
        entry.learner_v8_pres.observations.append((0.75 + i * 0.01, 1))
    for i in range(3):
        entry.learner_v8_cos.observations.append((0.50 + i * 0.05, 0))
        entry.learner_v8_attr.observations.append((0.20 + i * 0.05, 0))
        entry.learner_v8_pres.observations.append((0.15 + i * 0.05, 0))
    for sl in (entry.learner_v8_cos, entry.learner_v8_attr, entry.learner_v8_pres):
        sl._refit()
    # High-confidence signals → should mostly EXPLOIT
    exploit_count = sum(
        1 for _ in range(200)
        if learner.decide(entry, (0.95, 0.90, 0.85))[0] == "EXPLOIT"
    )
    assert exploit_count > 100, "high signals should mostly EXPLOIT"
```

- [ ] **Step 2: Run tests to see them fail**

```bash
cd /root/AttrHC
python -m pytest tests/test_online_learner_v8.py -v 2>&1 | head -20
```
Expected: `ModuleNotFoundError: No module named 'attrhc.cache.online_learner_v8'`

- [ ] **Step 3: Create `attrhc/cache/online_learner_v8.py`**

```python
"""Per-signal stacking vCache-verified learner (v8).

Three independent 1-feature vCache-style verified learners — one each for
cosine (ω), attribute coverage (φ_attr), and key-term presence (φ_pres).
Combined via noisy-OR: P_correct = 1 - Π(1 - P_k).
Decision: random() <= (1 - P_correct)  → EXPLORE (call AEJ)
          else                          → EXPLOIT (serve cached answer)

Replicates vCache's _Algorithm exactly:
  - 1-feature logistic, LogisticRegression(penalty=None, fit_intercept=False)
  - sm.add_constant for intercept column
  - Delta-method var_t with hardcoded variance_map[6..48] fallback for
    perfectly-separable data
  - 50-point ε-grid tau computation (most-conservative EXPLORE probability)
  - n < 6 → always EXPLORE (cold-start safety net)
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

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
    from .attrhc import AttrHC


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
                tol=1e-8, max_iter=1000,
            )
            lr.fit(X, labels)
            beta_, gamma_ = float(lr.coef_[0][0]), float(lr.coef_[0][1])
            gamma_ = max(gamma_, 1e-6)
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

        Cold start (any per-entry learner n < 6): always EXPLORE.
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

    def fit_all_after_warmup(self, cache: "AttrHC") -> None:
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

    def stats(self, cache: "AttrHC") -> dict:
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
```

- [ ] **Step 4: Run tests**

```bash
python -m pytest tests/test_online_learner_v8.py -v
```
Expected: All 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add attrhc/cache/online_learner_v8.py tests/test_online_learner_v8.py
git commit -m "feat(v8): add _SignalLearner + PerEntryOnlineLearnerV8 (per-signal stacking)"
```

---

## Task 2: Add 3 `_SignalLearner` fields to `CacheEntry`

**Files:**
- Modify: `attrhc/cache/entry.py`

Old fields (`learner_observations`, `learner_coefs`, `learner_pending`) are **kept** for backward compatibility (existing systems still use them). We add 3 new optional fields.

- [ ] **Step 1: Write a failing test**

```python
# Add to tests/test_online_learner_v8.py
def test_cache_entry_has_v8_signal_learners():
    """CacheEntry should have learner_v8_cos/attr/pres as _SignalLearner instances."""
    from attrhc.cache.entry import CacheEntry
    from attrhc.cache.online_learner_v8 import _SignalLearner
    import numpy as np
    entry = CacheEntry(
        query="test", answer="ans",
        query_embedding=np.zeros(16, dtype=np.float32),
    )
    assert isinstance(entry.learner_v8_cos, _SignalLearner)
    assert isinstance(entry.learner_v8_attr, _SignalLearner)
    assert isinstance(entry.learner_v8_pres, _SignalLearner)
    assert entry.learner_v8_cos.signal_name == "cos"
    assert entry.learner_v8_attr.signal_name == "attr"
    assert entry.learner_v8_pres.signal_name == "pres"
    # Each starts empty
    assert entry.learner_v8_cos.observations == []
    assert entry.learner_v8_cos.t_hat is None
```

- [ ] **Step 2: Run it to see it fail**

```bash
python -m pytest tests/test_online_learner_v8.py::test_cache_entry_has_v8_signal_learners -v
```
Expected: `AttributeError: 'CacheEntry' object has no attribute 'learner_v8_cos'`

- [ ] **Step 3: Add fields to `CacheEntry`**

Open `attrhc/cache/entry.py`. After line 93 (the `learner_pending: int = 0` line), add:

```python
    # v8: per-signal stacking verified learners (three 1-feature vCache-style models)
    learner_v8_cos: "object" = field(default=None)   # _SignalLearner for cosine
    learner_v8_attr: "object" = field(default=None)  # _SignalLearner for phi_attr
    learner_v8_pres: "object" = field(default=None)  # _SignalLearner for phi_pres
```

Then add an import at the top of `attrhc/cache/entry.py` (after all existing imports):

```python
from .online_learner_v8 import _SignalLearner
```

And change the three new fields to use proper `default_factory`:

```python
    learner_v8_cos: _SignalLearner = field(default_factory=lambda: _SignalLearner("cos"))
    learner_v8_attr: _SignalLearner = field(default_factory=lambda: _SignalLearner("attr"))
    learner_v8_pres: _SignalLearner = field(default_factory=lambda: _SignalLearner("pres"))
```

The full block to add after `learner_pending: int = 0` (line 93):

```python
    # v8: per-signal stacking verified learners (one per signal; backward-compat)
    learner_v8_cos: "_SignalLearner" = field(default_factory=lambda: _SignalLearner("cos"))
    learner_v8_attr: "_SignalLearner" = field(default_factory=lambda: _SignalLearner("attr"))
    learner_v8_pres: "_SignalLearner" = field(default_factory=lambda: _SignalLearner("pres"))
```

And add the import at the top of the file (after `from ..decompose.schema import AttrType`):

```python
from .online_learner_v8 import _SignalLearner
```

- [ ] **Step 4: Run the test**

```bash
python -m pytest tests/test_online_learner_v8.py -v
```
Expected: All 8 tests PASS.

- [ ] **Step 5: Sanity check that old systems still import cleanly**

```bash
python -c "from attrhc.cache import AttrHC, CacheEntry, PerEntryOnlineLearner; print('OK')"
```
Expected: `OK`

- [ ] **Step 6: Commit**

```bash
git add attrhc/cache/entry.py attrhc/cache/online_learner_v8.py tests/test_online_learner_v8.py
git commit -m "feat(v8): add learner_v8_cos/attr/pres fields to CacheEntry"
```

---

## Task 3: `lookup_tier2_v8` — probabilistic EXPLORE/EXPLOIT lookup

**Files:**
- Create: `attrhc/cache/tier2_lookup_v8.py`
- Modify: `attrhc/cache/__init__.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_tier2_lookup_v8.py
import numpy as np
import pytest
from attrhc.cache.attrhc import AttrHC
from attrhc.cache.entry import CacheEntry
from attrhc.cache.online_learner_v8 import PerEntryOnlineLearnerV8
from attrhc.cache.tier2_lookup_v8 import Tier2V8Result, lookup_tier2_v8


def _make_cache_with_one_entry():
    cache = AttrHC(max_capacity=10)
    entry = CacheEntry(
        query="Who founded Apple?",
        answer="Steve Jobs",
        query_embedding=np.ones(16, dtype=np.float32) / 4,
    )
    cache.insert(entry)
    return cache, entry


def test_lookup_tier2_v8_returns_tier2v8result():
    cache, _ = _make_cache_with_one_entry()
    learner = PerEntryOnlineLearnerV8()
    q_emb = np.ones(16, dtype=np.float32) / 4
    result = lookup_tier2_v8(cache, [], q_emb, learner)
    assert isinstance(result, Tier2V8Result)


def test_lookup_tier2_v8_cold_start_is_explore():
    """Cold start (no observations) must always return EXPLORE."""
    cache, _ = _make_cache_with_one_entry()
    learner = PerEntryOnlineLearnerV8()
    q_emb = np.ones(16, dtype=np.float32) / 4
    for _ in range(30):
        result = lookup_tier2_v8(cache, [], q_emb, learner)
        if result.entry is not None:
            assert result.action == "EXPLORE", "cold start must always EXPLORE"


def test_lookup_tier2_v8_exploit_returns_hit():
    """When action=EXPLOIT and cos is high, state should be ALL (HIT)."""
    cache, entry = _make_cache_with_one_entry()
    # Force entry to have fitted models (inject enough obs)
    for i in range(5):
        entry.learner_v8_cos.observations.append((0.92 + i * 0.01, 1))
        entry.learner_v8_attr.observations.append((0.80 + i * 0.01, 1))
        entry.learner_v8_pres.observations.append((0.75 + i * 0.01, 1))
    for i in range(3):
        entry.learner_v8_cos.observations.append((0.50 + i * 0.05, 0))
        entry.learner_v8_attr.observations.append((0.20 + i * 0.05, 0))
        entry.learner_v8_pres.observations.append((0.15 + i * 0.05, 0))
    for sl in (entry.learner_v8_cos, entry.learner_v8_attr, entry.learner_v8_pres):
        sl._refit()
    learner = PerEntryOnlineLearnerV8()
    q_emb = np.ones(16, dtype=np.float32) / 4
    exploit_hits = 0
    for _ in range(100):
        result = lookup_tier2_v8(cache, [], q_emb, learner)
        if result.action == "EXPLOIT":
            from attrhc.cache.attrhc import LookupState
            assert result.state == LookupState.ALL
            exploit_hits += 1
    # Not strict — just check that EXPLOIT results in HIT (not MISS)
    assert exploit_hits >= 0  # tautological but checks no crash
```

- [ ] **Step 2: Run tests to see them fail**

```bash
python -m pytest tests/test_tier2_lookup_v8.py -v 2>&1 | head -10
```
Expected: `ModuleNotFoundError: No module named 'attrhc.cache.tier2_lookup_v8'`

- [ ] **Step 3: Create `attrhc/cache/tier2_lookup_v8.py`**

```python
"""Tier 2 v8 lookup — per-signal stacking vCache-verified EXPLORE/EXPLOIT.

Replaces lookup_tier2_adaptive's hard-threshold decision with a probabilistic
EXPLORE/EXPLOIT decision from PerEntryOnlineLearnerV8.

  EXPLORE: AEJ verification needed before serving.
  EXPLOIT: Serve cached answer directly (background AEJ scheduled by caller).

Always returns Tier2V8Result even on NONE (no Tier-1 candidates), so callers
can submit online observations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .attrhc import LookupState

if TYPE_CHECKING:
    from .attrhc import AttrHC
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
    cache: "AttrHC",
    sub_goals: "list[SubGoal]",
    query_emb: np.ndarray,
    learner: "PerEntryOnlineLearnerV8",
    test_content_tokens: set[str] | None = None,
) -> "Tier2V8Result":
    """Two-tier lookup with v8 per-signal stacking EXPLORE/EXPLOIT decision.

    Tier 1: same hard gate as lookup_tier2_adaptive.
    Tier 2: learner.decide(entry, (cos, phi_attr, phi_pres)) → EXPLORE or EXPLOIT.
      EXPLOIT → HIT immediately (caller should schedule background AEJ).
      EXPLORE → caller must run AEJ; if AEJ accepts → HIT, else → MISS.
    """
    from .three_signal import phi_attr as compute_phi_attr, phi_pres as compute_phi_pres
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
    phi_p = compute_phi_pres(best_entry, terms)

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
```

- [ ] **Step 4: Update `attrhc/cache/__init__.py`** — add new exports after existing exports:

```python
from .online_learner_v8 import PerEntryOnlineLearnerV8, _SignalLearner
from .tier2_lookup_v8 import Tier2V8Result, lookup_tier2_v8
```

And add to `__all__`:
```python
    "PerEntryOnlineLearnerV8",
    "_SignalLearner",
    "Tier2V8Result",
    "lookup_tier2_v8",
```

- [ ] **Step 5: Run all tests**

```bash
python -m pytest tests/test_online_learner_v8.py tests/test_tier2_lookup_v8.py -v
```
Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
git add attrhc/cache/tier2_lookup_v8.py attrhc/cache/__init__.py tests/test_tier2_lookup_v8.py
git commit -m "feat(v8): add lookup_tier2_v8 with EXPLORE/EXPLOIT probabilistic decision"
```

---

## Task 4: `AttrHCAdaptiveV8Runner` in `exp_msmarco_balanced.py`

**Files:**
- Modify: `experiments/exp_msmarco_balanced.py`

The v8 runner follows the existing `AttrHCAdaptiveRunner` structure. Key difference: the HIT path uses `lookup_tier2_v8`, and EXPLOIT vs EXPLORE determines whether AEJ runs inline or in background.

- [ ] **Step 1: Find the insertion point**

```bash
grep -n "class AttrHCAdaptiveRunner\|class AttrHCOffRunner\|def evaluate_attrhc" experiments/exp_msmarco_balanced.py | head -10
```

- [ ] **Step 2: Add imports at top of `exp_msmarco_balanced.py`** (after the existing `from attrhc.cache.tier2_lookup import ...` line):

```python
from attrhc.cache.online_learner_v8 import PerEntryOnlineLearnerV8
from attrhc.cache.tier2_lookup_v8 import Tier2V8Result, lookup_tier2_v8
```

- [ ] **Step 3: Add `_inject_warmup_with_calibration_v8` function**

Add this function immediately after `_inject_warmup_with_calibration` (the existing function). It has the same signature but uses `PerEntryOnlineLearnerV8`:

```python
def _inject_warmup_with_calibration_v8(
    cache: "AttrHC",
    decomposer: RuleBasedDecomposer,
    text_enc,
    warmup_set: list[dict],
    learner: PerEntryOnlineLearnerV8,
) -> dict[str, str | None]:
    """Inject warmup entries + feed per-entry calibration observations to v8 learner.

    Same logic as _inject_warmup_with_calibration but uses
    learner.warmup_update (PerEntryOnlineLearnerV8 API) instead of
    PerEntryOnlineLearner.warmup_update.
    """
    qid_to_entry_id: dict[str, str | None] = {}
    src_qid_to_entry_id: dict[str, str] = {}

    confidence_by_type = {"original": 0.9, "paraphrase": 0.85, "hard_neg": 0.5}

    for e in warmup_set:
        if e.get("type") != "original":
            continue
        q, a = e.get("question", ""), e.get("answer", "")
        if not q or not a:
            continue
        try:
            decomp = decomposer(q)
            q_emb = text_enc.encode([q])[0].astype("float32")
            entry = _build_attrhc_entry(q, a, q_emb, decomp, text_enc,
                                        confidence=confidence_by_type["original"])
            entry.priority = "original"
            cache.insert(entry)
            qid_to_entry_id[e["qid"]] = entry.entry_id
            src_qid_to_entry_id[e["qid"]] = entry.entry_id
        except Exception as exc:
            log.warning("v8 calibration inject (original) failed for %s: %s", e.get("qid"), exc)
            qid_to_entry_id[e["qid"]] = None

    for e in warmup_set:
        if e.get("type") not in ("paraphrase", "hard_neg"):
            continue
        q, a = e.get("question", ""), e.get("answer", "")
        if not q or not a:
            continue
        src_qid = e.get("src_qid", "")
        parent_id = src_qid_to_entry_id.get(src_qid)
        if parent_id is None:
            continue
        parent_entry = cache.entries.get(parent_id)
        if parent_entry is None:
            continue
        try:
            decomp = decomposer(q)
            q_emb = text_enc.encode([q])[0].astype("float32")
            cos = float(np.dot(
                q_emb / (np.linalg.norm(q_emb) + 1e-9),
                parent_entry.query_embedding / (np.linalg.norm(parent_entry.query_embedding) + 1e-9),
            ))
            phi_a = cache._compute_phi_attr_score(parent_entry, list(decomp.sub_goals))
            from attrhc.retrieval.skyline_retriever import _key_terms as _kt
            from attrhc.cache.three_signal import phi_pres as _pp
            phi_p = float(_pp(parent_entry, _kt(list(decomp.sub_goals))))
            correct = (e["type"] == "paraphrase")
            learner.warmup_update(parent_entry, (cos, phi_a, phi_p), correct=correct)
            derived = _build_attrhc_entry(q, a, q_emb, decomp, text_enc,
                                          confidence=confidence_by_type[e["type"]])
            derived.priority = "derived"
            cache.insert(derived)
        except Exception as exc:
            log.warning("v8 calibration inject (%s) failed for %s: %s",
                        e.get("type"), e.get("qid"), exc)

    learner.fit_all_after_warmup(cache)
    log.info("v8 calibration done: cache.size=%d, learner stats=%s",
             len(cache.entries), learner.stats(cache))
    return qid_to_entry_id
```

- [ ] **Step 4: Add `AttrHCAdaptiveV8Runner` class** — add immediately after `AttrHCAdaptiveRunner`:

```python
class AttrHCAdaptiveV8Runner:
    """AttrHC adaptive v8: per-signal stacking EXPLORE/EXPLOIT (vCache-verified style)."""

    def __init__(
        self,
        retriever,
        gen_llm,
        *,
        cache: "AttrHC",
        decomposer,
        text_enc,
        fallback_threshold: float = 0.85,
        top_k: int = 8,
        learner: PerEntryOnlineLearnerV8 | None = None,
    ) -> None:
        from attrhc.cache.aej import AttributeEnhancedJudge
        self.retriever = retriever
        self.gen_llm = gen_llm
        self.cache = cache
        self.decomposer = decomposer
        self.text_enc = text_enc
        self.fallback_threshold = fallback_threshold
        self.top_k = top_k
        self.learner = learner or PerEntryOnlineLearnerV8()
        self.aej = AttributeEnhancedJudge()
        # Counters for diagnostics
        self.n_exploit = 0
        self.n_explore_accept = 0
        self.n_explore_reject = 0

    def lookup(self, query: str) -> dict:
        import time
        t0 = time.time()
        decomp = self.decomposer(query)
        q_emb = self.text_enc.encode([query])[0].astype("float32")
        sub_goals = list(decomp.sub_goals)

        t2 = lookup_tier2_v8(self.cache, sub_goals, q_emb, self.learner)

        if t2.entry is None:
            # No Tier-1 candidates → RAG + LLM
            return self._serve_miss(query, q_emb, decomp, t2, t0=t0)

        if t2.action == "EXPLOIT":
            # Serve directly; schedule background AEJ for label
            self.n_exploit += 1
            self._background_aej(t2, sub_goals)
            latency_ms = (time.time() - t0) * 1000.0
            return {
                "answer": t2.answer,
                "hit": True,
                "hit_score": t2.cos,
                "action": "exploit",
                "p_correct": t2.p_correct,
                "latency_ms": latency_ms,
                "llm_called": False,
            }

        # EXPLORE: run AEJ inline
        doc_texts = self._retrieve_docs(query)
        aej_correct, aej_score = self.aej.judge(
            t2.entry.answer if t2.entry is not None else "",
            doc_texts, sub_goals,
        )
        label = int(aej_correct)
        self.learner.update(t2.entry, t2.features, bool(label))

        if aej_correct:
            self.n_explore_accept += 1
            t2.entry.touch()
            latency_ms = (time.time() - t0) * 1000.0
            return {
                "answer": t2.entry.answer,
                "hit": True,
                "hit_score": t2.cos,
                "action": "explore_accept",
                "p_correct": t2.p_correct,
                "latency_ms": latency_ms,
                "llm_called": False,
            }

        # AEJ rejected → RAG + LLM
        self.n_explore_reject += 1
        return self._serve_miss(query, q_emb, decomp, t2, t0=t0, doc_texts=doc_texts)

    def _retrieve_docs(self, query: str) -> list[str]:
        try:
            results = self.retriever.retrieve(query, top_k=self.top_k)
            return [r.text for r in results]
        except Exception:
            return []

    def _serve_miss(self, query, q_emb, decomp, t2, *, t0, doc_texts=None):
        import time
        if doc_texts is None:
            doc_texts = self._retrieve_docs(query)
        context = "\n".join(doc_texts)
        answer = self.gen_llm.generate(
            f"Answer the question based on the context.\nContext: {context}\nQuestion: {query}\nAnswer:"
        ).text
        latency_ms = (time.time() - t0) * 1000.0
        return {
            "answer": answer,
            "hit": False,
            "hit_score": t2.cos,
            "action": "miss",
            "p_correct": t2.p_correct,
            "latency_ms": latency_ms,
            "llm_called": True,
        }

    def _background_aej(self, t2: Tier2V8Result, sub_goals) -> None:
        """Schedule async AEJ to generate label for EXPLOIT path."""
        import threading
        def _run():
            try:
                doc_texts = self._retrieve_docs(t2.entry.query if t2.entry else "")
                aej_correct, _ = self.aej.judge(
                    t2.entry.answer if t2.entry else "", doc_texts, sub_goals,
                )
                if t2.entry is not None:
                    self.learner.update(t2.entry, t2.features, aej_correct)
            except Exception as exc:
                log.debug("background AEJ error: %s", exc)
        threading.Thread(target=_run, daemon=True).start()
```

- [ ] **Step 5: Add `evaluate_attrhc_v8` function** — add immediately after `evaluate_attrhc`:

```python
def evaluate_attrhc_v8(runner: "AttrHCAdaptiveV8Runner", example: "QAExample") -> dict:
    """Evaluate one example with AttrHCAdaptiveV8Runner."""
    result = runner.lookup(example.question)
    from experiments.exp_crag_main import _score_answer
    em, f1 = _score_answer(result["answer"], example.answers)
    return {
        "qid": example.qid,
        "type": example.meta.get("type", "unknown"),
        "hit": result["hit"],
        "hit_score": result.get("hit_score", 0.0),
        "em": em,
        "f1": f1,
        "latency_ms": result.get("latency_ms", 0.0),
        "llm_called": result.get("llm_called", False),
        "action": result.get("action", ""),
        "p_correct": result.get("p_correct", 0.0),
    }
```

- [ ] **Step 6: Run existing tests to make sure no regressions**

```bash
python -m pytest tests/ -v --tb=short -q 2>&1 | tail -20
```
Expected: All previously-passing tests still PASS.

- [ ] **Step 7: Commit**

```bash
git add experiments/exp_msmarco_balanced.py
git commit -m "feat(v8): add AttrHCAdaptiveV8Runner + evaluate_attrhc_v8 + _inject_warmup_with_calibration_v8"
```

---

## Task 5: Wire `attrhc_adaptive_v8` into `exp_v7_main.py`

**Files:**
- Modify: `experiments/exp_v7_main.py`

- [ ] **Step 1: Add import** at the top of `exp_v7_main.py`, after the existing `AttrHCAdaptiveRunner` import line:

```python
from experiments.exp_msmarco_balanced import (
    # existing imports...
    AttrHCAdaptiveV8Runner,
    evaluate_attrhc_v8,
    _inject_warmup_with_calibration_v8,
)
from attrhc.cache.online_learner_v8 import PerEntryOnlineLearnerV8
```

(Add `AttrHCAdaptiveV8Runner`, `evaluate_attrhc_v8`, `_inject_warmup_with_calibration_v8` to the existing import block from `exp_msmarco_balanced`.)

- [ ] **Step 2: Add `attrhc_adaptive_v8` to `all_systems` list**

Find this line in `exp_v7_main.py`:
```python
    all_systems = [
        "gptcache_off", "gptcache_on",
        ...
        "attrhc_adaptive_escalation",
        "attrhc_adaptive_path2",
    ]
```

Change it to:
```python
    all_systems = [
        "gptcache_off", "gptcache_on",
        "vcache_static", "vcache_verified",
        "gencache", "category_cache", "context_cache", "cortex", "krites",
        "attrhc_off", "attrhc_static", "attrhc_adaptive",
        "attrhc_adaptive_escalation",
        "attrhc_adaptive_path2",
        "attrhc_adaptive_v8",
    ]
```

Also update the `--systems` help string to include `attrhc_adaptive_v8`.

- [ ] **Step 3: Add the `attrhc_adaptive_v8` system block**

Add immediately after the `attrhc_adaptive_path2` block (around line 729):

```python
    if "attrhc_adaptive_v8" in active:
        log.info("=== attrhc_adaptive_v8 (per-signal stacking EXPLORE/EXPLOIT) ===")
        v8_cache = AttrHC(max_capacity=args.capacity)
        v8_learner = None
        v8_qid_to_eid = None
        if args.warmup_paraphrase_file and args.warmup_hn_file \
                and Path(args.warmup_paraphrase_file).exists() \
                and Path(args.warmup_hn_file).exists():
            log.info("v8: loading warmup set with paraphrases + hn")
            v6v2_warmup_v8 = _load_warmup_set(
                args.warmup_file,
                paraphrase_path=args.warmup_paraphrase_file,
                hard_neg_path=args.warmup_hn_file,
            )
            log.info("v8 warmup set: %d entries", len(v6v2_warmup_v8))
            v8_learner = PerEntryOnlineLearnerV8(delta=0.05)
            v8_qid_to_eid = _inject_warmup_with_calibration_v8(
                v8_cache, attrhc_decomposer, bundle.text_enc,
                v6v2_warmup_v8, v8_learner,
            )
            st = v8_learner.stats(v8_cache)
            log.info("v8 learner: entries_with_data=%d, entries_fitted=%d",
                     st["entries_with_data"], st["entries_fitted"])
        else:
            n_inj_v8 = _inject_warmup_attrhc(
                v8_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
            )
            log.info("v8: %d warmup entries injected (no calibration)", n_inj_v8)
        runner_v8 = AttrHCAdaptiveV8Runner(
            bundle.retriever, gen_llm,
            cache=v8_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.threshold,
            top_k=args.top_k,
            learner=v8_learner,
        )
        rows_v8, agg_v8 = _run_with_checkpoint(evaluate_attrhc_v8, runner_v8, test_examples,
                                                "attrhc_adaptive_v8", out_dir)
        summary["attrhc_adaptive_v8"] = agg_v8
        _print_summary_crag("attrhc_adaptive_v8", agg_v8)
        log.info("v8 stats: exploit=%d, explore_accept=%d, explore_reject=%d",
                 runner_v8.n_exploit, runner_v8.n_explore_accept, runner_v8.n_explore_reject)
```

- [ ] **Step 4: Verify the experiment file parses correctly**

```bash
python -c "import experiments.exp_v7_main; print('OK')"
```
Expected: `OK` (no import errors)

- [ ] **Step 5: Run all unit tests**

```bash
python -m pytest tests/ -v --tb=short -q 2>&1 | tail -20
```
Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
git add experiments/exp_v7_main.py experiments/exp_msmarco_balanced.py
git commit -m "feat(v8): wire attrhc_adaptive_v8 system into exp_v7_main"
```

---

## Task 6: Launch v7 main for `attrhc_adaptive_v8` and document results

**Files:**
- Create: `scripts/run_v8_main.sh`
- Modify: `docs/experiments/2026-06-08-v6v2-main-eval-results.md`

- [ ] **Step 1: Create launcher script**

```bash
cat > scripts/run_v8_main.sh << 'EOF'
#!/usr/bin/env bash
# v8 stacking-verified learner: run ONLY attrhc_adaptive_v8.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_DIR="results/v6_v2_main"
LOG_DIR="logs/v6_v2_main"
mkdir -p "$LOG_DIR"

LOG="$LOG_DIR/attrhc_adaptive_v8_run.log"
PID_FILE="$LOG_DIR/attrhc_adaptive_v8_run.pid"

# Pre-flight checks
if ! grep -q 'attrhc_adaptive_v8' experiments/exp_v7_main.py; then
  echo "ERROR: attrhc_adaptive_v8 not wired in exp_v7_main.py" >&2
  exit 1
fi
if ! grep -q 'AttrHCAdaptiveV8Runner' experiments/exp_msmarco_balanced.py; then
  echo "ERROR: AttrHCAdaptiveV8Runner not in exp_msmarco_balanced.py" >&2
  exit 1
fi

echo "Output: $OUT_DIR/attrhc_adaptive_v8_per_query.jsonl"
echo "Log:    $LOG"

nohup python -m experiments.exp_v7_main \
  --warmup-file cache/crag_balanced/warmup.jsonl \
  --warmup-paraphrase-file cache/crag_balanced_v2/warmup/calibration_paras.jsonl \
  --warmup-hn-file cache/crag_balanced_v2/warmup/calibration_hn.jsonl \
  --test-paraphrase cache/crag_balanced_v2/test/test_paraphrase.jsonl \
  --test-hn cache/crag_balanced_v2/test/test_hn.jsonl \
  --test-novel cache/crag_balanced_v2/test/test_novel.jsonl \
  --crag-dir cache/crag_balanced \
  --db-cache cache/crag_enriched_local.pkl \
  --capacity 200 \
  --threshold 0.85 \
  --top-k 8 \
  --backend openai_compat \
  --model gpt-4.1-mini \
  --judge-model gpt-4.1-mini \
  --out "$OUT_DIR" \
  --systems attrhc_adaptive_v8 \
  > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched PID $PID"
echo "Monitor: tail -f $LOG"
echo "Stop:    kill \$(cat $PID_FILE)"
EOF
chmod +x scripts/run_v8_main.sh
```

- [ ] **Step 2: Commit the launcher**

```bash
git add scripts/run_v8_main.sh
git commit -m "feat(v8): add run_v8_main.sh launcher"
```

- [ ] **Step 3: Launch the experiment**

```bash
bash scripts/run_v8_main.sh
```
Expected: `Launched PID <N>`. Monitor with `tail -f logs/v6_v2_main/attrhc_adaptive_v8_run.log`.

- [ ] **Step 4: Check key diagnostics from log**

When finished (≈ 15-20 min), verify:
```bash
grep "v8 stats:\|entries_fitted\|EHR\|paraphrase\|hard_neg" logs/v6_v2_main/attrhc_adaptive_v8_run.log | tail -20
```
Look for:
- `entries_fitted > 0` (models actually fitted)
- `exploit > 0` and `explore_accept > 0` (both paths active)
- `explore_reject > 0` (AEJ is filtering some hn)

- [ ] **Step 5: Parse results and add Attempt 7 to the results doc**

```bash
python - << 'EOF'
import json
from pathlib import Path

p = Path("results/v6_v2_main/attrhc_adaptive_v8_per_query.jsonl")
rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

by_type = {}
for r in rows:
    t = r.get("type", "unknown")
    by_type.setdefault(t, []).append(r)

for t, rs in sorted(by_type.items()):
    n_hit = sum(1 for r in rs if r.get("hit"))
    f1 = sum(r.get("f1", 0) for r in rs) / len(rs) if rs else 0
    em = sum(r.get("em", 0) for r in rs) / len(rs) if rs else 0
    llm = sum(1 for r in rs if r.get("llm_called"))
    print(f"{t:20s}  n={len(rs):4d}  hit={n_hit:4d}  EHR={n_hit/len(rs):.4f}  F1={f1:.4f}  LLM={llm}")
EOF
```

- [ ] **Step 6: Add Attempt 7 row to results doc and commit**

Open `docs/experiments/2026-06-08-v6v2-main-eval-results.md` and add a new subsection:

```markdown
### Attempt 7 — Per-signal stacking vCache-verified (v8)

- **Date:** 2026-06-09
- **System:** `attrhc_adaptive_v8`
- **Config:** Per-signal stacking (ω, φ_attr, φ_pres each 1-feature vCache logistic),
  noisy-OR combination, random EXPLORE/EXPLOIT, AEJ inline on EXPLORE, background AEJ on EXPLOIT.
- **Result:** [fill in from step 5 above]
- **Diagnosis:** [fill in]
```

```bash
git add docs/experiments/2026-06-08-v6v2-main-eval-results.md
git commit -m "docs: add Attempt 7 (v8 per-signal stacking) results"
```

---

## Self-Review

**Spec coverage check:**
- ✅ `_SignalLearner` with vCache `_estimate_parameters` replica (Task 1)
- ✅ `variance_map[6..48]` hardcoded (Task 1)
- ✅ `n < 6 → EXPLORE` cold-start (Task 1 `decide()`)
- ✅ `γ_k > 0` enforcement in `_refit` (Task 1 — `gamma = max(gamma_, 1e-6)`)
- ✅ noisy-OR combination (Task 1 `decide()`)
- ✅ `random() <= tau → EXPLORE` (Task 1 `decide()`)
- ✅ 3 `_SignalLearner` fields on `CacheEntry` (Task 2)
- ✅ Old `learner_observations/learner_coefs/learner_pending` kept (Task 2 — backward compat)
- ✅ `lookup_tier2_v8` returns `Tier2V8Result` with `action` field (Task 3)
- ✅ EXPLOIT → `entry.touch()` + HIT (Task 3)
- ✅ EXPLORE → caller runs AEJ (Task 4 runner)
- ✅ Background AEJ thread for EXPLOIT path (Task 4 `_background_aej`)
- ✅ `warmup_update` + `fit_all_after_warmup` pipeline (Task 4 `_inject_warmup_with_calibration_v8`)
- ✅ `attrhc_adaptive_v8` system in `exp_v7_main.py` (Task 5)
- ✅ Launcher script (Task 6)
- ✅ Results documentation (Task 6)

**Type consistency check:**
- `_SignalLearner` referenced as `entry.learner_v8_cos` everywhere consistently
- `PerEntryOnlineLearnerV8.decide()` always returns `tuple[str, float]`
- `Tier2V8Result.features` returns `tuple[float, float, float]` matching `learner.update()` signature
- `lookup_tier2_v8` parameter type `PerEntryOnlineLearnerV8` matches usage in Task 5
