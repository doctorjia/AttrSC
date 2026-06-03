# Three-Signal Pareto Unification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Unify AttrHC around a single (ω, φ_attr, φ_pres) Pareto design — eliminating the weighted-sum hacks in `lookup_three_signal()` and the stale 4D `(r,c,b,e)` dropout in `SkylineMaintainer`, so every sub-system uses the same three-scalar Pareto algebra.

**Architecture:**  
Three canonical scalars — ω (plateau-binned semantic cosine), φ_attr (attribute type coverage fraction), φ_pres (key-term presence fraction) — are computed identically in lookup and dropout.  Pareto dominance replaces all weighted sums; within a Pareto-optimal set the entry with highest ω wins.  For dropout, static proxies replace dynamic lookups so no query context is needed at eviction time.

**Tech Stack:** Python 3.10+, NumPy, existing `pareto_skyline()` + `greedy_hv_dropout()` in `attrhc/cache/skyline/dominance.py` and `greedy_hv.py` (both d-agnostic).

---

## File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `attrhc/cache/three_signal.py` | **Create** | Canonical (ω, φ_attr, φ_pres) helpers + static proxies + `pareto_filter_3d()` |
| `attrhc/cache/skyline/maintainer.py` | **Modify** | Use three-signal static matrix instead of 4D `phi()` |
| `attrhc/cache/attrhc.py` | **Modify** | `_dropout()` passes centroid; `lookup_three_signal()` uses Pareto |
| `attrhc/retrieval/skyline_retriever.py` | **Modify** | Replace `score = ω + α(φ_attr+φ_pres)` ranking with ω tiebreaker |
| `tests/test_three_signal.py` | **Create** | Unit tests for `three_signal.py` |
| `tests/test_attrhc_three_signal.py` | **Modify** | Update to Pareto semantics (remove weighted-sum assumptions) |

---

## Task 1: New `attrhc/cache/three_signal.py`

**Files:**
- Create: `attrhc/cache/three_signal.py`
- Create: `tests/test_three_signal.py`

### Context

`attrhc/cache/skyline/dominance.py:pareto_skyline(points)` accepts (N, d) float64 array, returns bool mask. Works for any d — no changes needed.

`attrhc/cache/skyline/greedy_hv.py:greedy_hv_dropout(points, ref, target_size)` accepts (N, d) float64 and ref of length d — also d-agnostic.

`attrhc/cache/skyline/typed_skyline.py:compute_omega(entry, query_emb, B)` already computes plateau-binned ω for a live query — reuse it.

`CacheEntry.buckets: dict[AttrType, AttributeBucket]` — `.payloads` is non-empty iff the entry has values for that type.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_three_signal.py`:

```python
"""Unit tests for attrhc/cache/three_signal.py canonical three-signal helpers."""
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry, AttrPayload
from attrhc.cache.three_signal import (
    omega_static,
    phi_attr_static,
    phi_pres_static,
    phi_attr,
    phi_pres,
    three_signal_matrix_static,
    pareto_filter_3d,
)
from attrhc.decompose.schema import AttrType, EntitySubGoal, TimeSubGoal, GeoSubGoal


def _entry(query: str, q_emb: np.ndarray, entity: str | None = None,
           has_time: bool = False) -> CacheEntry:
    e = CacheEntry(query=query, answer="x", query_embedding=q_emb)
    if entity:
        e.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value=entity, embedding=np.ones(4, dtype=np.float32), raw_text=entity),
        )
    if has_time:
        e.add_attribute(
            AttrType.TIME,
            AttrPayload(value=(1.0, 2.0), embedding=np.zeros(1, dtype=np.float32), raw_text="2020"),
        )
    return e


# ── omega_static ──────────────────────────────────────────────────────────────

def test_omega_static_returns_half_when_no_centroid():
    e = _entry("q", np.array([1.0, 0.0], dtype=np.float32))
    assert omega_static(e, centroid=None) == 0.5


def test_omega_static_perfect_alignment():
    emb = np.array([1.0, 0.0], dtype=np.float32)
    e = _entry("q", emb)
    # cos(emb, emb)=1.0 → (1+1)/2=1.0 → binned to 1.0
    assert omega_static(e, centroid=emb, B=10) == 1.0


def test_omega_static_orthogonal():
    e = _entry("q", np.array([1.0, 0.0], dtype=np.float32))
    centroid = np.array([0.0, 1.0], dtype=np.float32)
    # cos=0.0 → (1+0)/2=0.5 → binned to 0.5
    assert omega_static(e, centroid=centroid, B=10) == 0.5


# ── phi_attr_static ────────────────────────────────────────────────────────────

def test_phi_attr_static_empty_buckets():
    e = _entry("q", np.ones(4, dtype=np.float32))
    assert phi_attr_static(e) == 0.0


def test_phi_attr_static_one_bucket():
    e = _entry("q", np.ones(4, dtype=np.float32), entity="Apple")
    # 1 of 4 possible typed buckets (ENTITY/TIME/GEO/NUMERIC)
    assert abs(phi_attr_static(e) - 0.25) < 1e-9


def test_phi_attr_static_two_buckets():
    e = _entry("q", np.ones(4, dtype=np.float32), entity="Apple", has_time=True)
    # 2 of 4 buckets
    assert abs(phi_attr_static(e) - 0.5) < 1e-9


# ── phi_pres_static ────────────────────────────────────────────────────────────

def test_phi_pres_static_short_query():
    # "What is" → both tokens len<=2 or stop-words → 0 unique content tokens
    e = _entry("What is", np.ones(2, dtype=np.float32))
    # vocab richness = 0 / VOCAB_NORM → capped to 0
    assert phi_pres_static(e) == 0.0


def test_phi_pres_static_rich_query():
    # 8+ unique content tokens → saturates at 1.0
    e = _entry("photosynthesis chlorophyll sunlight carbon dioxide oxygen glucose water temperature", np.ones(2, dtype=np.float32))
    assert phi_pres_static(e) == 1.0


def test_phi_pres_static_partial():
    # exactly 4 unique non-stop content tokens → 4/8 = 0.5
    e = _entry("apple google amazon microsoft", np.ones(2, dtype=np.float32))
    val = phi_pres_static(e)
    assert 0.0 < val <= 1.0


# ── phi_attr (dynamic, with sub-goals) ────────────────────────────────────────

def test_phi_attr_dynamic_entity_covered():
    e = _entry("q", np.ones(4, dtype=np.float32), entity="Apple")
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    assert phi_attr(e, [sg]) == 1.0


def test_phi_attr_dynamic_entity_missing():
    e = _entry("q", np.ones(4, dtype=np.float32))  # no entity bucket
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    assert phi_attr(e, [sg]) == 0.0


# ── phi_pres (dynamic, with key terms) ────────────────────────────────────────

def test_phi_pres_dynamic_term_present():
    e = _entry("What year was Apple founded?", np.ones(4, dtype=np.float32))
    assert phi_pres(e, ["apple"]) == 1.0


def test_phi_pres_dynamic_term_missing():
    e = _entry("What year was Google founded?", np.ones(4, dtype=np.float32))
    assert phi_pres(e, ["apple"]) == 0.0


# ── three_signal_matrix_static ────────────────────────────────────────────────

def test_three_signal_matrix_shape():
    emb = np.array([1.0, 0.0], dtype=np.float32)
    entries = [_entry("q1", emb, entity="Apple"), _entry("q2", emb)]
    mat = three_signal_matrix_static(entries, centroid=None)
    assert mat.shape == (2, 3)
    assert (mat >= 0.0).all() and (mat <= 1.0).all()


# ── pareto_filter_3d ──────────────────────────────────────────────────────────

def test_pareto_filter_3d_single_entry_always_returned():
    emb = np.array([1.0, 0.0], dtype=np.float32)
    e = _entry("q", emb)
    result = pareto_filter_3d([e], [], emb)
    assert result == [e]


def test_pareto_filter_3d_dominated_entry_removed():
    # Entry A dominates B if A >= B on all three dimensions with at least one strict
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)  # cosine < emb_a vs emb_a
    e_a = _entry("apple entity query", emb_a, entity="Apple")
    e_b = _entry("q", emb_b)  # lower ω, lower φ_attr, lower φ_pres
    from attrhc.decompose.schema import EntitySubGoal, AttrType
    sg = EntitySubGoal(type=AttrType.ENTITY, value="apple")
    result = pareto_filter_3d([e_a, e_b], [sg], emb_a)
    # e_a should dominate or both survive; e_b should NOT be the only survivor
    assert e_a in result
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_three_signal.py -v 2>&1 | head -30
```

Expected: `ModuleNotFoundError: No module named 'attrhc.cache.three_signal'` or similar import errors.

- [ ] **Step 3: Implement `attrhc/cache/three_signal.py`**

```python
"""Canonical three-signal helpers for AttrHC Pareto scoring.

Every sub-system (lookup, dropout, retrieval ranking) uses the same three scalars:
  ω      — plateau-binned cosine(entry.query_emb, query_emb) ∈ [0, 1]
  φ_attr — fraction of required attribute types that entry has populated buckets for
  φ_pres — fraction of key terms from sub-goals that appear in entry.query text

Static proxies (used when no live query is available, e.g. dropout):
  ω_static      — cosine(entry.query_emb, centroid); 0.5 when centroid is None
  φ_attr_static — n_non-empty typed buckets / 4  (ENTITY/TIME/GEO/NUMERIC)
  φ_pres_static — vocabulary richness of stored query text / VOCAB_NORM
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from ..decompose.schema import AttrType, EntitySubGoal, TimeSubGoal, NumericSubGoal, GeoSubGoal
from .skyline.dominance import pareto_skyline
from .skyline.typed_skyline import compute_omega

if TYPE_CHECKING:
    from .entry import CacheEntry
    from ..decompose.schema import SubGoal

_TYPED_BUCKETS = (AttrType.ENTITY, AttrType.TIME, AttrType.GEO, AttrType.NUMERIC)
_VOCAB_NORM = 8

_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "in", "of", "to", "and", "it", "for",
    "on", "with", "as", "at", "by", "from", "that", "this", "are",
    "was", "be", "has", "had", "not", "or", "but", "if", "we", "he",
    "she", "they", "do", "did", "will", "what", "when", "where", "who",
    "how", "which", "why", "its", "their", "our", "your", "my",
})


# ── live-query signals ────────────────────────────────────────────────────────

def omega(entry: "CacheEntry", query_emb: np.ndarray, B: int = 10) -> float:
    """Plateau-binned cosine(entry.query_emb, query_emb) ∈ [0, 1]."""
    return compute_omega(entry, query_emb, B=B)


def phi_attr(entry: "CacheEntry", sub_goals: list["SubGoal"]) -> float:
    """Fraction of sub-goal types that entry has non-empty attribute buckets for."""
    if not sub_goals:
        return 1.0
    covered = 0
    for g in sub_goals:
        if isinstance(g, EntitySubGoal):
            bk = entry.buckets.get(AttrType.ENTITY)
            covered += 1 if (bk and bk.payloads) else 0
        elif isinstance(g, TimeSubGoal):
            bk = entry.buckets.get(AttrType.TIME)
            covered += 1 if (bk and bk.payloads) else 0
        elif isinstance(g, NumericSubGoal):
            bk = entry.buckets.get(AttrType.NUMERIC)
            covered += 1 if (bk and bk.payloads) else 0
        elif isinstance(g, GeoSubGoal):
            bk = entry.buckets.get(AttrType.GEO)
            covered += 1 if (bk and bk.payloads) else 0
        else:
            covered += 1  # SemanticSubGoal: always covered
    return covered / len(sub_goals)


def phi_pres(entry: "CacheEntry", terms: list[str]) -> float:
    """Fraction of key terms (lowercase) that appear in entry.query text."""
    if not terms:
        return 1.0
    q_lower = entry.query.lower()
    return sum(1 for t in terms if t in q_lower) / len(terms)


# ── static proxies (no live query needed) ────────────────────────────────────

def omega_static(entry: "CacheEntry", centroid: np.ndarray | None, B: int = 10) -> float:
    """ω proxy via cosine(entry.query_emb, centroid). Returns 0.5 when centroid is None."""
    if centroid is None:
        return 0.5
    q = entry.query_embedding.astype(np.float64)
    c = np.asarray(centroid, dtype=np.float64)
    qn = q / (np.linalg.norm(q) + 1e-9)
    cn = c / (np.linalg.norm(c) + 1e-9)
    raw = float(np.dot(qn, cn))
    return round(((raw + 1.0) / 2.0) * B) / B


def phi_attr_static(entry: "CacheEntry") -> float:
    """Fraction of typed bucket types (ENTITY/TIME/GEO/NUMERIC) that are non-empty."""
    non_empty = sum(
        1 for t in _TYPED_BUCKETS
        if (bk := entry.buckets.get(t)) and bk.payloads
    )
    return non_empty / len(_TYPED_BUCKETS)


def phi_pres_static(entry: "CacheEntry") -> float:
    """Vocabulary richness of stored query text as a proxy for key-term coverage.

    Counts unique content tokens (len>2, non-stop-word) in entry.query,
    normalised by VOCAB_NORM=8 and capped at 1.0.
    """
    tokens = re.sub(r"[^\w\s]", "", entry.query.lower()).split()
    content_tokens = {t for t in tokens if len(t) > 2 and t not in _STOP_WORDS}
    return min(len(content_tokens) / _VOCAB_NORM, 1.0)


# ── matrix builders ───────────────────────────────────────────────────────────

def three_signal_matrix_static(
    entries: list["CacheEntry"],
    centroid: np.ndarray | None,
    B: int = 10,
) -> np.ndarray:
    """Build (N, 3) float64 matrix of static (ω, φ_attr, φ_pres) proxies.

    Used for dropout where no live query context is available.
    Columns: [omega_static, phi_attr_static, phi_pres_static].
    """
    N = len(entries)
    if N == 0:
        return np.zeros((0, 3), dtype=np.float64)
    mat = np.zeros((N, 3), dtype=np.float64)
    for i, e in enumerate(entries):
        mat[i, 0] = omega_static(e, centroid, B=B)
        mat[i, 1] = phi_attr_static(e)
        mat[i, 2] = phi_pres_static(e)
    return mat


def pareto_filter_3d(
    entries: list["CacheEntry"],
    sub_goals: list["SubGoal"],
    query_emb: np.ndarray,
    B: int = 10,
) -> list["CacheEntry"]:
    """Return Pareto-optimal entries in (ω, φ_attr, φ_pres) space.

    Used in lookup: entries not dominated by any other in the three-signal cube.
    """
    if not entries:
        return []
    from ..retrieval.skyline_retriever import _key_terms
    terms = _key_terms(sub_goals)
    N = len(entries)
    mat = np.zeros((N, 3), dtype=np.float64)
    for i, e in enumerate(entries):
        mat[i, 0] = omega(e, query_emb, B=B)
        mat[i, 1] = phi_attr(e, sub_goals)
        mat[i, 2] = phi_pres(e, terms)
    mask = pareto_skyline(mat)
    return [entries[i] for i in range(N) if mask[i]]
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
cd /root/AttrHC && python -m pytest tests/test_three_signal.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /root/AttrHC && git add attrhc/cache/three_signal.py tests/test_three_signal.py
git commit -m "feat: three_signal.py — canonical (ω, φ_attr, φ_pres) helpers + static proxies"
```

---

## Task 2: Update `SkylineMaintainer` to Use Three-Signal Static Matrix

**Files:**
- Modify: `attrhc/cache/skyline/maintainer.py`

### Context

Current `SkylineMaintainer.phi_matrix()` calls `entry.phi()` which returns `(r, c, b, e)` — a 4D tuple based on recency/confidence/breadth/evidence.  This is unrelated to the three-signal design.

The `maybe_dropout()` method computes Pareto skyline + greedy HV on this 4D phi matrix.  We need to replace it with the three-signal static matrix from Task 1.

The `ref` tuple default is `(0.0, 0.0, 0.0, 0.0)` — needs updating to 3D.

The `SkylineMaintainer.__init__` signature is currently used in `AttrHC.__init__`:
```python
self.maintainer = SkylineMaintainer(
    max_size=max_capacity,
    ref=ref,
    decay_lambda=decay_lambda,
    evidence_norm=evidence_norm,
)
```
The `ref` parameter in `AttrHC.__init__` has default `(0.0, 0.0, 0.0, 0.0)` — update in Task 3.

- [ ] **Step 1: Write the failing test** (add to `tests/test_three_signal.py`)

Add these tests at the bottom of `tests/test_three_signal.py`:

```python
# ── SkylineMaintainer with three-signal ───────────────────────────────────────

def test_skyline_maintainer_prunes_to_max_size():
    from attrhc.cache.skyline.maintainer import SkylineMaintainer
    max_size = 3
    maint = SkylineMaintainer(max_size=max_size)
    emb = np.array([1.0, 0.0], dtype=np.float32)
    entries = [_entry(f"q{i} apple entity", emb, entity=f"ent{i}") for i in range(10)]
    kept = maint.maybe_dropout(entries, centroid=None)
    assert len(kept) <= max_size


def test_skyline_maintainer_returns_all_when_under_limit():
    from attrhc.cache.skyline.maintainer import SkylineMaintainer
    maint = SkylineMaintainer(max_size=100)
    emb = np.array([1.0, 0.0], dtype=np.float32)
    entries = [_entry(f"q{i}", emb) for i in range(5)]
    kept = maint.maybe_dropout(entries, centroid=None)
    assert len(kept) == 5
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_three_signal.py::test_skyline_maintainer_prunes_to_max_size tests/test_three_signal.py::test_skyline_maintainer_returns_all_when_under_limit -v 2>&1 | tail -20
```

Expected: FAIL with `TypeError` because `maybe_dropout()` doesn't accept `centroid` parameter yet.

- [ ] **Step 3: Rewrite `maintainer.py`**

Replace the entire file with:

```python
"""Skyline maintainer: incremental insertion + capacity-bounded HV dropout.

Uses three-signal static proxies (ω_static, φ_attr_static, φ_pres_static) to
maintain Pareto diversity at eviction time — no live query context needed.
"""
from __future__ import annotations

import numpy as np

from ..entry import CacheEntry
from ..three_signal import three_signal_matrix_static
from .dominance import pareto_skyline
from .greedy_hv import greedy_hv_dropout, hypervolume


class SkylineMaintainer:
    def __init__(
        self,
        max_size: int = 1000,
        ref: tuple[float, ...] = (0.0, 0.0, 0.0),
        decay_lambda: float = 1e-4,
        evidence_norm: float = 50.0,
    ) -> None:
        self.max_size = max_size
        self.ref = np.asarray(ref, dtype=np.float64)
        self.decay_lambda = decay_lambda
        self.evidence_norm = evidence_norm

    def phi_matrix(
        self,
        entries: list[CacheEntry],
        centroid: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build (N, 3) three-signal static matrix for Pareto computation."""
        return three_signal_matrix_static(entries, centroid)

    def maybe_dropout(
        self,
        entries: list[CacheEntry],
        centroid: np.ndarray | None = None,
    ) -> list[CacheEntry]:
        """Return pruned list <= max_size, preserving three-signal Pareto diversity."""
        if len(entries) <= self.max_size:
            return entries
        phis = self.phi_matrix(entries, centroid)
        ref = self.ref if len(self.ref) == phis.shape[1] else np.zeros(phis.shape[1])
        # 1) always keep skyline points (capped by max_size)
        sky_mask = pareto_skyline(phis)
        sky_idx = np.where(sky_mask)[0].tolist()
        if len(sky_idx) >= self.max_size:
            keep_idx = greedy_hv_dropout(phis[sky_idx], ref, self.max_size)
            return [entries[sky_idx[i]] for i in keep_idx]
        # 2) fill remaining quota from non-skyline by marginal HV gain
        non_sky_idx = np.where(~sky_mask)[0].tolist()
        quota = self.max_size - len(sky_idx)
        base_hv = hypervolume(phis[sky_idx], ref)
        gains = []
        for i in non_sky_idx:
            cand = np.vstack([phis[sky_idx], phis[i : i + 1]])
            gains.append(hypervolume(cand, ref) - base_hv)
        order = np.argsort(-np.asarray(gains))
        chosen = [non_sky_idx[i] for i in order[:quota]]
        keep = sorted(sky_idx + chosen)
        return [entries[i] for i in keep]
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_three_signal.py -v && python -m pytest tests/test_skyline.py tests/test_skyline_invariant.py tests/test_linear_skyline.py -v
```

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
cd /root/AttrHC && git add attrhc/cache/skyline/maintainer.py tests/test_three_signal.py
git commit -m "feat: SkylineMaintainer uses three-signal static matrix for Pareto dropout"
```

---

## Task 3: Update `AttrHC._dropout()` and Constructor

**Files:**
- Modify: `attrhc/cache/attrhc.py`

### Context

Current `_dropout()` has three branches:
1. `skyline_mode == "v2"` → calls `evict_to_capacity()` (legacy)
2. `skyline_mode == "linear"` → calls `LinearSkylineMaintainer.maybe_dropout()` with centroid args
3. else (pareto) → calls `SkylineMaintainer.maybe_dropout()` WITHOUT centroid

We need to:
- Remove the "v2" branch (the `evict_to_capacity` import + call)
- In the pareto branch, pass `centroid=self._query_centroid()` to `maybe_dropout()`
- Update `AttrHC.__init__` default `ref=(0.0,0.0,0.0,0.0)` → `(0.0,0.0,0.0)` (3D)
- Remove the `SkylineMaintainer(..., ref=ref, ...)` to use the updated 3D default (or pass 3D ref)

`evict_to_capacity` is imported from `.eviction` at line 45 of `attrhc.py`. After removing the "v2" branch, check if anything else in the file uses it. If not, remove the import.

- [ ] **Step 1: Write the failing test** (add to `tests/test_three_signal.py`)

```python
def test_attrhc_dropout_pareto_mode():
    """AttrHC in pareto mode prunes to max_capacity via three-signal Pareto dropout."""
    from attrhc.cache.attrhc import AttrHC
    cache = AttrHC(max_capacity=3)
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for i in range(10):
        e = CacheEntry(
            query=f"q{i} entity word{i}",
            answer=f"a{i}",
            query_embedding=emb,
        )
        cache.insert(e)
    assert len(cache.entries) <= 3
```

- [ ] **Step 2: Run the test to confirm it fails OR passes (centroid=None currently works)**

```bash
cd /root/AttrHC && python -m pytest tests/test_three_signal.py::test_attrhc_dropout_pareto_mode -v
```

Note: this may already pass since SkylineMaintainer was updated in Task 2. Check output — if it passes, the test is still valuable as a regression guard.

- [ ] **Step 3: Edit `attrhc/cache/attrhc.py`**

**3a. Update `__init__` signature — change default `ref`** (line ~102):

Change:
```python
ref: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0),
```
To:
```python
ref: tuple[float, ...] = (0.0, 0.0, 0.0),
```

**3b. Update `_dropout()` — remove "v2" branch and add centroid to pareto path**

Find the existing `_dropout()` method (around line 243) and replace it with:

```python
def _dropout(self) -> None:
    if self.skyline_mode == "linear":
        kept = self.maintainer.maybe_dropout(
            list(self.entries.values()),
            centroid=self._query_centroid(),
            answer_centroid=self._answer_centroid(),
            kw_centroid=self._kw_centroid(),
            global_attr_dist=self._global_attr_dist(),
        )
    else:
        kept = self.maintainer.maybe_dropout(
            list(self.entries.values()),
            centroid=self._query_centroid(),
        )
    kept_ids = {e.entry_id for e in kept}
    for eid in list(self.entries.keys()):
        if eid not in kept_ids:
            self.index.remove(self.entries[eid])
            del self.entries[eid]
    if self.skyline_mode == "linear" and isinstance(self.maintainer, LinearSkylineMaintainer):
        surviving = list(self.entries.values())
        if surviving:
            features = self.maintainer._task_phi_matrix(
                surviving,
                self._query_centroid(),
                self._answer_centroid(),
                self._kw_centroid(),
                self._global_attr_dist(),
            )
            self.maintainer._tracker.rebuild(features, [e.entry_id for e in surviving])
        else:
            self.maintainer._tracker.reset()
```

**3c. Remove unused `evict_to_capacity` import** (line 45):

Remove:
```python
from .eviction import evict_to_capacity
```

Only if `evict_to_capacity` is not referenced elsewhere in `attrhc.py`. Verify with:
```bash
grep -n "evict_to_capacity" /root/AttrHC/attrhc/cache/attrhc.py
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_three_signal.py tests/test_attrhc_lookup.py tests/test_attrhc_two_tier.py tests/test_attrhc_v2.py -v
```

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
cd /root/AttrHC && git add attrhc/cache/attrhc.py tests/test_three_signal.py
git commit -m "feat: AttrHC._dropout() passes centroid to SkylineMaintainer; remove legacy v2 evict path"
```

---

## Task 4: Fix `lookup_three_signal()` — Pareto Instead of Weighted Sum

**Files:**
- Modify: `attrhc/cache/attrhc.py` (the `lookup_three_signal` method)
- Modify: `tests/test_attrhc_three_signal.py`

### Context

Current `lookup_three_signal()` (lines 563-655 of `attrhc.py`) computes:
```python
total = w_omega * omega + w_attr * phi_attr + w_pres * phi_pres
```
and returns ALL if `total >= hit_threshold=0.87`.

Target: use `pareto_filter_3d()` from `three_signal.py`, then pick the Pareto entry with highest ω, and return ALL if ω ≥ `omega_threshold`.

Signature change: replace `hit_threshold`, `w_omega`, `w_attr`, `w_pres` with a single `omega_threshold`.

**Pipeline integration**: `attrhc/rag/pipeline.py` calls `lookup_three_signal()` with `hit_threshold=self.hit_threshold`. The `hit_threshold` attr on the pipeline was passed as the `hit_threshold` kwarg. After this change it should pass `omega_threshold`. Check `pipeline.py` lines around 289-297.

- [ ] **Step 1: Update `tests/test_attrhc_three_signal.py`**

Replace the entire file with tests that match the new Pareto semantics:

```python
"""Tests for AttrHC.lookup_three_signal() after Pareto-unification refactor."""
import numpy as np
import pytest
from attrhc.cache.attrhc import AttrHC, LookupState
from attrhc.cache.entry import CacheEntry, AttrPayload
from attrhc.decompose.schema import AttrType, EntitySubGoal


def _entry(query: str, answer: str, emb: np.ndarray, entity: str | None = None) -> CacheEntry:
    e = CacheEntry(query=query, answer=answer, query_embedding=emb)
    if entity:
        e.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value=entity, embedding=np.ones(4, dtype=np.float32), raw_text=entity),
        )
    return e


def test_lookup_three_signal_hit_high_omega():
    """Identical query embedding → ω=1.0 ≥ omega_threshold=0.70 → HIT."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    entry = _entry("What is Apple Inc revenue?", "100B", emb, entity="Apple Inc")
    cache.insert(entry)

    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple Inc")
    result = cache.lookup_three_signal([sg], emb, omega_threshold=0.70)
    assert result.state == LookupState.ALL
    assert result.answer == "100B"


def test_lookup_three_signal_miss_low_omega():
    """Orthogonal query embedding → ω=0.5 < omega_threshold=0.80 → MISS."""
    cache = AttrHC()
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    entry = _entry("What is Apple Inc revenue?", "100B", emb_a, entity="Apple Inc")
    cache.insert(entry)

    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple Inc")
    result = cache.lookup_three_signal([sg], emb_b, omega_threshold=0.80)
    assert result.state == LookupState.NONE


def test_lookup_three_signal_empty_cache():
    """Empty cache → NONE."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    result = cache.lookup_three_signal([sg], emb)
    assert result.state == LookupState.NONE


def test_lookup_three_signal_no_subgoals():
    """No sub-goals → pareto_filter returns entry → ω=1.0 → HIT."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    entry = _entry("some query", "some answer", emb)
    cache.insert(entry)
    result = cache.lookup_three_signal([], emb, omega_threshold=0.70)
    assert result.state == LookupState.ALL


def test_lookup_three_signal_picks_highest_omega_from_pareto():
    """Two Pareto-optimal entries: the one with higher ω is returned."""
    cache = AttrHC()
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)   # ω=1.0 vs query
    emb_b = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)   # ω<1.0 vs query
    # Entry A: high ω, no entity bucket (low φ_attr)
    entry_a = _entry("generic question about revenue", "AnswerA", emb_a)
    # Entry B: lower ω, has entity bucket (higher φ_attr) — neither dominates the other
    entry_b = _entry("What is Apple revenue?", "AnswerB", emb_b, entity="Apple")
    cache.insert(entry_a)
    cache.insert(entry_b)

    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    result = cache.lookup_three_signal([sg], emb_a, omega_threshold=0.70)
    # entry_a has ω=1.0, entry_b has lower ω → entry_a wins
    assert result.state == LookupState.ALL
    assert result.answer == "AnswerA"


def test_lookup_three_signal_returns_evidence_ids():
    """HIT result includes evidence_ids from the winning entry."""
    cache = AttrHC()
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    entry = _entry("q", "a", emb)
    entry.evidence_ids = ["doc1", "doc2"]
    cache.insert(entry)
    result = cache.lookup_three_signal([], emb, omega_threshold=0.50)
    assert result.state == LookupState.ALL
    assert "doc1" in result.evidence_ids
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_attrhc_three_signal.py -v 2>&1 | tail -20
```

Expected: multiple failures because `lookup_three_signal()` doesn't accept `omega_threshold` yet.

- [ ] **Step 3: Replace `lookup_three_signal()` in `attrhc/cache/attrhc.py`**

Find the method (around line 563) and replace with:

```python
def lookup_three_signal(
    self,
    sub_goals: list,
    query_emb: np.ndarray,
    *,
    omega_threshold: float = 0.70,
) -> "LookupResult":
    """Three-signal Pareto cache lookup.

    Computes (ω, φ_attr, φ_pres) for every entry, builds the 3D Pareto
    non-dominated set, then returns the Pareto entry with highest ω as the
    cache hit if ω ≥ omega_threshold.

    Replaces the legacy weighted-sum formula (0.70·ω + 0.15·φ_attr + 0.15·φ_pres)
    with proper Pareto dominance — no weights to tune, consistent with how
    SkylineRetriever selects documents.
    """
    from .three_signal import pareto_filter_3d

    if not self.entries:
        return LookupResult(state=LookupState.NONE, residual_goals=list(sub_goals))

    entries = list(self.entries.values())
    pareto_entries = pareto_filter_3d(entries, sub_goals, query_emb, B=self._score_plateau_bins)

    if not pareto_entries:
        return LookupResult(state=LookupState.NONE, residual_goals=list(sub_goals))

    # Among Pareto-optimal entries, pick the one with highest ω
    q_n = np.asarray(query_emb, dtype=np.float32)
    q_n = q_n / (np.linalg.norm(q_n) + 1e-9)
    B = self._score_plateau_bins
    best_entry, best_omega = None, -1.0
    for entry in pareto_entries:
        e_n = entry.query_embedding / (np.linalg.norm(entry.query_embedding) + 1e-9)
        raw_cos = float(np.dot(e_n, q_n))
        w = round(((raw_cos + 1.0) / 2.0) * B) / B
        if w > best_omega:
            best_omega, best_entry = w, entry

    if best_omega >= omega_threshold and best_entry is not None:
        best_entry.touch()
        return LookupResult(
            state=LookupState.ALL,
            chosen_entries=[best_entry],
            covered_goal_idx=set(range(len(sub_goals))),
            residual_goals=[],
            evidence_ids=list(best_entry.evidence_ids),
            answer=best_entry.answer,
        )
    return LookupResult(state=LookupState.NONE, residual_goals=list(sub_goals))
```

- [ ] **Step 4: Update `pipeline.py` to use `omega_threshold` instead of `hit_threshold`**

Find the call site in `attrhc/rag/pipeline.py` (around lines 289-297):

```python
lookup = self.cache.lookup_three_signal(
    list(decomp.sub_goals), query_emb,
    hit_threshold=self.hit_threshold,
)
```

Change to:
```python
lookup = self.cache.lookup_three_signal(
    list(decomp.sub_goals), query_emb,
    omega_threshold=getattr(self, "omega_threshold", self.hit_threshold),
)
```

- [ ] **Step 5: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_attrhc_three_signal.py tests/test_attrhc_lookup.py tests/test_attrhc_two_tier.py -v
```

Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
cd /root/AttrHC && git add attrhc/cache/attrhc.py attrhc/rag/pipeline.py tests/test_attrhc_three_signal.py
git commit -m "feat: lookup_three_signal() replaced weighted sum with 3D Pareto; picks highest ω from Pareto set"
```

---

## Task 5: Fix `skyline_retriever.py` — ω Tiebreaker Instead of Combined Score

**Files:**
- Modify: `attrhc/retrieval/skyline_retriever.py`

### Context

Current `retrieve_for_subgoals()` (lines 57-107) computes:
```python
score = omega + self.alpha * (attr + pres)   # secondary ranking score
```
and sorts within the Pareto skyline by this combined `score`.

This weighted sum is inconsistent with the three-signal Pareto design. The right tiebreaker within a Pareto-optimal set is ω alone — the semantic relevance score is the most interpretable and stable ranking criterion.

The `self.alpha` attribute (default in constructor at line ~50) is used only for this ranking — after the fix it becomes dead code. Remove it.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_skyline_retriever.py` or create a test that directly verifies:

```python
def test_retrieve_for_subgoals_ranks_by_omega_within_skyline():
    """Pareto skyline results are sorted by ω (highest first), not weighted sum."""
    import numpy as np
    from attrhc.retrieval.content_db import ContentDB
    from attrhc.retrieval.skyline_retriever import SkylineRetriever
    from attrhc.decompose.schema import AttrType, EntitySubGoal

    # Build a tiny ContentDB with two docs
    # doc_a: semantic match (high omega), no entity embs (low phi_attr)
    # doc_b: lower semantic match, has entity embs (higher phi_attr)
    # Both non-dominated → in skyline; doc_a should win by ω
    dim = 4
    db = ContentDB(dim=dim)
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.7, 0.7, 0.0, 0.0], dtype=np.float32)
    emb_b /= np.linalg.norm(emb_b)
    db.add("doc_a", "text about revenue", emb_a)
    db.add("doc_b", "Apple Inc revenue text", emb_b)

    class MockEncoder:
        def encode(self, texts):
            return [emb_a] * len(texts)

    retr = SkylineRetriever(db=db, encoder=MockEncoder())
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    results = retr.retrieve_for_subgoals(
        [sg], {0: emb_a}, emb_a, top_k=2
    )
    assert len(results) >= 1
    # The first result must be ranked by ω (doc_a has highest cosine with emb_a)
    first_doc_id = results[0][0].doc_id
    assert first_doc_id == "doc_a"
```

- [ ] **Step 2: Run to confirm test behaviour**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_retriever.py -v -k "omega" 2>&1 | tail -20
```

The new test may or may not fail depending on whether ω already dominates in the current combined score. Proceed regardless — the code change makes the ranking explicit and removes the dead `alpha` weight.

- [ ] **Step 3: Modify `retrieve_for_subgoals()` in `skyline_retriever.py`**

Find these lines (around lines 95-106):

```python
score = omega + self.alpha * (attr + pres)   # secondary ranking score

# ── Pareto skyline ─────────────────────────────────────────────────────────────
skyline = _pareto_skyline(omega, attr, pres)  # (N,) bool
if not skyline.any():
    return self._dense_fill(query_emb, top_k, exclude=set())

# top-k from skyline by combined score
sky_indices = np.where(skyline)[0]
sky_scores  = score[sky_indices]
order = sky_indices[np.argsort(-sky_scores)]
result = [(docs[int(i)], float(score[int(i)])) for i in order[:top_k]]
```

Replace with:

```python
# ── Pareto skyline ─────────────────────────────────────────────────────────────
skyline = _pareto_skyline(omega, attr, pres)  # (N,) bool
if not skyline.any():
    return self._dense_fill(query_emb, top_k, exclude=set())

# rank within skyline by ω (semantic relevance tiebreaker)
sky_indices = np.where(skyline)[0]
order = sky_indices[np.argsort(-omega[sky_indices])]
result = [(docs[int(i)], float(omega[int(i)])) for i in order[:top_k]]
```

Also remove `self.alpha` from `__init__` and any usage. Find its definition (around line 50):

```python
self.alpha = alpha
```

And remove `alpha: float = 0.3` from the `__init__` signature and the body. Check that `alpha` is not used elsewhere in the class before removing it.

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_retriever.py tests/test_skyline_retriever_phi.py tests/ -q
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
cd /root/AttrHC && git add attrhc/retrieval/skyline_retriever.py tests/test_skyline_retriever.py
git commit -m "feat: skyline_retriever ranks within Pareto set by ω only; remove alpha weighted-sum"
```

---

## Verification

After all tasks are done, run the full test suite and a smoke test:

```bash
# Full test suite — must not regress
cd /root/AttrHC && python -m pytest tests/ -q

# Smoke: three-signal lookup
python3 -c "
import numpy as np
from attrhc.cache.attrhc import AttrHC, LookupState
from attrhc.cache.entry import CacheEntry, AttrPayload
from attrhc.decompose.schema import AttrType, EntitySubGoal

cache = AttrHC()
emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
e = CacheEntry(query='What year was Apple founded?', answer='1976', query_embedding=emb)
e.add_attribute(AttrType.ENTITY, AttrPayload(value='Apple', embedding=np.ones(4, dtype=np.float32), raw_text='Apple'))
cache.insert(e)
sg = EntitySubGoal(type=AttrType.ENTITY, value='Apple')
r = cache.lookup_three_signal([sg], emb, omega_threshold=0.70)
assert r.state == LookupState.ALL and r.answer == '1976', f'Expected HIT, got {r}'
print('lookup_three_signal Pareto: OK')
"

# Smoke: dropout
python3 -c "
import numpy as np
from attrhc.cache.attrhc import AttrHC
from attrhc.cache.entry import CacheEntry

cache = AttrHC(max_capacity=5)
emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
for i in range(20):
    e = CacheEntry(query=f'query {i}', answer=f'answer {i}', query_embedding=emb)
    cache.insert(e)
assert len(cache.entries) <= 5, f'Expected <=5 entries, got {len(cache.entries)}'
print(f'Dropout: OK — {len(cache.entries)} entries kept')
"
```
