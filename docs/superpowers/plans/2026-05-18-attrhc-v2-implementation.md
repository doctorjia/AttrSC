# AttrHC v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace AttrHC's eviction-based skyline with per-attribute-type Pareto retrieval + greedy batch cache merge, faithful to Zhu et al. SIGMOD 2026.

**Architecture:** Each AttrType (ENTITY/TIME/NUMERIC/GEO/CATEGORY) gets a semantically-meaningful presence score φ_τ ∈ [0,1] and is paired with a type-agnostic query-semantic score ω ∈ [0,1]. At lookup, Pareto-optimal cache entries are retrieved per sub-goal; a greedy set-cover algorithm then selects the minimum-token-cost set of entries that covers all sub-goals across a query batch. Eviction is confidence-weighted LRU, completely independent of retrieval.

**Tech Stack:** Python 3.11, numpy, existing sentence-transformers TextEncoder, existing typed encoders (TimeEncoder/NumericEncoder/GeoEncoder), pytest

---

## File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `attrhc/cache/entry.py` | Modify | Add `time_ranges`, `numeric_vals`, `answer_token_len` fields |
| `attrhc/config.py` | Modify | Add v2 config params: theta_tau, theta_omega, score_plateau_bins, eviction_alpha, batch_size |
| `attrhc/cache/skyline/typed_skyline.py` | **Create** | Per-type φ_τ, ω with score plateau, Pareto filter, per-subgoal retrieval |
| `attrhc/cache/batch_merge.py` | **Create** | Greedy Batch Cache Merge (Algorithm 2 from spec) |
| `attrhc/cache/eviction.py` | **Create** | Confidence-weighted LRU eviction |
| `attrhc/cache/attrhc.py` | Modify | Add `lookup_batch()`, wire typed skyline + batch merge, wire new eviction |
| `attrhc/rag/pipeline.py` | Modify | Add `run_batch()` method for batch processing |
| `experiments/exp1_e2e.py` | Modify | Add `--batch-size` flag; route to `run_batch()` when > 1 |
| `tests/test_typed_skyline.py` | **Create** | Tests for all φ_τ functions, score plateau, Pareto filter |
| `tests/test_batch_merge.py` | **Create** | Tests for greedy batch merge |
| `tests/test_eviction.py` | **Create** | Tests for confidence-weighted LRU |
| `tests/test_attrhc_v2.py` | **Create** | Integration: lookup_batch() end-to-end |

---

## Task 1: CacheEntry v2 Fields

**Files:**
- Modify: `attrhc/cache/entry.py`
- Test: `tests/test_typed_skyline.py` (partially; full tests in Task 3)

The v2 φ_TIME computation needs raw Unix timestamp ranges (not the 6-dim encoded vectors). φ_NUMERIC needs raw float values. We also need answer token length for Set-Cover cost.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_typed_skyline.py  (create this file)
"""Tests for AttrHC v2 typed skyline retrieval."""
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry


def _base_entry(**kwargs):
    defaults = dict(
        query="test",
        answer="answer text",
        query_embedding=np.ones(768, dtype=np.float32),
        confidence=0.8,
    )
    defaults.update(kwargs)
    return CacheEntry(**defaults)


def test_entry_has_time_ranges_field():
    e = _base_entry()
    assert hasattr(e, "time_ranges")
    assert e.time_ranges == []


def test_entry_has_numeric_vals_field():
    e = _base_entry()
    assert hasattr(e, "numeric_vals")
    assert e.numeric_vals == []


def test_entry_has_answer_token_len():
    e = _base_entry()
    assert hasattr(e, "answer_token_len")
    assert e.answer_token_len == 0
```

- [ ] **Step 2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_typed_skyline.py::test_entry_has_time_ranges_field -v
```
Expected: `FAILED` with `AttributeError`

- [ ] **Step 3: Add fields to CacheEntry**

In `attrhc/cache/entry.py`, locate the `@dataclass class CacheEntry:` block (around line 58) and add three fields after `answer_embedding`:

```python
    # v2 fields for per-type φ computation
    time_ranges: list[tuple[float, float]] = field(default_factory=list)   # Unix ts pairs
    numeric_vals: list[float] = field(default_factory=list)                 # raw numeric values
    answer_token_len: int = 0                                                # for Set-Cover cost
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_typed_skyline.py -v
```
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add attrhc/cache/entry.py tests/test_typed_skyline.py
git commit -m "feat: add time_ranges, numeric_vals, answer_token_len to CacheEntry for v2 typed skyline"
```

---

## Task 2: CacheConfig v2 Parameters

**Files:**
- Modify: `attrhc/config.py`

- [ ] **Step 1: Write failing test**

Add to `tests/test_typed_skyline.py`:

```python
def test_cache_config_v2_params():
    from attrhc.config import CacheConfig
    cfg = CacheConfig()
    assert hasattr(cfg, "theta_tau")
    assert hasattr(cfg, "theta_omega")
    assert hasattr(cfg, "score_plateau_bins")
    assert hasattr(cfg, "eviction_alpha")
    assert hasattr(cfg, "lookup_batch_size")
    assert cfg.theta_tau == 0.5
    assert cfg.theta_omega == 0.7
    assert cfg.score_plateau_bins == 10
    assert cfg.eviction_alpha == 0.3
    assert cfg.lookup_batch_size == 16
```

- [ ] **Step 2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_typed_skyline.py::test_cache_config_v2_params -v
```
Expected: `FAILED`

- [ ] **Step 3: Add params to CacheConfig**

In `attrhc/config.py`, locate `class CacheConfig:` and append these fields at the end of the dataclass:

```python
    # v2: typed skyline retrieval parameters
    theta_tau: float = 0.5         # minimum φ_τ to count as covering a sub-goal
    theta_omega: float = 0.7       # minimum ω to count as covering a sub-goal
    score_plateau_bins: int = 10   # number of ω bins for score plateau
    eviction_alpha: float = 0.3    # confidence boost weight in LRU eviction
    lookup_batch_size: int = 16    # number of queries processed per batch merge
```

- [ ] **Step 4: Run test**

```bash
cd /root/AttrHC && python -m pytest tests/test_typed_skyline.py::test_cache_config_v2_params -v
```
Expected: PASSED

- [ ] **Step 5: Commit**

```bash
git add attrhc/config.py tests/test_typed_skyline.py
git commit -m "feat: add v2 config params (theta_tau, theta_omega, score_plateau_bins, eviction_alpha)"
```

---

## Task 3: Per-type φ_τ Computation

**Files:**
- Create: `attrhc/cache/skyline/typed_skyline.py`
- Modify: `tests/test_typed_skyline.py`

This is the core attribute-sensitivity innovation: each AttrType gets a semantically-appropriate presence score.

- [ ] **Step 1: Write failing tests**

Add to `tests/test_typed_skyline.py`:

```python
from attrhc.cache.entry import AttrPayload, AttributeBucket
from attrhc.decompose.schema import AttrType
from attrhc.cache.skyline.typed_skyline import compute_phi, compute_omega


def _bucket_with_emb(attr_type, emb):
    bk = AttributeBucket(attr_type=attr_type)
    bk.add(AttrPayload(value="x", embedding=np.asarray(emb, dtype=np.float32)))
    return bk


class FakeSubGoal:
    def __init__(self, tau, emb=None, val=None, start=None, end=None):
        self.type = tau
        self.embedding = np.asarray(emb, dtype=np.float32) if emb is not None else None
        self.value = val
        self.start = start
        self.end = end


def test_phi_entity_identical_embedding():
    emb = np.ones(768, dtype=np.float32)
    entry = _base_entry()
    entry.buckets[AttrType.ENTITY] = _bucket_with_emb(AttrType.ENTITY, emb)
    goal = FakeSubGoal(AttrType.ENTITY, emb=emb)
    phi = compute_phi(AttrType.ENTITY, entry, goal)
    assert abs(phi - 1.0) < 1e-4


def test_phi_entity_orthogonal_embedding():
    emb_a = np.zeros(768, dtype=np.float32); emb_a[0] = 1.0
    emb_b = np.zeros(768, dtype=np.float32); emb_b[1] = 1.0
    entry = _base_entry()
    entry.buckets[AttrType.ENTITY] = _bucket_with_emb(AttrType.ENTITY, emb_a)
    goal = FakeSubGoal(AttrType.ENTITY, emb=emb_b)
    phi = compute_phi(AttrType.ENTITY, entry, goal)
    # cosine=0 → (0+1)/2 = 0.5
    assert abs(phi - 0.5) < 1e-4


def test_phi_entity_empty_bucket_returns_zero():
    entry = _base_entry()
    goal = FakeSubGoal(AttrType.ENTITY, emb=np.ones(768, dtype=np.float32))
    phi = compute_phi(AttrType.ENTITY, entry, goal)
    assert phi == 0.0


def test_phi_time_full_overlap():
    entry = _base_entry(time_ranges=[(1000.0, 2000.0)])
    goal = FakeSubGoal(AttrType.TIME, start="1970-01-01T00:16:40", end="1970-01-01T00:33:20")
    # start=1000, end=2000 same as entry
    phi = compute_phi(AttrType.TIME, entry, goal)
    assert abs(phi - 1.0) < 1e-4


def test_phi_time_no_overlap():
    entry = _base_entry(time_ranges=[(0.0, 1000.0)])
    goal = FakeSubGoal(AttrType.TIME, start="1970-01-01T00:33:20", end="1970-01-01T01:00:00")
    # entry [0,1000], goal [2000, 3600] — no overlap
    phi = compute_phi(AttrType.TIME, entry, goal)
    assert phi == 0.0


def test_phi_numeric_exact_match():
    entry = _base_entry(numeric_vals=[42.0])
    goal = FakeSubGoal(AttrType.NUMERIC, val=42.0)
    phi = compute_phi(AttrType.NUMERIC, entry, goal, numeric_scale=10.0)
    assert abs(phi - 1.0) < 1e-4


def test_phi_numeric_far_value():
    entry = _base_entry(numeric_vals=[0.0])
    goal = FakeSubGoal(AttrType.NUMERIC, val=1000.0)
    phi = compute_phi(AttrType.NUMERIC, entry, goal, numeric_scale=10.0)
    # 1/(1+1000/10) = 1/101 ≈ 0.0099
    assert phi < 0.02


def test_phi_empty_numeric_vals_returns_zero():
    entry = _base_entry(numeric_vals=[])
    goal = FakeSubGoal(AttrType.NUMERIC, val=5.0)
    phi = compute_phi(AttrType.NUMERIC, entry, goal, numeric_scale=10.0)
    assert phi == 0.0


def test_compute_omega_identical_returns_one():
    emb = np.ones(768, dtype=np.float32)
    entry = _base_entry(query_embedding=emb)
    omega = compute_omega(entry, emb, B=10)
    assert omega == 1.0


def test_compute_omega_score_plateau_bins():
    emb_a = np.ones(768, dtype=np.float32)
    emb_b = np.ones(768, dtype=np.float32)
    emb_b[0] += 0.001  # very slightly different
    entry = _base_entry(query_embedding=emb_a)
    # Both should land in same bin
    o1 = compute_omega(entry, emb_a, B=10)
    o2 = compute_omega(entry, emb_b, B=10)
    assert o1 == o2  # score plateau: same bin → same ω
```

- [ ] **Step 2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_typed_skyline.py -k "phi or omega" -v 2>&1 | head -20
```
Expected: `ModuleNotFoundError: No module named 'attrhc.cache.skyline.typed_skyline'`

- [ ] **Step 3: Create `attrhc/cache/skyline/typed_skyline.py`**

```python
"""Per-type attribute presence (φ_τ) and semantic (ω) scoring for v2 skyline retrieval.

For each AttrType, φ_τ ∈ [0,1] has a type-specific definition:
  ENTITY / GEO / CATEGORY : max cosine similarity to payloads in that bucket, mapped to [0,1]
  TIME                    : Jaccard overlap of Unix-timestamp intervals
  NUMERIC                 : proximity 1 / (1 + |Δ| / scale)

ω ∈ [0,1] is always cosine(entry.query_embedding, incoming_query_emb) mapped to [0,1],
then discretized into B bins (score plateau) to retain near-ties.
"""
from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np

from ...decompose.schema import AttrType

if TYPE_CHECKING:
    from ..entry import CacheEntry


# ── helpers ──────────────────────────────────────────────────────────────────

def _cosine_to_01(u: np.ndarray, v: np.ndarray) -> float:
    un = u / (np.linalg.norm(u) + 1e-9)
    vn = v / (np.linalg.norm(v) + 1e-9)
    return (float(np.dot(un, vn)) + 1.0) / 2.0


def _max_cosine_phi(entry: "CacheEntry", tau: AttrType, goal_emb: np.ndarray) -> float:
    """Max cosine similarity across text-space payloads in bucket τ, mapped to [0,1]."""
    bucket = entry.buckets.get(tau)
    if bucket is None or not bucket.payloads:
        return 0.0
    parts = [
        p.embedding for p in bucket.payloads
        if p.embedding is not None and p.embedding.ndim == 1 and p.embedding.size >= 64
    ]
    if not parts:
        return 0.0
    M = np.stack(parts).astype(np.float64)
    g = np.asarray(goal_emb, dtype=np.float64)
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    gn = g / (np.linalg.norm(g) + 1e-9)
    sims = Mn @ gn
    return (float(np.max(sims)) + 1.0) / 2.0


def _jaccard_interval(a0: float, a1: float, b0: float, b1: float) -> float:
    """Jaccard overlap of intervals [a0, a1] and [b0, b1]."""
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, a0) - min(a1, a0) + max(b1, b0) - min(b1, b0) - inter
    if union <= 0:
        return 1.0 if inter > 0 else 0.0
    return inter / union


def _parse_iso_to_ts(s: str | None) -> float | None:
    """Reuse the same ISO parser as TimeEncoder."""
    if s is None:
        return None
    from datetime import datetime, timezone
    try:
        if len(s) == 4:
            return datetime(int(s), 1, 1, tzinfo=timezone.utc).timestamp()
        if len(s) == 7:
            y, m = s.split("-")
            return datetime(int(y), int(m), 1, tzinfo=timezone.utc).timestamp()
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


# ── public API ────────────────────────────────────────────────────────────────

def compute_phi(
    tau: AttrType,
    entry: "CacheEntry",
    subgoal: Any,
    *,
    numeric_scale: float = 1.0,
) -> float:
    """Compute φ_τ(entry, subgoal) ∈ [0, 1].

    subgoal must expose:
      .embedding  (np.ndarray | None)  — for ENTITY/GEO/CATEGORY
      .start, .end (str | None)        — for TIME
      .value (float | None)            — for NUMERIC
    """
    if tau in (AttrType.ENTITY, AttrType.CATEGORY):
        emb = getattr(subgoal, "embedding", None)
        if emb is None:
            return 0.0
        return _max_cosine_phi(entry, tau, emb)

    if tau == AttrType.GEO:
        emb = getattr(subgoal, "embedding", None)
        if emb is None:
            return 0.0
        return _max_cosine_phi(entry, AttrType.GEO, emb)

    if tau == AttrType.TIME:
        if not entry.time_ranges:
            return 0.0
        t0 = _parse_iso_to_ts(getattr(subgoal, "start", None))
        t1 = _parse_iso_to_ts(getattr(subgoal, "end", None))
        if t0 is None and t1 is None:
            return 0.0
        if t0 is None:
            t0 = t1
        if t1 is None:
            t1 = t0
        return max(
            _jaccard_interval(a0, a1, float(t0), float(t1))
            for (a0, a1) in entry.time_ranges
        )

    if tau == AttrType.NUMERIC:
        if not entry.numeric_vals:
            return 0.0
        goal_val = getattr(subgoal, "value", None)
        if goal_val is None:
            return 0.0
        goal_val = float(goal_val)
        return max(
            1.0 / (1.0 + abs(goal_val - v) / max(1e-9, numeric_scale))
            for v in entry.numeric_vals
        )

    # RAW or unknown: return neutral 0.5
    return 0.5


def compute_omega(entry: "CacheEntry", query_emb: np.ndarray, B: int = 10) -> float:
    """Semantic score ω ∈ [0,1] with score plateau (discretised into B bins).

    The plateau prevents minor cosine differences from splitting near-identical entries
    into different Pareto tiers, as described in the paper §3.3.
    """
    raw = _cosine_to_01(
        entry.query_embedding.astype(np.float64),
        np.asarray(query_emb, dtype=np.float64),
    )
    # Discretise: map [0,1] → {0/B, 1/B, ..., B/B}
    return int(raw * B) / B
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_typed_skyline.py -k "phi or omega" -v
```
Expected: all PASSED

- [ ] **Step 5: Commit**

```bash
git add attrhc/cache/skyline/typed_skyline.py tests/test_typed_skyline.py
git commit -m "feat: per-type phi_tau computation + omega with score plateau (typed_skyline.py)"
```

---

## Task 4: Pareto Filter and Skyline Retrieval

**Files:**
- Modify: `attrhc/cache/skyline/typed_skyline.py`
- Modify: `tests/test_typed_skyline.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_typed_skyline.py`:

```python
from attrhc.cache.skyline.typed_skyline import pareto_filter, skyline_retrieve


def test_pareto_filter_removes_dominated():
    # E_a dominates E_b: phi_a >= phi_b AND omega_a >= omega_b AND at least one strict
    e_a = _base_entry(); e_a.entry_id = "a"
    e_b = _base_entry(); e_b.entry_id = "b"
    # (phi, omega): a=(0.9, 0.9), b=(0.7, 0.7) → a dominates b
    scored = [(e_a, 0.9, 0.9), (e_b, 0.7, 0.7)]
    result = pareto_filter(scored)
    ids = {e.entry_id for e in result}
    assert "a" in ids
    assert "b" not in ids


def test_pareto_filter_keeps_complementary():
    # (0.9, 0.5) and (0.5, 0.9) are incomparable — both kept
    e_a = _base_entry(); e_a.entry_id = "a"
    e_b = _base_entry(); e_b.entry_id = "b"
    scored = [(e_a, 0.9, 0.5), (e_b, 0.5, 0.9)]
    result = pareto_filter(scored)
    ids = {e.entry_id for e in result}
    assert ids == {"a", "b"}


def test_pareto_filter_plateau_equal_scores_all_kept():
    # Same (phi, omega) → neither dominates the other → both kept
    e_a = _base_entry(); e_a.entry_id = "a"
    e_b = _base_entry(); e_b.entry_id = "b"
    scored = [(e_a, 0.8, 0.8), (e_b, 0.8, 0.8)]
    result = pareto_filter(scored)
    assert len(result) == 2


def test_skyline_retrieve_returns_pareto_optimal():
    """An entry with (phi=0, omega=high) and one with (phi=high, omega=0) are both returned."""
    emb_q = np.ones(768, dtype=np.float32)

    e_high_phi = _base_entry(query_embedding=np.zeros(768, dtype=np.float32))
    e_high_phi.entry_id = "high_phi"
    emb_entity = np.ones(768, dtype=np.float32)
    e_high_phi.buckets[AttrType.ENTITY] = _bucket_with_emb(AttrType.ENTITY, emb_entity)

    e_high_omega = _base_entry(query_embedding=emb_q)
    e_high_omega.entry_id = "high_omega"
    e_high_omega.buckets[AttrType.ENTITY] = _bucket_with_emb(
        AttrType.ENTITY, np.zeros(768, dtype=np.float32)
    )

    e_dominated = _base_entry(query_embedding=np.zeros(768, dtype=np.float32))
    e_dominated.entry_id = "dominated"
    e_dominated.buckets[AttrType.ENTITY] = _bucket_with_emb(
        AttrType.ENTITY, np.zeros(768, dtype=np.float32)
    )

    entries = [e_high_phi, e_high_omega, e_dominated]
    goal = FakeSubGoal(AttrType.ENTITY, emb=emb_entity)
    result = skyline_retrieve(entries, goal, emb_q, B=10)
    ids = {e.entry_id for e in result}
    assert "high_phi" in ids
    assert "high_omega" in ids
    assert "dominated" not in ids
```

- [ ] **Step 2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_typed_skyline.py -k "pareto or skyline_retrieve" -v 2>&1 | head -10
```
Expected: `ImportError` — `pareto_filter` not yet defined

- [ ] **Step 3: Add `pareto_filter` and `skyline_retrieve` to `typed_skyline.py`**

Append to `attrhc/cache/skyline/typed_skyline.py`:

```python
def pareto_filter(
    scored: list[tuple["CacheEntry", float, float]],
) -> list["CacheEntry"]:
    """Return entries not dominated by any other in (phi, omega) space.

    An entry E_i is dominated by E_j iff:
        phi_j >= phi_i AND omega_j >= omega_i AND at least one strict.
    """
    result = []
    for i, (e_i, phi_i, omega_i) in enumerate(scored):
        dominated = False
        for j, (e_j, phi_j, omega_j) in enumerate(scored):
            if j == i:
                continue
            if phi_j >= phi_i and omega_j >= omega_i and (phi_j > phi_i or omega_j > omega_i):
                dominated = True
                break
        if not dominated:
            result.append(e_i)
    return result


def skyline_retrieve(
    entries: list["CacheEntry"],
    subgoal: Any,
    query_emb: np.ndarray,
    *,
    B: int = 10,
    numeric_scale: float = 1.0,
) -> list["CacheEntry"]:
    """Retrieve Pareto-optimal entries for a single sub-goal.

    Returns the set of entries in `entries` not dominated in (φ_τ, ω_binned) space.
    """
    tau = subgoal.type
    scored: list[tuple[CacheEntry, float, float]] = []
    for e in entries:
        phi = compute_phi(tau, e, subgoal, numeric_scale=numeric_scale)
        omega = compute_omega(e, query_emb, B=B)
        scored.append((e, phi, omega))
    return pareto_filter(scored)
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_typed_skyline.py -v
```
Expected: all PASSED

- [ ] **Step 5: Commit**

```bash
git add attrhc/cache/skyline/typed_skyline.py tests/test_typed_skyline.py
git commit -m "feat: pareto_filter and skyline_retrieve in typed_skyline.py"
```

---

## Task 5: Greedy Batch Cache Merge

**Files:**
- Create: `attrhc/cache/batch_merge.py`
- Create: `tests/test_batch_merge.py`

This implements Algorithm 2 from the spec: greedy weighted set cover over (query_idx, subgoal_idx) pairs, with cost = entry.answer_token_len.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_batch_merge.py
"""Tests for greedy batch cache merge."""
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry
from attrhc.cache.batch_merge import compute_covers, greedy_batch_merge


def _entry(answer_token_len=100, entry_id=None):
    import uuid
    e = CacheEntry(
        query="q",
        answer="a",
        query_embedding=np.ones(768, dtype=np.float32),
        answer_token_len=answer_token_len,
    )
    if entry_id:
        e.entry_id = entry_id
    return e


def test_compute_covers_returns_pairs_above_threshold():
    # Entry covers (0, 0) and (1, 0) with phi/omega both above threshold
    e = _entry(entry_id="e1")
    all_pairs = {(0, 0), (1, 0)}
    # Fake phi/omega lookup: always returns 1.0 above threshold
    phi_fn = lambda entry, j, k: 1.0
    omega_fn = lambda entry, j: 1.0
    covered = compute_covers(e, all_pairs, phi_fn, omega_fn, theta_tau=0.5, theta_omega=0.7)
    assert covered == {(0, 0), (1, 0)}


def test_compute_covers_below_threshold_excluded():
    e = _entry(entry_id="e1")
    all_pairs = {(0, 0)}
    phi_fn = lambda entry, j, k: 0.3   # below theta_tau=0.5
    omega_fn = lambda entry, j: 1.0
    covered = compute_covers(e, all_pairs, phi_fn, omega_fn, theta_tau=0.5, theta_omega=0.7)
    assert covered == set()


def test_greedy_picks_cheapest_covering_entry():
    # Two entries: both cover pair (0,0). e_cheap costs 50 tokens, e_expensive costs 200.
    e_cheap = _entry(answer_token_len=50, entry_id="cheap")
    e_expensive = _entry(answer_token_len=200, entry_id="expensive")
    all_pairs = {(0, 0)}

    # Both cover (0,0)
    covers_map = {"cheap": {(0, 0)}, "expensive": {(0, 0)}}
    result = greedy_batch_merge(
        [e_cheap, e_expensive],
        all_pairs,
        precomputed_covers=covers_map,
    )
    assert len(result) == 1
    assert result[0].entry_id == "cheap"


def test_greedy_selects_minimum_set():
    # e1 covers {(0,0),(1,0)}, e2 covers {(0,0)}, e3 covers {(1,0)}
    # Greedy should prefer e1 (covers 2 pairs with same cost as e2+e3)
    e1 = _entry(answer_token_len=100, entry_id="e1")
    e2 = _entry(answer_token_len=100, entry_id="e2")
    e3 = _entry(answer_token_len=100, entry_id="e3")
    all_pairs = {(0, 0), (1, 0)}
    covers_map = {"e1": {(0, 0), (1, 0)}, "e2": {(0, 0)}, "e3": {(1, 0)}}
    result = greedy_batch_merge([e1, e2, e3], all_pairs, precomputed_covers=covers_map)
    assert len(result) == 1
    assert result[0].entry_id == "e1"


def test_greedy_partial_cover_returns_what_it_can():
    # Only e1 exists, covers (0,0) but not (1,0)
    e1 = _entry(answer_token_len=100, entry_id="e1")
    all_pairs = {(0, 0), (1, 0)}
    covers_map = {"e1": {(0, 0)}}
    result = greedy_batch_merge([e1], all_pairs, precomputed_covers=covers_map)
    assert len(result) == 1
    assert result[0].entry_id == "e1"
```

- [ ] **Step 2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_batch_merge.py -v 2>&1 | head -10
```
Expected: `ModuleNotFoundError: No module named 'attrhc.cache.batch_merge'`

- [ ] **Step 3: Create `attrhc/cache/batch_merge.py`**

```python
"""Greedy Batch Cache Merge (Algorithm 2 from AttrHC v2 spec).

Given a set of (query_idx, subgoal_idx) pairs and a dict of pre-computed
skyline entry sets per pair, selects the minimum-token-cost set of cache
entries that covers all pairs (or as many as possible).

Cost model: entry.answer_token_len (= T(E_i) from the spec).

Approximation guarantee (inherited from Theorem 3.9 of Zhu et al. 2026):
    E[ALG] ≤ H(N · K̄) / p_min · OPT
where H is the harmonic number Θ(log n).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .entry import CacheEntry


def compute_covers(
    entry: CacheEntry,
    all_pairs: set[tuple[int, int]],
    phi_fn: Callable[[CacheEntry, int, int], float],
    omega_fn: Callable[[CacheEntry, int], float],
    *,
    theta_tau: float = 0.5,
    theta_omega: float = 0.7,
) -> set[tuple[int, int]]:
    """Return the subset of all_pairs that this entry covers.

    A pair (j, k) is covered iff:
        phi_fn(entry, j, k) >= theta_tau  AND  omega_fn(entry, j) >= theta_omega
    """
    covered = set()
    for (j, k) in all_pairs:
        if phi_fn(entry, j, k) >= theta_tau and omega_fn(entry, j) >= theta_omega:
            covered.add((j, k))
    return covered


def greedy_batch_merge(
    candidates: list[CacheEntry],
    all_pairs: set[tuple[int, int]],
    *,
    precomputed_covers: dict[str, set[tuple[int, int]]] | None = None,
    phi_fn: Callable[[CacheEntry, int, int], float] | None = None,
    omega_fn: Callable[[CacheEntry, int], float] | None = None,
    theta_tau: float = 0.5,
    theta_omega: float = 0.7,
) -> list[CacheEntry]:
    """Greedy weighted set cover over (query_idx, subgoal_idx) pairs.

    Either pass `precomputed_covers` (dict of entry_id -> set of covered pairs)
    for fast testing, or pass `phi_fn` and `omega_fn` for live computation.

    Returns chosen entries in pick order.
    """
    if not all_pairs or not candidates:
        return []

    # Build covers for each candidate
    if precomputed_covers is not None:
        covers: dict[str, set[tuple[int, int]]] = {
            e.entry_id: precomputed_covers.get(e.entry_id, set())
            for e in candidates
        }
    else:
        assert phi_fn is not None and omega_fn is not None
        covers = {
            e.entry_id: compute_covers(e, all_pairs, phi_fn, omega_fn,
                                       theta_tau=theta_tau, theta_omega=theta_omega)
            for e in candidates
        }

    remaining = set(all_pairs)
    chosen: list[CacheEntry] = []
    used: set[str] = set()

    while remaining and len(used) < len(candidates):
        best: CacheEntry | None = None
        best_score = -1.0

        for e in candidates:
            if e.entry_id in used:
                continue
            newly = covers[e.entry_id] & remaining
            if not newly:
                continue
            cost = max(1, e.answer_token_len)
            score = len(newly) / cost
            if score > best_score:
                best_score = score
                best = e

        if best is None:
            break

        chosen.append(best)
        remaining -= covers[best.entry_id]
        used.add(best.entry_id)

    return chosen
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_batch_merge.py -v
```
Expected: 5 PASSED

- [ ] **Step 5: Commit**

```bash
git add attrhc/cache/batch_merge.py tests/test_batch_merge.py
git commit -m "feat: greedy batch cache merge with token-cost weighted set cover (batch_merge.py)"
```

---

## Task 6: Confidence-weighted LRU Eviction

**Files:**
- Create: `attrhc/cache/eviction.py`
- Create: `tests/test_eviction.py`

Eviction is independent of retrieval. Entries with higher confidence get longer effective lifetimes.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_eviction.py
"""Tests for confidence-weighted LRU eviction."""
import time
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry
from attrhc.cache.eviction import eviction_priority, evict_to_capacity


def _entry(confidence=0.5, last_hit_offset_sec=0, entry_id=None):
    import uuid
    now = time.time()
    e = CacheEntry(
        query="q", answer="a",
        query_embedding=np.ones(768, dtype=np.float32),
        confidence=confidence,
    )
    e.last_hit_at = now - last_hit_offset_sec
    if entry_id:
        e.entry_id = entry_id
    return e


def test_older_entry_lower_priority():
    now = time.time()
    e_old = _entry(confidence=0.5, last_hit_offset_sec=1000)
    e_new = _entry(confidence=0.5, last_hit_offset_sec=10)
    p_old = eviction_priority(e_old, now)
    p_new = eviction_priority(e_new, now)
    assert p_old < p_new  # older → evict first


def test_higher_confidence_higher_priority():
    now = time.time()
    e_low = _entry(confidence=0.1, last_hit_offset_sec=100)
    e_high = _entry(confidence=0.9, last_hit_offset_sec=100)
    p_low = eviction_priority(e_low, now)
    p_high = eviction_priority(e_high, now)
    assert p_high > p_low  # higher conf → harder to evict


def test_evict_to_capacity_removes_lowest_priority():
    e_keep1 = _entry(confidence=0.9, last_hit_offset_sec=10, entry_id="keep1")
    e_keep2 = _entry(confidence=0.8, last_hit_offset_sec=20, entry_id="keep2")
    e_evict = _entry(confidence=0.1, last_hit_offset_sec=500, entry_id="evict")
    entries = {"keep1": e_keep1, "keep2": e_keep2, "evict": e_evict}
    to_remove = evict_to_capacity(entries, max_capacity=2)
    assert "evict" in to_remove
    assert len(to_remove) == 1


def test_evict_to_capacity_no_action_when_under_limit():
    entries = {"a": _entry(entry_id="a"), "b": _entry(entry_id="b")}
    to_remove = evict_to_capacity(entries, max_capacity=5)
    assert to_remove == set()
```

- [ ] **Step 2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_eviction.py -v 2>&1 | head -10
```
Expected: `ModuleNotFoundError`

- [ ] **Step 3: Create `attrhc/cache/eviction.py`**

```python
"""Confidence-weighted LRU eviction for AttrHC v2.

eviction_priority(E_i) = -age + alpha * confidence * LAMBDA

Entries with lower priority are evicted first when the cache exceeds capacity.
This is completely independent of the skyline retrieval mechanism.
"""
from __future__ import annotations

import time

from .entry import CacheEntry

# Scale factor so confidence boost is meaningful relative to typical age values
_LAMBDA = 3600.0  # 1 hour equivalent boost per unit confidence


def eviction_priority(entry: CacheEntry, now: float, alpha: float = 0.3) -> float:
    """Return priority score. Lower = evict sooner."""
    age = max(0.0, now - entry.last_hit_at)
    return -age + alpha * entry.confidence * _LAMBDA


def evict_to_capacity(
    entries: dict[str, CacheEntry],
    max_capacity: int,
    *,
    alpha: float = 0.3,
) -> set[str]:
    """Return entry_ids to remove so len(entries) - |removed| <= max_capacity.

    Removes entries with the lowest eviction_priority first.
    """
    n_excess = len(entries) - max_capacity
    if n_excess <= 0:
        return set()
    now = time.time()
    ranked = sorted(entries.values(), key=lambda e: eviction_priority(e, now, alpha))
    return {e.entry_id for e in ranked[:n_excess]}
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_eviction.py -v
```
Expected: 4 PASSED

- [ ] **Step 5: Commit**

```bash
git add attrhc/cache/eviction.py tests/test_eviction.py
git commit -m "feat: confidence-weighted LRU eviction independent of skyline retrieval (eviction.py)"
```

---

## Task 7: AttrHC.lookup_batch()

**Files:**
- Modify: `attrhc/cache/attrhc.py`
- Create: `tests/test_attrhc_v2.py`

Add the new `lookup_batch()` method. Keep the existing `lookup()` method unchanged for backward compatibility and ablation.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_attrhc_v2.py
"""Integration tests for AttrHC v2 lookup_batch."""
import numpy as np
import pytest
from attrhc.cache.attrhc import AttrHC
from attrhc.cache.entry import AttrPayload, CacheEntry
from attrhc.decompose.schema import (
    AttrType, Decomposition, EntitySubGoal
)


def _cache(skyline_mode="v2", **kwargs):
    return AttrHC(max_capacity=100, skyline_mode=skyline_mode, **kwargs)


def _emb(val=1.0, dim=768):
    return np.full(dim, val, dtype=np.float32)


def _entry_with_entity(entity_emb, query_emb, answer="answer", confidence=0.9):
    from attrhc.decompose.schema import AttrType
    from attrhc.cache.entry import AttributeBucket
    e = CacheEntry(
        query="q", answer=answer,
        query_embedding=query_emb,
        confidence=confidence,
        answer_token_len=len(answer.split()),
    )
    bk = AttributeBucket(attr_type=AttrType.ENTITY)
    bk.add(AttrPayload(value="entity", embedding=entity_emb))
    e.buckets[AttrType.ENTITY] = bk
    return e


def _decomp_with_entity(entity_emb):
    sg = EntitySubGoal(type=AttrType.ENTITY, value="entity")
    sg.embedding = entity_emb
    d = Decomposition(sub_goals=[sg])
    return d


def test_lookup_batch_returns_list_of_results():
    cache = _cache()
    entity_emb = _emb(1.0)
    entry = _entry_with_entity(entity_emb, _emb(1.0))
    cache.insert(entry)

    decomp = _decomp_with_entity(entity_emb)
    results = cache.lookup_batch(
        decomps=[decomp],
        query_embeddings=[_emb(1.0)],
    )
    assert isinstance(results, list)
    assert len(results) == 1


def test_lookup_batch_hit_returns_answer():
    cache = _cache()
    entity_emb = _emb(1.0)
    entry = _entry_with_entity(entity_emb, _emb(1.0), answer="cached answer")
    cache.insert(entry)

    decomp = _decomp_with_entity(entity_emb)
    results = cache.lookup_batch(
        decomps=[decomp],
        query_embeddings=[_emb(1.0)],
    )
    # At least one pair (0,0) should be covered
    assert results[0].covered_pairs  # non-empty means cache contributed


def test_lookup_batch_empty_cache_returns_empty_coverage():
    cache = _cache()
    decomp = _decomp_with_entity(_emb(1.0))
    results = cache.lookup_batch(
        decomps=[decomp],
        query_embeddings=[_emb(1.0)],
    )
    assert results[0].covered_pairs == set()
    assert results[0].chosen_entries == []


def test_lookup_batch_two_queries_shared_entry():
    cache = _cache()
    entity_emb = _emb(1.0)
    # One entry that covers both queries (same entity)
    entry = _entry_with_entity(entity_emb, _emb(1.0), answer="shared answer")
    cache.insert(entry)

    decomp = _decomp_with_entity(entity_emb)
    results = cache.lookup_batch(
        decomps=[decomp, decomp],
        query_embeddings=[_emb(1.0), _emb(1.0)],
    )
    assert len(results) == 2
    # The same entry should have been chosen for both
    all_chosen_ids = {e.entry_id for r in results for e in r.chosen_entries}
    assert len(all_chosen_ids) == 1  # single shared entry
```

- [ ] **Step 2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_attrhc_v2.py -v 2>&1 | head -15
```
Expected: `AttributeError: 'AttrHC' object has no attribute 'lookup_batch'`

- [ ] **Step 3: Add `lookup_batch()` and `BatchLookupResult` to `attrhc/cache/attrhc.py`**

At the top of `attrhc/cache/attrhc.py`, add imports after the existing imports:

```python
from dataclasses import dataclass as _dc, field as _field
from .skyline.typed_skyline import compute_phi, compute_omega, skyline_retrieve
from .batch_merge import greedy_batch_merge, compute_covers
from .eviction import evict_to_capacity
```

After the `LookupResult` dataclass definition, add:

```python
@dataclass
class BatchLookupResult:
    """Result for one query in a batch lookup."""
    query_idx: int
    chosen_entries: list[CacheEntry] = field(default_factory=list)
    covered_pairs: set[tuple[int, int]] = field(default_factory=set)
    uncovered_subgoal_idxs: list[int] = field(default_factory=list)
```

Add this method to the `AttrHC` class, after the `lookup()` method:

```python
def lookup_batch(
    self,
    decomps: list["Decomposition"],
    query_embeddings: list[np.ndarray],
    *,
    theta_tau: float | None = None,
    theta_omega: float | None = None,
    score_plateau_bins: int | None = None,
) -> list[BatchLookupResult]:
    """Batch lookup using typed skyline retrieval + greedy set-cover merge.

    For each query in the batch:
      1. For each sub-goal, retrieve Pareto-optimal cache entries (per AttrType skyline).
      2. Run greedy batch merge across all (query, sub-goal) pairs.
      3. Return per-query coverage results.

    Args:
        decomps: one Decomposition per query.
        query_embeddings: one query embedding (768-dim) per query.
        theta_tau: φ threshold to count a pair as covered (defaults to config value).
        theta_omega: ω threshold (defaults to config value).
        score_plateau_bins: number of ω bins for score plateau.

    Returns:
        List of BatchLookupResult, one per query.
    """
    _theta_tau = theta_tau if theta_tau is not None else getattr(self, "_theta_tau", 0.5)
    _theta_omega = theta_omega if theta_omega is not None else getattr(self, "_theta_omega", 0.7)
    _B = score_plateau_bins if score_plateau_bins is not None else getattr(self, "_score_plateau_bins", 10)

    all_entries = list(self.entries.values())
    if not all_entries:
        return [
            BatchLookupResult(
                query_idx=j,
                uncovered_subgoal_idxs=list(range(len(decomps[j].sub_goals))),
            )
            for j in range(len(decomps))
        ]

    # Build all (j, k) pairs and their subgoal objects
    all_pairs: set[tuple[int, int]] = set()
    subgoal_map: dict[tuple[int, int], object] = {}
    for j, decomp in enumerate(decomps):
        for k, sg in enumerate(decomps[j].sub_goals):
            all_pairs.add((j, k))
            subgoal_map[(j, k)] = sg

    # Step 1: Per-subgoal skyline retrieval → candidate entries per (j,k)
    # Then build phi_fn and omega_fn closures over cached skyline scores.
    phi_cache: dict[tuple[str, int, int], float] = {}
    omega_cache: dict[tuple[str, int], float] = {}

    for e in all_entries:
        for (j, k), sg in subgoal_map.items():
            phi_cache[(e.entry_id, j, k)] = compute_phi(
                sg.type, e, sg, numeric_scale=getattr(self, "_numeric_scale", 1.0)
            )
        for j, q_emb in enumerate(query_embeddings):
            omega_cache[(e.entry_id, j)] = compute_omega(e, q_emb, B=_B)

    def phi_fn(entry: CacheEntry, j: int, k: int) -> float:
        return phi_cache.get((entry.entry_id, j, k), 0.0)

    def omega_fn(entry: CacheEntry, j: int) -> float:
        return omega_cache.get((entry.entry_id, j), 0.0)

    # Step 2: Greedy batch merge
    chosen = greedy_batch_merge(
        all_entries,
        all_pairs,
        phi_fn=phi_fn,
        omega_fn=omega_fn,
        theta_tau=_theta_tau,
        theta_omega=_theta_omega,
    )

    # Determine which pairs each chosen entry covers
    chosen_covers: dict[str, set[tuple[int, int]]] = {}
    for e in chosen:
        chosen_covers[e.entry_id] = compute_covers(
            e, all_pairs, phi_fn, omega_fn,
            theta_tau=_theta_tau, theta_omega=_theta_omega,
        )

    # Aggregate per-query results
    results: list[BatchLookupResult] = []
    for j, decomp in enumerate(decomps):
        covered: set[tuple[int, int]] = set()
        used_entries: list[CacheEntry] = []
        for e in chosen:
            pair_coverage = {p for p in chosen_covers.get(e.entry_id, set()) if p[0] == j}
            if pair_coverage:
                covered |= pair_coverage
                used_entries.append(e)
                e.touch()

        covered_k = {k for (jj, k) in covered if jj == j}
        uncovered_k = [k for k in range(len(decomp.sub_goals)) if k not in covered_k]

        results.append(BatchLookupResult(
            query_idx=j,
            chosen_entries=used_entries,
            covered_pairs=covered,
            uncovered_subgoal_idxs=uncovered_k,
        ))

    return results
```

Also add these attribute initialisations to `AttrHC.__init__()` after the existing `self._lock = threading.Lock()`:

```python
        # v2 typed skyline params (set by explicit __init__ kwargs below)
        self._theta_tau = theta_tau
        self._theta_omega = theta_omega
        self._score_plateau_bins = score_plateau_bins
        self._numeric_scale = numeric_scale
```

Wait — the `__init__` signature doesn't accept a config object. Add these directly as explicit keyword args. Find the `__init__` signature and add three params:

```python
    def __init__(
        self,
        max_capacity: int = 1000,
        sim_threshold: float = 0.8,
        decay_lambda: float = 1e-4,
        ewma_beta: float = 0.3,
        evidence_norm: float = 50.0,
        ref: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0),
        skyline_mode: str = "pareto",
        eviction_min_recency: float = 0.05,
        hit_norm: float = 10.0,
        fusion: str = "geometric",
        min_serve_confidence: float = 0.0,
        # v2 params
        theta_tau: float = 0.5,
        theta_omega: float = 0.7,
        score_plateau_bins: int = 10,
        eviction_alpha: float = 0.3,
        numeric_scale: float = 1.0,
    ) -> None:
```

The body assignments above (in the `__init__` block) already cover this — no separate block needed.

Also update `_dropout()` to use confidence-weighted LRU when `skyline_mode == "v2"`:

After the existing `_dropout` method body, add a v2 branch at the top:

```python
    def _dropout(self) -> None:
        if self.skyline_mode == "v2":
            to_remove = evict_to_capacity(
                self.entries, self.max_capacity, alpha=self._eviction_alpha
            )
            for eid in to_remove:
                self.index.remove(self.entries[eid])
                del self.entries[eid]
            return
        # ... existing pareto/linear branches unchanged ...
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_attrhc_v2.py -v
```
Expected: 4 PASSED

- [ ] **Step 5: Run full suite to verify no regressions**

```bash
cd /root/AttrHC && python -m pytest tests/ -x -q 2>&1 | tail -5
```
Expected: existing tests pass, no new failures

- [ ] **Step 6: Commit**

```bash
git add attrhc/cache/attrhc.py tests/test_attrhc_v2.py
git commit -m "feat: AttrHC.lookup_batch() with typed skyline + greedy batch merge; v2 eviction"
```

---

## Task 8: Pipeline.run_batch()

**Files:**
- Modify: `attrhc/rag/pipeline.py`

Add a `run_batch()` method that uses `cache.lookup_batch()` for the shared cache step, then runs full RAG for uncovered sub-goals.

- [ ] **Step 1: Locate insertion point**

In `attrhc/rag/pipeline.py`, find the `class AttrHCPipeline:` definition. The `run()` method handles single queries. We add `run_batch()` after it.

- [ ] **Step 2: Add `run_batch()` to `AttrHCPipeline`**

Add the following method to `AttrHCPipeline` (after `run()`):

```python
    def run_batch(self, queries: list[str]) -> list[PipelineResult]:
        """Process a batch of queries with shared skyline cache lookup.

        Steps:
        1. Decompose all queries in parallel.
        2. Encode all sub-goals.
        3. Call cache.lookup_batch() for greedy shared coverage.
        4. For each query, run full RAG for any uncovered sub-goals.
        5. Async write-back for new entries.
        """
        import time
        t0 = time.time()

        # Step 1: Decompose all queries
        decomps = []
        for q in queries:
            try:
                d = self.decomposer.decompose(q)
            except Exception:
                d = Decomposition(raw_query=q)
            decomps.append(d)

        # Step 2: Encode query embeddings
        q_embs = [
            self.text_encoder.encode(q).astype("float32")
            for q in queries
        ]

        # Step 3: Batch cache lookup (v2 typed skyline)
        if hasattr(self.cache, "lookup_batch") and self.cache.skyline_mode == "v2":
            batch_results = self.cache.lookup_batch(
                decomps=decomps,
                query_embeddings=q_embs,
            )
        else:
            # Fallback: treat every query as uncovered
            from attrhc.cache.attrhc import BatchLookupResult
            batch_results = [
                BatchLookupResult(query_idx=j, uncovered_subgoal_idxs=list(range(len(d.sub_goals))))
                for j, d in enumerate(decomps)
            ]

        # Step 4: Per-query full RAG for uncovered pairs, then assemble results
        pipeline_results = []
        for j, q in enumerate(queries):
            br = batch_results[j]
            t_q = time.time()

            if not br.uncovered_subgoal_idxs and br.chosen_entries:
                # Full cache hit: fuse answers from chosen entries
                answer = self.cache._fuse_answer(br.chosen_entries)
                state = "cache_all"
            else:
                # Partial or no hit: run full RAG
                result = self.run(q)
                pipeline_results.append(result)
                continue

            pipeline_results.append(PipelineResult(
                query=q,
                answer=answer,
                state=state,
                decomposition=decomps[j],
                evidence_ids=[ev for e in br.chosen_entries for ev in e.evidence_ids],
                latency_ms=(time.time() - t_q) * 1000,
            ))

        return pipeline_results
```

- [ ] **Step 3: Verify import of BatchLookupResult works**

```bash
cd /root/AttrHC && python -c "
from attrhc.cache.attrhc import BatchLookupResult
from attrhc.rag.pipeline import AttrHCPipeline
print('imports OK')
"
```
Expected: `imports OK`

- [ ] **Step 4: Commit**

```bash
git add attrhc/rag/pipeline.py
git commit -m "feat: AttrHCPipeline.run_batch() uses cache.lookup_batch() for shared skyline coverage"
```

---

## Task 9: Experiment Integration

**Files:**
- Modify: `experiments/exp1_e2e.py`

Add `--batch-size` flag. When `--skyline-mode v2` and `batch_size > 1`, route to `run_batch()`.

- [ ] **Step 1: Add flag to argument parser**

In `experiments/exp1_e2e.py`, find the argument parser block (look for `add_argument("--skyline-mode")`). Add after it:

```python
p.add_argument(
    "--batch-size", type=int, default=1,
    help="Number of queries per batch for v2 skyline lookup (only used with --skyline-mode v2)"
)
```

- [ ] **Step 2: Wire batch-size into CacheConfig**

Find where `CacheConfig` is constructed and add:

```python
cache_cfg = CacheConfig(
    max_capacity=capacity,
    skyline_mode=args.skyline_mode,
    lookup_batch_size=args.batch_size,
)
```

- [ ] **Step 3: Add v2 batch mode to AttrHC construction**

In `experiments/common.py`, find where `AttrHC` is instantiated and add the v2 params from config:

```python
cache = AttrHC(
    max_capacity=cache_cfg.max_capacity,
    skyline_mode=cache_cfg.skyline_mode,
    theta_tau=getattr(cache_cfg, "theta_tau", 0.5),
    theta_omega=getattr(cache_cfg, "theta_omega", 0.7),
    score_plateau_bins=getattr(cache_cfg, "score_plateau_bins", 10),
    eviction_alpha=getattr(cache_cfg, "eviction_alpha", 0.3),
)
```

- [ ] **Step 4: Verify experiment script still imports cleanly**

```bash
cd /root/AttrHC && python -c "
import experiments.exp1_e2e
print('import OK')
" 2>&1
```
Expected: `import OK`

- [ ] **Step 5: Run full test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -q 2>&1 | tail -10
```
Expected: all existing tests pass

- [ ] **Step 6: Commit**

```bash
git add experiments/exp1_e2e.py experiments/common.py
git commit -m "feat: wire --batch-size and skyline_mode=v2 into experiment pipeline"
```

---

## Task 10: Ablation Experiment Script

**Files:**
- Modify: `experiments/exp_ablation_skyline.py`

Add the 4 ablation variants from the spec §7:

| Variant | skyline_mode | phi_mode | plateau | batch |
|---------|-------------|----------|---------|-------|
| full_v2 | v2 | per-type | yes | yes |
| uniform_phi | v2 | entity cosine for all | yes | yes |
| no_plateau | v2 | per-type | no (B=1) | yes |
| online | v2 | per-type | yes | batch_size=1 |

- [ ] **Step 1: Add v2 variants to exp_ablation_skyline.py**

Find the `VARIANTS` list (or equivalent) in `experiments/exp_ablation_skyline.py` and add:

```python
V2_VARIANTS = [
    {"name": "v2_full",       "skyline_mode": "v2", "batch_size": 16, "score_plateau_bins": 10},
    {"name": "v2_no_plateau", "skyline_mode": "v2", "batch_size": 16, "score_plateau_bins": 1},
    {"name": "v2_online",     "skyline_mode": "v2", "batch_size": 1,  "score_plateau_bins": 10},
]
```

- [ ] **Step 2: Verify script parses without error**

```bash
cd /root/AttrHC && python -m experiments.exp_ablation_skyline --help 2>&1 | head -5
```
Expected: usage line printed, no error

- [ ] **Step 3: Commit**

```bash
git add experiments/exp_ablation_skyline.py
git commit -m "feat: add v2 ablation variants (full/no_plateau/online) to exp_ablation_skyline.py"
```

---

## Completion Check

Run the full test suite one final time:

```bash
cd /root/AttrHC && python -m pytest tests/ -v 2>&1 | tail -20
```

Expected: all new tests pass, pre-existing tests unchanged (90+ passing, 2 pre-existing pydantic failures unrelated to this work).
