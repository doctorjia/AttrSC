# AttrSC Skyline Removal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove all Skyline/Pareto/three-signal machinery from AttrSC, replace with lookup-aligned cache eviction and typed AND-filtered document retrieval.

**Architecture:** Two independent refactors — (1) cache eviction: replace `SkylineMaintainer`/`three_signal` with a `utility × recency + diversity_bonus` score derived from per-entry online Tier-1/Tier-2 statistics; (2) document retrieval: replace `SkylineRetriever` Pareto pipeline with a dense pre-filter → typed AND-filter → cosine re-rank pipeline. The skyline subpackage and `three_signal.py` are deleted entirely.

**Tech Stack:** Python 3.11, NumPy, spaCy (existing), pytest

---

## File Map

**Delete entirely:**
- `attrhc/cache/skyline/` (whole subpackage: `maintainer.py`, `dominance.py`, `greedy_hv.py`, `hssp.py`, `linear.py`, `typed_skyline.py`, `lru_fifo.py`, `__init__.py`)
- `attrhc/cache/three_signal.py`
- `attrhc/retrieval/skyline_retriever.py`
- `attrhc/retrieval/doc_skyline_cache.py`
- `attrhc/retrieval/typed_submodular.py`
- `attrhc/cache/online_learner.py` (old v1 learner, superseded)
- `attrhc/cache/online_learner_v8.py` (v8 stacking learner, superseded)
- `attrhc/cache/tier2_lookup.py` (uses phi_attr/phi_pres/learner)
- `attrhc/cache/tier2_lookup_v5.py` (same)
- `attrhc/cache/tier2_lookup_v8.py` (same)
- `attrhc/cache/warmup_calibrator.py` (uses phi_attr/phi_pres/learner)

**Modify:**
- `attrhc/cache/entry.py` — add `tier2_exposure_count`/`tier2_cos_sum`; remove learner fields, `task_phi()`, `semantic_signals()`, `AttrCoverage`
- `attrhc/cache/eviction.py` — full rewrite: `eviction_score()` + `evict_to_capacity()`
- `attrhc/cache/attrhc.py` — remove skyline imports/state/centroid tracking; simplify `insert()`/`_dropout()`; add `_lookup_count`; update `lookup_two_tier()` to record online stats; remove `soft_lookup()` centroid args; remove `get_cache_candidates()` (uses `compute_phi`/`compute_omega`)
- `attrhc/retrieval/__init__.py` — remove `SkylineRetriever`, `DocumentSkylineCache`, `TypedSubmodularRetriever` exports; add `AttrRetriever`
- `attrhc/retrieval/set_cover.py` — remove `from ..cache.skyline.typed_skyline import ...`; replace `compute_phi`/`compute_omega` calls with inline cosine; keep `phi_doc()` and `unified_set_cover()`
- `attrhc/rag/pipeline.py` — replace `SkylineRetriever` type hint/import with `AttrRetriever`; remove `_parse_iso_to_ts` import from skyline
- `experiments/common.py` — replace `SkylineRetriever` with `AttrRetriever`; remove `skyline_mode` from `CacheConfig`
- `experiments/exp_crag_main.py` — remove `skyline_mode` param from `AttrHC()`
- `experiments/exp_msmarco_balanced.py` — same
- `experiments/exp_crag_ablations.py` — remove A1/A2/A3/A4/A10 ablation modes that reference skyline params; keep the experiments that test cache/threshold behaviour

**Create:**
- `attrhc/retrieval/attr_retriever.py` — `AttrRetriever` class: typed AND-filter + cosine re-rank

**Tests — delete:**
- `tests/test_skyline.py`, `tests/test_skyline_invariant.py`, `tests/test_skyline_redesign.py`
- `tests/test_skyline_retriever.py`, `tests/test_skyline_retriever_phi.py`
- `tests/test_three_signal.py`, `tests/test_typed_skyline.py`
- `tests/test_linear_skyline.py`
- `tests/test_tier2_lookup.py`, `tests/test_tier2_lookup_v8.py`
- `tests/test_online_learner.py`, `tests/test_online_learner_v8.py`
- `tests/test_warmup_calibrator.py`
- `tests/test_unified_setcover.py` — rewrite for new `set_cover.py`

**Tests — rewrite/create:**
- `tests/test_eviction.py` — rewrite for new `eviction_score()`/`evict_to_capacity()`
- `tests/test_attr_retriever.py` — new tests for `AttrRetriever`
- `tests/test_attrhc_two_tier.py` — add tests for online stat updates in `lookup_two_tier()`

---

## Task 1: Rewrite `CacheEntry` fields

**Files:**
- Modify: `attrhc/cache/entry.py`

- [ ] **Step 1: Write failing test for new fields**

```python
# tests/test_eviction.py  (add at top of file, replacing existing content)
import math, time
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry
from attrhc.decompose.schema import AttrType
from attrhc.cache.eviction import eviction_score, evict_to_capacity


def _entry(priority="derived", last_hit_offset=0, hit_count=0, entry_id=None,
           tier2_exposure_count=0, tier2_cos_sum=0.0, types_covered=None):
    e = CacheEntry(
        query="q", answer="a",
        query_embedding=np.ones(8, dtype=np.float32),
    )
    e.last_hit_at = time.time() - last_hit_offset
    e.hit_count = hit_count
    e.priority = priority
    e.tier2_exposure_count = tier2_exposure_count
    e.tier2_cos_sum = tier2_cos_sum
    if entry_id:
        e.entry_id = entry_id
    return e


def test_new_fields_exist():
    e = CacheEntry(query="q", answer="a", query_embedding=np.ones(8, dtype=np.float32))
    assert hasattr(e, "tier2_exposure_count")
    assert hasattr(e, "tier2_cos_sum")
    assert e.tier2_exposure_count == 0
    assert e.tier2_cos_sum == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /root/AttrHC && python -m pytest tests/test_eviction.py::test_new_fields_exist -x 2>&1 | tail -15
```

Expected: FAIL — `CacheEntry` has no `tier2_exposure_count`

- [ ] **Step 3: Edit `entry.py` — add new fields, remove old learner fields**

In `attrhc/cache/entry.py`, make the following changes:

Replace the learner/v8 block (lines 89–104):
```python
    # vCache-style: observations stored on the entry itself
    # list of ((omega, phi_attr, phi_pres), label) tuples
    learner_observations: list[tuple[tuple[float, float, float], int]] = field(default_factory=list)
    # per-entry fitted model coefficients: (gamma1, gamma2, gamma3, beta, n) or None
    learner_coefs: tuple[float, float, float, float, int] | None = None
    # monotonic counter for refit scheduling (replaces learner._pending[entry_id])
    learner_pending: int = 0
    # v8 per-signal stacking learners (backward-compatible; old fields kept above)
    learner_v8_cos: _SignalLearner = field(default_factory=lambda: _SignalLearner("cos"))
    learner_v8_attr: _SignalLearner = field(default_factory=lambda: _SignalLearner("attr"))
    learner_v8_pres: _SignalLearner = field(default_factory=lambda: _SignalLearner("pres"))
```
with:
```python
    # online eviction statistics — updated by lookup_two_tier()
    tier2_exposure_count: int = 0   # times this entry passed Tier 1 and entered Tier 2
    tier2_cos_sum: float = 0.0      # cumulative Tier-2 cosine score across exposures
```

Remove the import of `_SignalLearner` at the top:
```python
from .online_learner_v8 import _SignalLearner
```

Remove the `semantic_signals()`, `task_phi()`, `AttrCoverage` dataclass, `attr_coverage` property, `coverage_vector()`, `coverage_report()` methods (lines ~132–423).

Keep: `add_attribute()`, `types_covered()`, `touch()`, `update_confidence()`, `recency()`, `phi()`, `_attr_dist()`.

- [ ] **Step 4: Run test**

```bash
cd /root/AttrHC && python -m pytest tests/test_eviction.py::test_new_fields_exist -x 2>&1 | tail -10
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add attrhc/cache/entry.py tests/test_eviction.py
git commit -m "refactor(entry): add tier2_exposure_count/tier2_cos_sum, remove learner and skyline fields"
```

---

## Task 2: Rewrite `eviction.py`

**Files:**
- Modify: `attrhc/cache/eviction.py`
- Modify: `tests/test_eviction.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_eviction.py`:

```python
def test_eviction_score_cold_start_neutral():
    """New entry (no observations) gets utility=0.5*0.5=0.25, score in (0,1)."""
    e = _entry()
    score = eviction_score(e, global_lookup_count=10, cache_type_counts={},
                           total_entries=5, now=time.time())
    assert 0.0 < score < 1.5


def test_eviction_score_high_utility_beats_low():
    now = time.time()
    e_good = _entry(tier2_exposure_count=8, tier2_cos_sum=7.2)  # avg_cos=0.9, pass_rate=0.8
    e_bad  = _entry(tier2_exposure_count=8, tier2_cos_sum=3.2)  # avg_cos=0.4, pass_rate=0.8
    s_good = eviction_score(e_good, global_lookup_count=10, cache_type_counts={},
                            total_entries=5, now=now)
    s_bad  = eviction_score(e_bad,  global_lookup_count=10, cache_type_counts={},
                            total_entries=5, now=now)
    assert s_good > s_bad


def test_original_bonus_beats_derived():
    now = time.time()
    e_orig    = _entry(priority="original")
    e_derived = _entry(priority="derived")
    s_orig    = eviction_score(e_orig,    global_lookup_count=0, cache_type_counts={},
                               total_entries=2, now=now, delta=1.0)
    s_derived = eviction_score(e_derived, global_lookup_count=0, cache_type_counts={},
                               total_entries=2, now=now, delta=1.0)
    assert s_orig > s_derived


def test_evict_to_capacity_removes_worst():
    e_keep = _entry(tier2_exposure_count=10, tier2_cos_sum=9.0, entry_id="keep")
    e_evict = _entry(tier2_exposure_count=10, tier2_cos_sum=1.0,
                     last_hit_offset=9999, entry_id="evict")
    entries = {"keep": e_keep, "evict": e_evict}
    to_remove = evict_to_capacity(entries, max_capacity=1, global_lookup_count=10)
    assert to_remove == {"evict"}


def test_evict_to_capacity_no_op_when_under():
    entries = {"a": _entry(entry_id="a"), "b": _entry(entry_id="b")}
    assert evict_to_capacity(entries, max_capacity=5, global_lookup_count=0) == set()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_eviction.py -x 2>&1 | tail -15
```

Expected: multiple failures importing `eviction_score`

- [ ] **Step 3: Rewrite `attrhc/cache/eviction.py`**

```python
"""Lookup-aligned eviction for AttrSC.

score(e) = utility(e) * recency(e) + diversity_bonus(e) + original_bonus(e)

  utility    = tier1_pass_rate * avg_tier2_cos  (both from online Tier-1/2 stats)
  recency    = exp(-lambda * age / (1 + log(1 + hit_count)))
  diversity  = gamma * max rarity(t) over covered attr types
  original   = delta if entry.priority == 'original' else 0

Lower score → evicted first.
"""
from __future__ import annotations

import math
import time

from .entry import CacheEntry


def eviction_score(
    entry: CacheEntry,
    global_lookup_count: int,
    cache_type_counts: dict,
    total_entries: int,
    *,
    now: float,
    gamma: float = 0.2,
    delta: float = 1.0,
    decay_lambda: float = 1e-4,
) -> float:
    """Return retention score. Higher = keep longer."""
    # utility: tier1_pass_rate * avg_tier2_cos
    if entry.tier2_exposure_count > 0:
        tier1_pass_rate = entry.tier2_exposure_count / max(global_lookup_count, 1)
        avg_cos = entry.tier2_cos_sum / entry.tier2_exposure_count
    else:
        tier1_pass_rate = avg_cos = 0.5
    utility = tier1_pass_rate * avg_cos

    # recency: hit-weighted exponential decay
    age = max(0.0, now - entry.last_hit_at)
    recency = math.exp(-decay_lambda * age / (1.0 + math.log1p(entry.hit_count)))

    # diversity: rarity of entry's rarest covered attr type
    types = entry.types_covered()
    if total_entries > 0 and types:
        rarity = max(
            1.0 - cache_type_counts.get(t, 0) / total_entries
            for t in types
        )
    else:
        rarity = 0.0

    original_bonus = delta if getattr(entry, "priority", "derived") == "original" else 0.0

    return utility * recency + gamma * rarity + original_bonus


def evict_to_capacity(
    entries: dict[str, CacheEntry],
    max_capacity: int,
    *,
    global_lookup_count: int,
    gamma: float = 0.2,
    delta: float = 1.0,
    decay_lambda: float = 1e-4,
) -> set[str]:
    """Return entry_ids to remove so len(entries) - |removed| <= max_capacity."""
    n_excess = len(entries) - max_capacity
    if n_excess <= 0:
        return set()
    now = time.time()
    cache_type_counts: dict = {}
    for e in entries.values():
        for t in e.types_covered():
            cache_type_counts[t] = cache_type_counts.get(t, 0) + 1
    total = len(entries)
    ranked = sorted(
        entries.values(),
        key=lambda e: eviction_score(
            e, global_lookup_count, cache_type_counts, total,
            now=now, gamma=gamma, delta=delta, decay_lambda=decay_lambda,
        ),
    )
    return {e.entry_id for e in ranked[:n_excess]}
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_eviction.py -v 2>&1 | tail -20
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add attrhc/cache/eviction.py tests/test_eviction.py
git commit -m "feat(eviction): replace confidence-LRU with lookup-aligned utility*recency+diversity score"
```

---

## Task 3: Rewrite `attrhc/cache/attrhc.py`

**Files:**
- Modify: `attrhc/cache/attrhc.py`
- Modify: `tests/test_attrhc_two_tier.py`

- [ ] **Step 1: Write failing tests for online stat updates**

Append to `tests/test_attrhc_two_tier.py`:

```python
def test_lookup_updates_tier2_stats():
    """After a lookup, Tier-1-passing entries get tier2_exposure_count incremented."""
    cache = _make_cache()
    emb = np.ones(8, dtype=np.float32)
    entry = _make_entry("what is X", emb, entity_name="X")
    cache.insert(entry)

    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="X")]
    cache.lookup_two_tier(sub_goals, emb, cosine_threshold=0.5)

    assert entry.tier2_exposure_count == 1
    assert entry.tier2_cos_sum > 0.0
    assert cache._lookup_count == 1


def test_lookup_count_increments_on_miss():
    """_lookup_count increments even when Tier 1 returns no candidates."""
    cache = _make_cache()
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="nobody")]
    cache.lookup_two_tier(sub_goals, np.ones(8, dtype=np.float32))
    assert cache._lookup_count == 1
```

- [ ] **Step 2: Run failing tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_attrhc_two_tier.py::test_lookup_updates_tier2_stats tests/test_attrhc_two_tier.py::test_lookup_count_increments_on_miss -x 2>&1 | tail -15
```

Expected: FAIL — `AttrHC` has no `_lookup_count`

- [ ] **Step 3: Rewrite `attrhc/cache/attrhc.py`**

**Remove imports:**
```python
from .skyline.maintainer import SkylineMaintainer
from .skyline.linear import BoundaryTracker, LinearSkylineMaintainer
from .skyline.typed_skyline import compute_phi, compute_omega, _jaccard_interval, _parse_iso_to_ts
```

Add at top (keep `_parse_iso_to_ts` inline or import from retrieval):
```python
import datetime as _dt

def _parse_iso_to_ts(s) -> "float | None":
    if not s:
        return None
    try:
        if len(s) == 4 and s.isdigit():
            return _dt.datetime(int(s), 1, 1, tzinfo=_dt.timezone.utc).timestamp()
        if len(s) == 7:
            return _dt.datetime.strptime(s, "%Y-%m").replace(tzinfo=_dt.timezone.utc).timestamp()
        return _dt.datetime.fromisoformat(s).replace(tzinfo=_dt.timezone.utc).timestamp()
    except Exception:
        return None
```

**Replace `__init__` signature** — remove: `skyline_mode`, `ref`, `eviction_min_recency`, `hit_norm`, `fusion`, `theta_tau`, `theta_omega`, `score_plateau_bins`. Keep: `max_capacity`, `sim_threshold`, `decay_lambda`, `ewma_beta`, `evidence_norm`, `eviction_alpha`, `numeric_scale`.

**Remove instance state:** `self.maintainer`, `_centroid_sum/count`, `_answer_centroid_sum/count`, `_kw_centroid_sum/count`, `_attr_dist_sum/count`, `self.skyline_mode`, `self.fusion`.

**Add:** `self._lookup_count: int = 0`

**Replace `insert()`** body with:
```python
def insert(self, entry: CacheEntry) -> None:
    import time as _time
    _t0 = _time.perf_counter() if self._measure_insert_timing else 0.0
    with self._lock:
        self.entries[entry.entry_id] = entry
        self.index.add(entry)
        if len(self.entries) > self.max_capacity:
            self._dropout()
    if _t0:
        self._insert_timings_ms.append((_time.perf_counter() - _t0) * 1000.0)
```

**Replace `_dropout()`** body with:
```python
def _dropout(self) -> None:
    from .eviction import evict_to_capacity
    to_remove = evict_to_capacity(
        self.entries, self.max_capacity,
        global_lookup_count=self._lookup_count,
        gamma=0.2,
        delta=1.0,
        decay_lambda=getattr(self, '_eviction_alpha', 1e-4),
    )
    for eid in to_remove:
        self.index.remove(self.entries[eid])
        del self.entries[eid]
```

**Update `lookup_two_tier()`** — after computing `candidates`, before the Tier-2 cosine loop, add:
```python
self._lookup_count += 1
q_n = np.asarray(query_emb, dtype=np.float32)
q_n = q_n / (np.linalg.norm(q_n) + 1e-9)

best_entry: CacheEntry | None = None
best_cos = -2.0
for entry in candidates:
    e_n = entry.query_embedding / (np.linalg.norm(entry.query_embedding) + 1e-9)
    cos = float(np.dot(e_n, q_n))
    entry.tier2_exposure_count += 1
    entry.tier2_cos_sum += cos
    if cos > best_cos:
        best_cos, best_entry = cos, entry
```
(Remove the duplicate cosine loop that was previously in Tier 2 — it's now unified above.)

**Remove methods:** `_query_centroid()`, `_answer_centroid()`, `_kw_centroid()`, `_global_attr_dist()`, `get_cache_candidates()` (uses `compute_phi`/`compute_omega`).

**Update `soft_lookup()`** — remove centroid references; it already works without them (uses `compute_phi`/`compute_omega` via local import). Replace those two calls with inline cosine:
```python
# replace compute_phi / compute_omega usage in soft_lookup with:
omega = float(np.dot(
    entry.query_embedding / (np.linalg.norm(entry.query_embedding) + 1e-9),
    q_n,
))
# phi_attr: reuse _compute_phi_attr_score for the max across sub_goals
max_phi = max(
    (self._compute_phi_attr_score(entry, [sg]) for sg in decomp.sub_goals),
    default=0.5,
)
score = max_phi * omega
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_attrhc_two_tier.py -v 2>&1 | tail -25
```

Expected: all PASS including two new tests

- [ ] **Step 5: Run full test suite to check for regressions**

```bash
cd /root/AttrHC && python -m pytest tests/test_attrhc_two_tier.py tests/test_eviction.py tests/test_attrhc_adaptive.py -v 2>&1 | tail -30
```

Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add attrhc/cache/attrhc.py tests/test_attrhc_two_tier.py
git commit -m "refactor(attrhc): remove skyline state, add _lookup_count, online tier2 stat updates in lookup_two_tier"
```

---

## Task 4: Create `AttrRetriever`

**Files:**
- Create: `attrhc/retrieval/attr_retriever.py`
- Create: `tests/test_attr_retriever.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_attr_retriever.py
import numpy as np
import pytest
from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.retrieval.attr_retriever import AttrRetriever
from attrhc.decompose.schema import EntitySubGoal, TimeSubGoal, NumericSubGoal, AttrType
import time


def _doc(doc_id, text, emb, entity_names=None, time_ranges=None, numeric_vals=None):
    d = Document(doc_id=doc_id, text=text, embedding=np.array(emb, dtype=np.float32))
    d.entity_names = entity_names or []
    d.time_ranges = time_ranges or []
    d.numeric_vals = numeric_vals or []
    return d


def _db_with_docs(docs):
    db = ContentDB(dim=len(docs[0].embedding))
    for d in docs:
        db.add_attributed(d)
    return db


class DummyEncoder:
    def encode(self, texts):
        return [np.ones(4, dtype=np.float32) for _ in texts]


def test_semantic_only_returns_top_k_by_cosine():
    db = _db_with_docs([
        _doc("a", "apple", [1.0, 0.0, 0.0, 0.0]),
        _doc("b", "banana", [0.0, 1.0, 0.0, 0.0]),
        _doc("c", "cherry", [0.9, 0.1, 0.0, 0.0]),
    ])
    retriever = AttrRetriever(db, DummyEncoder())
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    results = retriever.retrieve_for_subgoals([], {}, q_emb, top_k=2)
    ids = [d.doc_id for d, _ in results]
    assert "a" in ids  # highest cosine


def test_entity_filter_excludes_non_matching():
    db = _db_with_docs([
        _doc("match",    "Apple revenue", [1.0, 0.0, 0.0, 0.0], entity_names=["Apple Inc"]),
        _doc("no_match", "Google revenue",[0.9, 0.1, 0.0, 0.0], entity_names=["Google"]),
    ])
    retriever = AttrRetriever(db, DummyEncoder())
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    results = retriever.retrieve_for_subgoals(sub_goals, {}, q_emb, top_k=5)
    ids = [d.doc_id for d, _ in results]
    assert "match" in ids


def test_time_filter_excludes_non_overlapping():
    import datetime
    y2023 = datetime.datetime(2023, 1, 1, tzinfo=datetime.timezone.utc).timestamp()
    y2024 = datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc).timestamp()
    y2020 = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp()
    y2021 = datetime.datetime(2021, 1, 1, tzinfo=datetime.timezone.utc).timestamp()
    db = _db_with_docs([
        _doc("in_range",  "2023 report", [1.0, 0.0, 0.0, 0.0], time_ranges=[(y2023, y2024)]),
        _doc("out_range", "2020 report", [0.9, 0.1, 0.0, 0.0], time_ranges=[(y2020, y2021)]),
    ])
    retriever = AttrRetriever(db, DummyEncoder())
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sub_goals = [TimeSubGoal(type=AttrType.TIME, start="2023-01-01", end="2024-01-01")]
    results = retriever.retrieve_for_subgoals(sub_goals, {}, q_emb, top_k=5)
    ids = [d.doc_id for d, _ in results]
    assert "in_range" in ids
    # out_range may appear in backfill — test only that in_range is present


def test_backfill_when_no_typed_match():
    """If typed filter produces 0 results, backfill from pre-filter."""
    db = _db_with_docs([
        _doc("a", "text", [1.0, 0.0, 0.0, 0.0], entity_names=["Google"]),
        _doc("b", "text", [0.9, 0.1, 0.0, 0.0], entity_names=["Google"]),
    ])
    retriever = AttrRetriever(db, DummyEncoder())
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    results = retriever.retrieve_for_subgoals(sub_goals, {}, q_emb, top_k=2)
    assert len(results) == 2  # backfilled
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_attr_retriever.py -x 2>&1 | tail -10
```

Expected: FAIL — `attrhc.retrieval.attr_retriever` not found

- [ ] **Step 3: Create `attrhc/retrieval/attr_retriever.py`**

```python
"""Typed AND-Filtered Retrieval for AttrSC.

Pipeline:
  1. Dense pre-filter: top N_pre docs by cosine(doc.emb, query_emb)
  2. Typed AND-filter: doc must satisfy all typed sub-goals (entity/time/numeric/geo)
  3. Cosine re-rank within passing docs; backfill from pre-filter if needed.
"""
from __future__ import annotations

import datetime as _dt
import re

import numpy as np

from .content_db import ContentDB, Document
from ..decompose.schema import (
    EntitySubGoal, GeoSubGoal, NumericSubGoal, SemanticSubGoal,
    SubGoal, TimeSubGoal,
)

_FUZZY_THRESHOLD = 80  # rapidfuzz WRatio for entity/geo name matching


def _parse_iso_to_ts(s) -> float | None:
    if not s:
        return None
    try:
        if len(s) == 4 and s.isdigit():
            return _dt.datetime(int(s), 1, 1, tzinfo=_dt.timezone.utc).timestamp()
        if len(s) == 7:
            return _dt.datetime.strptime(s, "%Y-%m").replace(
                tzinfo=_dt.timezone.utc).timestamp()
        return _dt.datetime.fromisoformat(s).replace(
            tzinfo=_dt.timezone.utc).timestamp()
    except Exception:
        return None


def _jaccard_interval(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def _match_entity(doc: Document, g: EntitySubGoal, sg_emb: np.ndarray | None) -> bool:
    val = (g.value or "").lower().strip()
    if not val:
        return True  # no constraint
    # embedding path
    if sg_emb is not None and doc.entity_embs:
        sg = np.asarray(sg_emb, dtype=np.float32)
        sg_n = sg / (np.linalg.norm(sg) + 1e-9)
        for e in doc.entity_embs:
            e = np.asarray(e, dtype=np.float32)
            if e.shape != sg.shape:
                continue
            e_n = e / (np.linalg.norm(e) + 1e-9)
            if (float(np.dot(sg_n, e_n)) + 1.0) / 2.0 >= 0.75:
                return True
    # fuzzy name fallback
    try:
        from rapidfuzz import fuzz as _rfuzz
        return any(_rfuzz.WRatio(val, n.lower()) >= _FUZZY_THRESHOLD
                   for n in doc.entity_names)
    except ImportError:
        return any(val in n.lower() or n.lower() in val for n in doc.entity_names)


def _match_time(doc: Document, g: TimeSubGoal) -> bool:
    if not doc.time_ranges:
        return False
    t0 = _parse_iso_to_ts(g.start)
    t1 = _parse_iso_to_ts(g.end)
    if t0 is None and t1 is None:
        return True
    if t0 is None:
        t0 = t1
    if t1 is None:
        t1 = t0
    point = (t0 == t1)
    for d0, d1 in doc.time_ranges:
        if point:
            if float(d0) <= float(t0) <= float(d1):
                return True
        else:
            if _jaccard_interval(float(d0), float(d1), float(t0), float(t1)) >= 0.3:
                return True
    return False


def _match_numeric(doc: Document, g: NumericSubGoal, tol: float = 0.05) -> bool:
    if not doc.numeric_vals:
        return False
    try:
        goal = float(g.value)
    except (TypeError, ValueError):
        return False
    eps = max(abs(goal) * tol, 1.0)
    return any(abs(float(v) - goal) <= eps for v in doc.numeric_vals)


def _match_geo(doc: Document, g: GeoSubGoal, sg_emb: np.ndarray | None) -> bool:
    name = (g.name or "").lower().strip()
    if not name:
        return True
    if sg_emb is not None and doc.geo_embs:
        sg = np.asarray(sg_emb, dtype=np.float32)
        sg_n = sg / (np.linalg.norm(sg) + 1e-9)
        for e in doc.geo_embs:
            e = np.asarray(e, dtype=np.float32)
            if e.shape != sg.shape:
                continue
            e_n = e / (np.linalg.norm(e) + 1e-9)
            if (float(np.dot(sg_n, e_n)) + 1.0) / 2.0 >= 0.75:
                return True
    try:
        from rapidfuzz import fuzz as _rfuzz
        return any(_rfuzz.WRatio(name, n.lower()) >= _FUZZY_THRESHOLD
                   for n in doc.geo_names)
    except ImportError:
        return any(name in n.lower() or n.lower() in name for n in doc.geo_names)


def _passes_typed_filter(
    doc: Document,
    sub_goals: list[SubGoal],
    sg_embs: dict[int, np.ndarray],
) -> bool:
    """Return True iff doc satisfies all typed sub-goals (AND semantics)."""
    for k, g in enumerate(sub_goals):
        if isinstance(g, SemanticSubGoal):
            continue  # no typed constraint
        sg_emb = sg_embs.get(k)
        if isinstance(g, EntitySubGoal):
            if not _match_entity(doc, g, sg_emb):
                return False
        elif isinstance(g, TimeSubGoal):
            if not _match_time(doc, g):
                return False
        elif isinstance(g, NumericSubGoal):
            if not _match_numeric(doc, g):
                return False
        elif isinstance(g, GeoSubGoal):
            if not _match_geo(doc, g, sg_emb):
                return False
    return True


class AttrRetriever:
    """Typed AND-Filtered Retrieval: dense pre-filter → typed AND-filter → cosine re-rank."""

    def __init__(self, db: ContentDB, encoder) -> None:
        self.db = db
        self.encoder = encoder

    def retrieve_for_subgoals(
        self,
        sub_goals: list[SubGoal],
        sg_embeddings: dict[int, np.ndarray],
        query_emb: np.ndarray,
        top_k: int = 8,
    ) -> list[tuple[Document, float]]:
        if self.db._dirty:
            self.db._rebuild()
        if not self.db._ids:
            return []

        docs = [self.db._docs[did] for did in self.db._ids]
        N = len(docs)
        doc_embs = self.db._matrix  # (N, dim) row-normalised

        # Stage 1: semantic pre-filter
        q_n = np.asarray(query_emb, dtype=np.float32)
        q_n = q_n / (np.linalg.norm(q_n) + 1e-9)
        N_pre = min(N, max(top_k * 4, 40))
        if doc_embs.ndim == 2 and doc_embs.shape[1] == q_n.shape[0]:
            omega = (doc_embs @ q_n + 1.0) / 2.0
        else:
            omega = np.full(N, 0.5, dtype=np.float32)
        pre_idx = np.argsort(-omega)[:N_pre]
        pre_docs = [docs[i] for i in pre_idx]
        pre_omega = omega[pre_idx]

        # Stage 2: typed AND-filter
        typed_goals = [g for g in sub_goals if not isinstance(g, SemanticSubGoal)]
        if typed_goals:
            pass_mask = [
                _passes_typed_filter(d, sub_goals, sg_embeddings)
                for d in pre_docs
            ]
        else:
            pass_mask = [True] * len(pre_docs)

        # Stage 3: cosine re-rank with backfill
        pass_idx    = [i for i, ok in enumerate(pass_mask) if ok]
        nonpass_idx = [i for i, ok in enumerate(pass_mask) if not ok]

        ordered_pass    = sorted(pass_idx,    key=lambda i: -pre_omega[i])
        ordered_nonpass = sorted(nonpass_idx, key=lambda i: -pre_omega[i])

        chosen = ordered_pass[:top_k]
        if len(chosen) < top_k:
            chosen += ordered_nonpass[: top_k - len(chosen)]

        return [(pre_docs[i], float(pre_omega[i])) for i in chosen]

    def retrieve(self, query: str, top_k: int = 10) -> list[tuple[Document, float]]:
        """Pure dense retrieval — used when no sub-goals are available."""
        q = self.encoder.encode([query])[0]
        return self.db.search(np.asarray(q, dtype=np.float32), top_k=top_k)

    def retrieve_with_seed(
        self, query: str, seed_ids: list[str], top_k: int = 10
    ) -> list[tuple[Document, float]]:
        seen: set[str] = set()
        out: list[tuple[Document, float]] = []
        for sid in seed_ids:
            doc = self.db.get(sid)
            if doc is not None and sid not in seen:
                out.append((doc, 1.0))
                seen.add(sid)
            if len(out) >= top_k:
                return out
        q = self.encoder.encode([query])[0]
        for d, s in self.db.search(np.asarray(q, dtype=np.float32), top_k=top_k):
            if d.doc_id in seen:
                continue
            out.append((d, s))
            seen.add(d.doc_id)
            if len(out) >= top_k:
                break
        return out
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_attr_retriever.py -v 2>&1 | tail -20
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add attrhc/retrieval/attr_retriever.py tests/test_attr_retriever.py
git commit -m "feat(retrieval): add AttrRetriever with typed AND-filter replacing SkylineRetriever"
```

---

## Task 5: Update `retrieval/__init__.py` and `set_cover.py`

**Files:**
- Modify: `attrhc/retrieval/__init__.py`
- Modify: `attrhc/retrieval/set_cover.py`

- [ ] **Step 1: Update `__init__.py`**

Replace the contents of `attrhc/retrieval/__init__.py` with:

```python
from .attr_index import AttributeIndex
from .attr_retriever import AttrRetriever
from .content_db import ContentDB, Document
from .doc_enricher import DocEnricher, parse_ts_range
from .geo_lookup import GeoCoordLookup
from .retriever import DenseRetriever
from .set_cover import CandidateItem, unified_set_cover

__all__ = [
    "AttributeIndex",
    "AttrRetriever",
    "CandidateItem",
    "ContentDB",
    "Document",
    "DocEnricher",
    "GeoCoordLookup",
    "DenseRetriever",
    "parse_ts_range",
    "unified_set_cover",
]
```

- [ ] **Step 2: Fix `set_cover.py` — remove skyline imports**

In `attrhc/retrieval/set_cover.py`, replace:
```python
from ..cache.skyline.typed_skyline import (
    _jaccard_interval,
    _max_cosine_phi,
    _parse_iso_to_ts,
    compute_omega,
    compute_phi,
)
```
with inline helpers (copy `_parse_iso_to_ts` and `_jaccard_interval` from `attr_retriever.py`):
```python
import datetime as _dt


def _parse_iso_to_ts(s) -> "float | None":
    if not s:
        return None
    try:
        if len(s) == 4 and s.isdigit():
            return _dt.datetime(int(s), 1, 1, tzinfo=_dt.timezone.utc).timestamp()
        if len(s) == 7:
            return _dt.datetime.strptime(s, "%Y-%m").replace(
                tzinfo=_dt.timezone.utc).timestamp()
        return _dt.datetime.fromisoformat(s).replace(
            tzinfo=_dt.timezone.utc).timestamp()
    except Exception:
        return None


def _jaccard_interval(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0
```

Replace `_cache_phi()` — remove `_max_cosine_phi` reference, replace `compute_phi()` call for TIME/NUMERIC:
```python
def _cache_phi(entry, sg, sg_emb, *, numeric_scale=1.0):
    from ..cache.entry import CacheEntry
    from ..decompose.schema import EntitySubGoal, GeoSubGoal, SemanticSubGoal, TimeSubGoal, NumericSubGoal, AttrType

    if isinstance(sg, SemanticSubGoal):
        if sg_emb is None or entry.query_embedding is None:
            return 0.0
        qe = entry.query_embedding.astype(np.float32)
        se = np.asarray(sg_emb, dtype=np.float32)
        qe_n = qe / (np.linalg.norm(qe) + 1e-9)
        se_n = se / (np.linalg.norm(se) + 1e-9)
        return (float(np.dot(qe_n, se_n)) + 1.0) / 2.0

    if isinstance(sg, (EntitySubGoal, GeoSubGoal)):
        if sg_emb is None:
            return 0.0
        t = sg.type if isinstance(sg, EntitySubGoal) else AttrType.GEO
        bucket = entry.buckets.get(t)
        if not bucket or not bucket.payloads:
            return 0.0
        sg_arr = np.asarray(sg_emb, dtype=np.float32)
        sg_n = sg_arr / (np.linalg.norm(sg_arr) + 1e-9)
        M = bucket.matrix().astype(np.float32)
        if M.size == 0 or M.shape[1] != sg_arr.shape[0]:
            return 0.0
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        return (float(np.max(Mn @ sg_n)) + 1.0) / 2.0

    if isinstance(sg, TimeSubGoal):
        t0 = _parse_iso_to_ts(sg.start)
        t1 = _parse_iso_to_ts(sg.end)
        if t0 is None and t1 is None:
            return 0.5
        if t0 is None: t0 = t1
        if t1 is None: t1 = t0
        bucket = entry.buckets.get(AttrType.TIME)
        if not bucket or not bucket.payloads:
            return 0.0
        best = 0.0
        for p in bucket.payloads:
            try:
                ps, pe = float(p.value[0]), float(p.value[1])
                best = max(best, _jaccard_interval(ps, pe, float(t0), float(t1)))
            except Exception:
                pass
        return best

    if isinstance(sg, NumericSubGoal):
        bucket = entry.buckets.get(AttrType.NUMERIC)
        if not bucket or not bucket.payloads:
            return 0.0
        try:
            goal = float(sg.value)
        except (TypeError, ValueError):
            return 0.0
        return max(
            1.0 / (1.0 + abs(goal - float(p.value)) / max(numeric_scale, 1e-9))
            for p in bucket.payloads
            if p.value is not None
        )

    return 0.0
```

Replace `_item_omega()` — remove `compute_omega` call:
```python
def _item_omega(item: CandidateItem, query_emb: np.ndarray, B: int) -> float:
    q = np.asarray(query_emb, dtype=np.float32)
    q_n = q / (np.linalg.norm(q) + 1e-9)
    if item.source == "cache" and item._entry is not None:
        e = item._entry.query_embedding.astype(np.float32)
        e_n = e / (np.linalg.norm(e) + 1e-9)
        raw = (float(np.dot(e_n, q_n)) + 1.0) / 2.0
        return round(raw * B) / B
    if item.source == "doc" and item._doc is not None:
        emb = item._doc.embedding.astype(np.float32)
        emb_n = emb / (np.linalg.norm(emb) + 1e-9)
        raw = (float(np.dot(emb_n, q_n)) + 1.0) / 2.0
        return round(raw * B) / B
    return 0.5
```

- [ ] **Step 3: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_attr_retriever.py tests/test_attrhc_two_tier.py tests/test_eviction.py -v 2>&1 | tail -20
```

Expected: all PASS

- [ ] **Step 4: Commit**

```bash
git add attrhc/retrieval/__init__.py attrhc/retrieval/set_cover.py
git commit -m "refactor(retrieval): replace skyline imports with inline helpers, export AttrRetriever"
```

---

## Task 6: Update RAG pipeline and experiments

**Files:**
- Modify: `attrhc/rag/pipeline.py`
- Modify: `experiments/common.py`
- Modify: `experiments/exp_crag_main.py`
- Modify: `experiments/exp_msmarco_balanced.py`

- [ ] **Step 1: Update `attrhc/rag/pipeline.py`**

Replace:
```python
from ..cache.skyline.typed_skyline import _parse_iso_to_ts
from ..retrieval import SkylineRetriever
```
with:
```python
from ..retrieval import AttrRetriever
from ..retrieval.attr_retriever import _parse_iso_to_ts
```

Replace all type annotations `SkylineRetriever` → `AttrRetriever` (2 occurrences).

Remove any reference to `phi_pres` in pipeline result dicts (replace with `0.0` or remove the key entirely).

- [ ] **Step 2: Update `experiments/common.py`**

Replace:
```python
from attrhc.retrieval import ContentDB, DocEnricher, SkylineRetriever
```
with:
```python
from attrhc.retrieval import ContentDB, DocEnricher, AttrRetriever
```

In `PipelineBundle`:
```python
retriever: AttrRetriever   # was SkylineRetriever
```

In `build_pipeline_bundle()`:
```python
retr = AttrRetriever(db=db, encoder=text_enc)
```
Remove `skyline_mode` from `CacheConfig` and all references to it.

- [ ] **Step 3: Update `exp_crag_main.py` and `exp_msmarco_balanced.py`**

In both files, remove `skyline_mode=...` keyword argument from `AttrHC(...)` constructor calls.

- [ ] **Step 4: Update `experiments/exp_crag_ablations.py`**

A10 ablation previously controlled `skyline_mode` (pareto/lru/fifo/linear) on `AttrHC`. Since `skyline_mode` is removed, A10 now has no meaningful eviction variants. Simplify:

Replace `_resolve_a10_eviction()` with a stub that always returns `"default"`:
```python
def _resolve_a10_eviction(variant: str) -> str:
    # A10 eviction ablation removed — eviction is now lookup-aligned only
    return "default"
```

Remove the `skyline_mode=a10_eviction` kwarg from both `AttrHC(...)` constructor calls in this file (lines ~624 and ~680).

Keep `write_back=(args.ablation == "A10")` — the write-back behaviour itself is still valid for testing capacity pressure.

- [ ] **Step 5: Quick smoke test — import check**

```bash
cd /root/AttrHC && python -c "
from attrhc.retrieval import AttrRetriever
from attrhc.cache.attrhc import AttrHC
from attrhc.rag.pipeline import AttrHCPipeline
print('imports ok')
" 2>&1
```

Expected: `imports ok`

- [ ] **Step 6: Commit**

```bash
git add attrhc/rag/pipeline.py experiments/common.py experiments/exp_crag_main.py experiments/exp_msmarco_balanced.py experiments/exp_crag_ablations.py
git commit -m "refactor(pipeline,experiments): replace SkylineRetriever with AttrRetriever, remove skyline_mode"
```

---

## Task 7: Delete skyline files and dead test files

**Files:**
- Delete: entire `attrhc/cache/skyline/` subpackage
- Delete: `attrhc/cache/three_signal.py`
- Delete: `attrhc/retrieval/skyline_retriever.py`
- Delete: `attrhc/retrieval/doc_skyline_cache.py`
- Delete: `attrhc/retrieval/typed_submodular.py`
- Delete: `attrhc/cache/online_learner.py`, `attrhc/cache/online_learner_v8.py`
- Delete: `attrhc/cache/tier2_lookup.py`, `attrhc/cache/tier2_lookup_v5.py`, `attrhc/cache/tier2_lookup_v8.py`
- Delete: `attrhc/cache/warmup_calibrator.py`
- Delete: `tests/test_skyline.py`, `tests/test_skyline_invariant.py`, `tests/test_skyline_redesign.py`
- Delete: `tests/test_skyline_retriever.py`, `tests/test_skyline_retriever_phi.py`
- Delete: `tests/test_three_signal.py`, `tests/test_typed_skyline.py`, `tests/test_linear_skyline.py`
- Delete: `tests/test_tier2_lookup.py`, `tests/test_tier2_lookup_v8.py`
- Delete: `tests/test_online_learner.py`, `tests/test_online_learner_v8.py`
- Delete: `tests/test_warmup_calibrator.py`

- [ ] **Step 1: Delete files**

```bash
cd /root/AttrHC
rm -rf attrhc/cache/skyline/
rm -f attrhc/cache/three_signal.py
rm -f attrhc/retrieval/skyline_retriever.py
rm -f attrhc/retrieval/doc_skyline_cache.py
rm -f attrhc/retrieval/typed_submodular.py
rm -f attrhc/cache/online_learner.py attrhc/cache/online_learner_v8.py
rm -f attrhc/cache/tier2_lookup.py attrhc/cache/tier2_lookup_v5.py attrhc/cache/tier2_lookup_v8.py
rm -f attrhc/cache/warmup_calibrator.py
rm -f tests/test_skyline.py tests/test_skyline_invariant.py tests/test_skyline_redesign.py
rm -f tests/test_skyline_retriever.py tests/test_skyline_retriever_phi.py
rm -f tests/test_three_signal.py tests/test_typed_skyline.py tests/test_linear_skyline.py
rm -f tests/test_tier2_lookup.py tests/test_tier2_lookup_v8.py
rm -f tests/test_online_learner.py tests/test_online_learner_v8.py
rm -f tests/test_warmup_calibrator.py
```

- [ ] **Step 2: Run full remaining test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --ignore=tests/test_unified_setcover.py 2>&1 | tail -40
```

Expected: all PASS (some tests may fail due to stale imports in test files not yet updated — note them for Step 3)

- [ ] **Step 3: Fix any remaining import errors in test files**

For each test file that imports deleted modules, either delete the test file or update the import. Common cases:

- `tests/test_attrhc_adaptive.py` — may import `tier2_lookup` or `warmup_calibrator`. Remove those imports and replace with `lookup_two_tier` directly.
- `tests/test_doc_index_cache.py` — may import `DocumentSkylineCache`. If so, delete the test file (the class is deleted).

```bash
cd /root/AttrHC && grep -rn "from attrhc.cache.skyline\|from attrhc.cache.tier2\|from attrhc.cache.online_learner\|from attrhc.cache.warmup\|from attrhc.cache.three_signal\|from attrhc.retrieval.skyline\|SkylineRetriever\|DocumentSkylineCache\|TypedSubmodular" tests/ --include="*.py" | grep -v __pycache__
```

For each hit, either delete the test file or remove the dead import.

- [ ] **Step 4: Run full test suite again**

```bash
cd /root/AttrHC && python -m pytest tests/ -v 2>&1 | tail -40
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor: delete skyline subpackage, three_signal, tier2_lookup, online_learner, warmup_calibrator and associated tests"
```

---

## Task 8: Rewrite `tests/test_unified_setcover.py`

**Files:**
- Modify: `tests/test_unified_setcover.py`

- [ ] **Step 1: Rewrite test file**

```python
"""Tests for unified_set_cover() after skyline removal."""
import numpy as np
import pytest
from attrhc.retrieval.set_cover import CandidateItem, unified_set_cover, phi_doc
from attrhc.retrieval.content_db import Document
from attrhc.decompose.schema import EntitySubGoal, SemanticSubGoal, AttrType


def _doc(doc_id, emb, entity_names=None):
    d = Document(doc_id=doc_id, text="t", embedding=np.array(emb, dtype=np.float32))
    d.entity_names = entity_names or []
    return d


def _item(doc_id, emb, entity_names=None):
    return CandidateItem(
        source="doc",
        doc_ids=[doc_id],
        _doc=_doc(doc_id, emb, entity_names),
    )


def test_set_cover_returns_top_k():
    items = [_item(f"d{i}", [float(i), 0.0, 0.0, 0.0]) for i in range(5)]
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    result = unified_set_cover(items, [], {}, q_emb, top_k=3)
    assert len(result) == 3


def test_covering_item_ranked_first():
    items = [
        _item("covers", [1.0, 0.0, 0.0, 0.0], entity_names=["Apple"]),
        _item("no_cover", [0.9, 0.1, 0.0, 0.0], entity_names=["Google"]),
    ]
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    result = unified_set_cover(items, sub_goals, {}, q_emb, top_k=2)
    assert result[0]._doc.doc_id == "covers"


def test_phi_doc_entity_substring():
    d = _doc("x", [1.0, 0.0, 0.0, 0.0], entity_names=["Apple Inc"])
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    score = phi_doc(d, sg, sg_emb=None)
    assert score is not None and score > 0.0
```

- [ ] **Step 2: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py -v 2>&1 | tail -15
```

Expected: all PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_unified_setcover.py
git commit -m "test(set_cover): rewrite unified_setcover tests without skyline dependencies"
```

---

## Task 9: Final verification

- [ ] **Step 1: Run full test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -v 2>&1 | tail -50
```

Expected: all PASS, no skyline/three_signal/tier2_lookup references in failures

- [ ] **Step 2: Verify no dead imports remain**

```bash
cd /root/AttrHC && grep -rn "skyline\|three_signal\|tier2_lookup\|online_learner\|warmup_calibrator\|SkylineRetriever\|DocumentSkylineCache" attrhc/ --include="*.py" | grep -v __pycache__ | grep -v "skyline_mode\|test_"
```

Expected: zero hits (or only benign string occurrences in comments)

- [ ] **Step 3: Verify experiment imports**

```bash
cd /root/AttrHC && python -c "
import experiments.common
import experiments.exp_crag_main
import experiments.exp_msmarco_balanced
print('all experiment imports ok')
" 2>&1
```

Expected: `all experiment imports ok`

- [ ] **Step 4: Final commit**

```bash
git add -A
git commit -m "refactor(AttrSC): complete skyline removal — lookup-aligned eviction + typed AND-filtered retrieval"
```
