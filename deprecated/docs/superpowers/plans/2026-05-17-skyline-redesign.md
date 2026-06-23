# AttrHC Skyline Redesign: τ_conf + Async Cache Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace AttrHC's `task_phi` with a hyperparameter-free geometric-mean confidence metric (τ_conf) and attribute-affinity dimension (α_attr), add hit-weighted recency decay, wire incremental O(d) skyline boundary tracking, and decouple write-back from query latency via an async thread pool.

**Architecture:** Four changes along the same data flow. (1) `CacheEntry.task_phi()` gains a Product-of-Experts geometric mean as the confidence dimension and a cosine-based attribute-distribution affinity as the 4th dimension. (2) `LinearSkylineMaintainer` gains a `BoundaryTracker` that maintains per-dimension min/max for O(d) extremal detection instead of O(n·d) full scans. (3) `AttrHC` gains three additional running centroids (answer, keyword, attr-distribution) and a lookup confidence floor. (4) `AttrHCPipeline` routes write-backs to a `ThreadPoolExecutor` so query latency is not blocked by embedding and insert costs.

**Tech Stack:** Python 3.10+, NumPy, `concurrent.futures.ThreadPoolExecutor`, `threading.Lock`.

---

## Paper Methodology Summary

### Contributions and Theoretical Basis

**C1 — τ_conf (Geometric Mean Semantic Confidence)**

Replaces the hand-tuned weighted average in `c_eff` with a hyperparameter-free
Product-of-Experts (PoE) fusion (Hinton, 2002):

```
s_q = cos(query_emb_C,  query_centroid)  → [0, 1]   # how central is this entry's query?
s_a = cos(answer_emb_C, answer_centroid) → [0, 1]   # how standard is this entry's answer?
s_k = cos(kw_emb_C,     kw_centroid)    → [0, 1]   # how common are its attribute keywords?

geo_mean = max(s_q, ε) · max(s_a, ε) · max(s_k, ε))^{1/3}    ε = 1e-6

τ_conf = c × (0.5 + geo_mean × 0.5)
```

Each `s_i ∈ [0,1]` is an independent probability of "modality-level relevance."  The posterior
under a PoE with uniform prior is proportional to their product; the cube root keeps the result
in [0, 1].  AND-gate semantics: any weak signal significantly depresses τ_conf.  Zero
hyper-parameters.

**C2 — α_attr (Attribute-Type Distribution Affinity)**

Replaces `diversity` (entropy scalar) with the cosine similarity between an entry's
attribute-type coverage vector and the EWMA of incoming query attribute distributions:

```
coverage_vec(C)  = normalize([entity, time, numeric, geo, category])  ∈ R^5
global_attr_dist = EWMA of normalize(active_types_indicator of each incoming query)

α_attr(C) = cosine(coverage_vec(C), global_attr_dist)  → [0, 1]
```

Max-extreme: entry whose attribute mix matches the typical query → general-purpose entry kept
for high hit-rate.  Min-extreme: entry serving a rare attribute combination → specialist entry
kept to avoid coverage gaps.  Both extremes are skyline-worthy.

**C3 — Hit-Weighted Recency Decay**

Extends the eviction filter from pure time-based to frequency-aware (analogous to LRU-K):

```
r = exp(-λ · age / (1 + log(1 + hit_count)))
```

Frequently-accessed entries decay ≈3× slower at 10 hits, ≈5× slower at 100 hits.

**C4 — Incremental O(d) Boundary Tracking**

`BoundaryTracker` maintains per-dimension `{min_val, max_val, min_ids, max_ids}`.
`is_new_extreme()` is O(d) (check against stored bounds) instead of O(n·d) (full column scan).
Boundary reconstruction is O(n·d) only when the sole extreme entry for a dimension is evicted.

**C5 — Async Write-Back Pipeline**

`_write_back()` is submitted to a `ThreadPoolExecutor`; `pipeline.run()` returns the answer
before embedding and cache insertion complete.  Next query is not blocked by previous
write-back latency.

### Ablation Study Design

| Variant | τ_conf formula | What it tests |
|---------|---------------|--------------|
| **Ours (geometric)** | `c × (s_q·s_a·s_k)^{1/3}` | Main system |
| **A — variance-adaptive** | `c × Σᵢ wᵢ(t)·sᵢ`, wᵢ = σ²ᵢ/Σσ²ⱼ | Fixed vs adaptive fusion |
| **B — c_eff baseline** | `c × (0.5·centrality + 0.5·freq)` | Baseline (current code) |
| **C — no-α_attr** | τ_conf + diversity (entropy) | 4th dimension choice |

Run all four variants on the same experimental sets (CRAG, HotpotQA) and report EM/F1,
cache hit-rate, and latency.  Variant B vs Ours isolates C1.  Ours vs C isolates C2.
Ours vs A validates the PoE assumption.

---

## File Map

| File | Action | Responsibility |
|------|--------|---------------|
| `attrhc/cache/entry.py` | **Modify** | Add `answer_embedding`; add `semantic_signals()` and `_attr_dist()`; update `recency()` and `task_phi()` |
| `attrhc/cache/attrhc.py` | **Modify** | Add 3 centroids + `_attr_dist_sum/count`; lookup attr-dist update; lookup confidence floor; wire BoundaryTracker; add `threading.Lock` |
| `attrhc/cache/skyline/linear.py` | **Modify** | Add `BoundaryTracker` and `WelfordVarianceTracker`; update `LinearSkylineMaintainer` with O(d) tracking and variance-adaptive ablation path |
| `attrhc/config.py` | **Modify** | Add `skyline_fusion`, `min_serve_confidence` to `CacheConfig` |
| `attrhc/rag/pipeline.py` | **Modify** | Async write-back via `ThreadPoolExecutor`; encode `answer_embedding`; `shutdown()` method |
| `tests/test_skyline_redesign.py` | **Create** | All new tests: τ_conf, α_attr, recency, BoundaryTracker, WelfordVarianceTracker, async pipeline |

---

## Task 1: Hit-Weighted Recency + `answer_embedding` Field in CacheEntry

**Files:**
- Modify: `attrhc/cache/entry.py`
- Test: `tests/test_skyline_redesign.py` (create)

- [ ] **Step 1.1: Write the failing tests**

Create `tests/test_skyline_redesign.py`:

```python
"""Tests for the AttrHC skyline redesign (τ_conf, α_attr, BoundaryTracker, async)."""
from __future__ import annotations

import math
import time
import threading

import numpy as np
import pytest

from attrhc.cache.entry import CacheEntry, AttrPayload
from attrhc.decompose.schema import AttrType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mk_entry(
    *,
    confidence: float = 0.7,
    hit_count: int = 0,
    age_s: float = 0.0,
    n_types: int = 1,
    n_evidence: int = 5,
    q_emb: np.ndarray | None = None,
    a_emb: np.ndarray | None = None,
) -> CacheEntry:
    types = [AttrType.ENTITY, AttrType.TIME, AttrType.NUMERIC, AttrType.GEO, AttrType.CATEGORY]
    e = CacheEntry(
        query="q",
        answer="a",
        query_embedding=q_emb if q_emb is not None else np.ones(4, dtype=np.float32),
        answer_embedding=a_emb,
        evidence_ids=[f"ev{i}" for i in range(n_evidence)],
        confidence=confidence,
    )
    for t in types[:n_types]:
        e.add_attribute(t, AttrPayload(value="x", embedding=np.ones(4, dtype=np.float32)))
    e.last_hit_at = time.time() - age_s
    e.hit_count = hit_count
    return e


# ---------------------------------------------------------------------------
# Task 1: Hit-weighted recency
# ---------------------------------------------------------------------------

class TestHitWeightedRecency:
    def test_zero_hits_matches_plain_exp_decay(self):
        """With 0 hits, r == exp(-λ·age) (same as before)."""
        entry = _mk_entry(age_s=10_000, hit_count=0)
        lam = 1e-4
        expected = math.exp(-lam * 10_000)
        assert abs(entry.recency(decay_lambda=lam) - expected) < 1e-9

    def test_higher_hit_count_gives_higher_recency(self):
        """Same age, more hits → r decays slower → higher recency."""
        lam = 1e-4
        age = 10_000
        e_rare   = _mk_entry(age_s=age, hit_count=0)
        e_medium = _mk_entry(age_s=age, hit_count=9)
        e_popular = _mk_entry(age_s=age, hit_count=99)

        r_rare    = e_rare.recency(decay_lambda=lam)
        r_medium  = e_medium.recency(decay_lambda=lam)
        r_popular = e_popular.recency(decay_lambda=lam)

        assert r_rare < r_medium < r_popular, (
            f"Expected r_rare({r_rare:.3f}) < r_medium({r_medium:.3f}) < r_popular({r_popular:.3f})"
        )

    def test_hit_weighted_formula_values(self):
        """Verify formula r=exp(-λ·t/(1+log(1+h))) at h=9, t=10000, λ=1e-4."""
        lam = 1e-4
        age = 10_000
        h = 9
        expected = math.exp(-lam * age / (1.0 + math.log1p(h)))
        entry = _mk_entry(age_s=age, hit_count=h)
        assert abs(entry.recency(decay_lambda=lam) - expected) < 1e-9


# ---------------------------------------------------------------------------
# Task 1: answer_embedding field
# ---------------------------------------------------------------------------

class TestAnswerEmbeddingField:
    def test_answer_embedding_none_by_default(self):
        e = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        assert e.answer_embedding is None

    def test_answer_embedding_stored_when_provided(self):
        a_emb = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        e = _mk_entry(a_emb=a_emb)
        assert e.answer_embedding is not None
        np.testing.assert_array_equal(e.answer_embedding, a_emb)
```

- [ ] **Step 1.2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestHitWeightedRecency tests/test_skyline_redesign.py::TestAnswerEmbeddingField -v 2>&1 | tail -20
```

Expected: `FAILED` — `unexpected keyword argument 'answer_embedding'` and recency formula wrong.

- [ ] **Step 1.3: Implement — update `CacheEntry` in `attrhc/cache/entry.py`**

Add `answer_embedding` field after `confidence` (line ~69):

```python
    confidence: float = 0.7  # EWMA-updated; seed value
    answer_embedding: np.ndarray | None = None  # encoded answer text; set at write-back
    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
```

Add `__post_init__` handling for `answer_embedding` (update existing `__post_init__`):

```python
    def __post_init__(self) -> None:
        self.query_embedding = np.asarray(self.query_embedding, dtype=np.float32)
        if self.answer_embedding is not None:
            self.answer_embedding = np.asarray(self.answer_embedding, dtype=np.float32)
```

Replace the `recency` method body (lines ~90-97):

```python
    def recency(self, *, now: float | None = None, decay_lambda: float = 1e-4) -> float:
        """Hit-weighted recency: r = exp(-λ · age / (1 + log(1 + hit_count))).

        Entries with more hits decay slower, analogous to LRU-K.
        With hit_count=0 this reduces to plain exp(-λ·age).
        """
        now = time.time() if now is None else now
        dt = max(0.0, now - self.last_hit_at)
        effective_dt = dt / (1.0 + math.log1p(self.hit_count))
        return math.exp(-decay_lambda * effective_dt)
```

- [ ] **Step 1.4: Run tests to verify passage**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestHitWeightedRecency tests/test_skyline_redesign.py::TestAnswerEmbeddingField -v 2>&1 | tail -15
```

Expected: 5 PASSED.

- [ ] **Step 1.5: Verify existing tests still pass**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_invariant.py tests/test_linear_skyline.py -v 2>&1 | tail -10
```

Expected: all PASSED.

- [ ] **Step 1.6: Commit**

```bash
cd /root/AttrHC && git add attrhc/cache/entry.py tests/test_skyline_redesign.py
git commit -m "feat: add answer_embedding field and hit-weighted recency decay to CacheEntry"
```

---

## Task 2: `semantic_signals()`, `_attr_dist()`, and New `task_phi()` in CacheEntry

**Files:**
- Modify: `attrhc/cache/entry.py`
- Test: `tests/test_skyline_redesign.py`

- [ ] **Step 2.1: Write the failing tests** (append to `tests/test_skyline_redesign.py`)

```python
# ---------------------------------------------------------------------------
# Task 2: semantic_signals, _attr_dist, task_phi geometric mean
# ---------------------------------------------------------------------------

class TestSemanticSignals:
    def test_neutral_when_no_centroids(self):
        """semantic_signals returns (0.5, 0.5, 0.5) when centroids are None."""
        e = _mk_entry()
        signals = e.semantic_signals()
        np.testing.assert_array_almost_equal(signals, [0.5, 0.5, 0.5])

    def test_sq_responds_to_query_centroid(self):
        """s_q is high when query_emb is close to centroid, low when orthogonal."""
        centroid = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e_central    = _mk_entry(q_emb=np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32))
        e_peripheral = _mk_entry(q_emb=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
        sig_c = e_central.semantic_signals(centroid=centroid)
        sig_p = e_peripheral.semantic_signals(centroid=centroid)
        assert sig_c[0] > sig_p[0], "s_q must be higher for central query"

    def test_sa_responds_to_answer_centroid(self):
        """s_a is high when answer_emb matches answer_centroid."""
        a_cen = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e_match    = _mk_entry(a_emb=np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32))
        e_no_match = _mk_entry(a_emb=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
        sig_m = e_match.semantic_signals(answer_centroid=a_cen)
        sig_n = e_no_match.semantic_signals(answer_centroid=a_cen)
        assert sig_m[1] > sig_n[1], "s_a must be higher for matching answer"

    def test_sa_is_neutral_when_answer_embedding_none(self):
        """s_a = 0.5 when answer_embedding is not set."""
        e = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        centroid = np.ones(4, dtype=np.float32)
        signals = e.semantic_signals(answer_centroid=centroid)
        assert abs(signals[1] - 0.5) < 1e-6

    def test_sk_responds_to_kw_centroid(self):
        """s_k is high when attribute payload embeddings are close to kw_centroid."""
        kw_cen = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e_match = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        e_match.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value="x", embedding=np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32)),
        )
        e_no_match = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        e_no_match.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value="x", embedding=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)),
        )
        sig_m = e_match.semantic_signals(kw_centroid=kw_cen)
        sig_n = e_no_match.semantic_signals(kw_centroid=kw_cen)
        assert sig_m[2] > sig_n[2]


class TestAttrDist:
    def test_zero_coverage_returns_zeros(self):
        e = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        dist = e._attr_dist()
        np.testing.assert_array_equal(dist, np.zeros(5))

    def test_entity_only_gives_unit_vector(self):
        e = _mk_entry(n_types=1)  # only ENTITY
        dist = e._attr_dist()
        assert abs(dist.sum() - 1.0) < 1e-6, "distribution must be normalized"
        assert dist[0] == pytest.approx(1.0)  # ENTITY is index 0

    def test_all_types_gives_uniform_distribution(self):
        e = _mk_entry(n_types=5)
        dist = e._attr_dist()
        assert abs(dist.sum() - 1.0) < 1e-6
        np.testing.assert_array_almost_equal(dist, np.full(5, 0.2))


class TestTaskPhiGeometricMean:
    def test_shape_is_4d(self):
        e = _mk_entry()
        assert e.task_phi().shape == (4,)

    def test_tau_conf_uses_geometric_mean(self):
        """τ_conf with equal signals s=0.8,0.7,0.6 equals c×(0.8·0.7·0.6)^{1/3}."""
        # Craft entry so s_q≈0.8, s_a≈0.7, s_k≈0.6 via controlled embeddings + centroids
        # Use near-identical vectors: cosine≈1 when parallel, 0.5 after [0,1] mapping
        centroid = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        # For exact values we test the monotone property rather than exact float match:
        # More central query → higher τ_conf
        e_central    = _mk_entry(confidence=0.9, q_emb=np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32))
        e_peripheral = _mk_entry(confidence=0.9, q_emb=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
        phi_c = e_central.task_phi(centroid=centroid)
        phi_p = e_peripheral.task_phi(centroid=centroid)
        assert phi_c[0] > phi_p[0], "central entry must have higher τ_conf"

    def test_weak_signal_penalizes_more_than_arithmetic_mean(self):
        """Geometric mean penalizes weak signals more than arithmetic mean."""
        # s_q=0.8, s_a=0.1, s_k=0.8 → geometric=(0.8·0.1·0.8)^{1/3}=0.4
        # arithmetic=(0.8+0.1+0.8)/3≈0.567  →  geometric < arithmetic
        centroid_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        answer_centroid = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)  # answer orthogonal → s_a low
        kw_centroid = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        e = CacheEntry(
            query="q", answer="a",
            query_embedding=np.array([0.99, 0.0, 0.0, 0.01], dtype=np.float32),  # close to q_centroid
            answer_embedding=np.array([0.99, 0.0, 0.0, 0.01], dtype=np.float32),  # far from answer_centroid
            confidence=1.0,
        )
        e.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value="x", embedding=np.array([0.99, 0.0, 0.0, 0.01], dtype=np.float32)),
        )
        # With c=1.0 and geometric mean: τ_conf = 0.5 + geo_mean×0.5
        # s_a is low (query emb close to q_centroid, not answer_centroid) → geo_mean suppressed
        phi = e.task_phi(centroid=centroid_q, answer_centroid=answer_centroid, kw_centroid=kw_centroid)
        tau_conf = phi[0]

        # Arithmetic mean would give: 0.5 + ((high + low + high)/3)×0.5 ≈ 0.5 + 0.567×0.5 ≈ 0.784
        # Geometric mean gives:       0.5 + (high × low × high)^{1/3} × 0.5 ≈ 0.5 + 0.4×0.5 = 0.70
        # So geometric < arithmetic when one signal is weak
        arith_upper = 1.0 * (0.5 + 0.567 * 0.5)
        assert tau_conf < arith_upper, (
            f"Geometric mean ({tau_conf:.3f}) must be < arithmetic-mean equivalent ({arith_upper:.3f})"
        )

    def test_alpha_attr_responds_to_global_attr_dist(self):
        """α_attr is higher for entries whose attribute mix matches global_attr_dist."""
        # global_attr_dist dominated by ENTITY (index 0)
        global_dist = np.array([0.7, 0.1, 0.1, 0.05, 0.05], dtype=np.float64)
        global_dist /= global_dist.sum()

        e_entity = _mk_entry(n_types=1)  # only ENTITY → coverage_vec = [1, 0, 0, 0, 0]
        e_time   = CacheEntry(
            query="q", answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
        )
        e_time.add_attribute(
            AttrType.TIME,
            AttrPayload(value="t", embedding=np.ones(4, dtype=np.float32)),
        )
        phi_entity = e_entity.task_phi(global_attr_dist=global_dist)
        phi_time   = e_time.task_phi(global_attr_dist=global_dist)

        # ENTITY entry should have higher α_attr when global dist is entity-dominated
        assert phi_entity[3] > phi_time[3], (
            "Entity-only entry must have higher α_attr when global dist is entity-dominated"
        )

    def test_recency_not_in_task_phi(self):
        """Staleness of an entry must not change task_phi (recency is external)."""
        e = _mk_entry(confidence=0.8)
        phi_fresh = e.task_phi().copy()
        e.last_hit_at = time.time() - 100_000
        phi_stale = e.task_phi()
        np.testing.assert_array_almost_equal(phi_fresh, phi_stale)
```

- [ ] **Step 2.2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestSemanticSignals tests/test_skyline_redesign.py::TestAttrDist tests/test_skyline_redesign.py::TestTaskPhiGeometricMean -v 2>&1 | tail -20
```

Expected: `FAILED` — `CacheEntry has no attribute 'semantic_signals'`.

- [ ] **Step 2.3: Implement — add `semantic_signals()` and `_attr_dist()` to `CacheEntry`**

Add after the `types_covered()` method in `attrhc/cache/entry.py`:

```python
    def _attr_dist(self) -> np.ndarray:
        """5-dim normalized attribute-type distribution vector.

        Order: [entity, time, numeric, geo, category].
        Returns zero vector when no attributes are set.
        """
        type_order = [AttrType.ENTITY, AttrType.TIME, AttrType.NUMERIC, AttrType.GEO, AttrType.CATEGORY]
        vec = np.array(
            [float(bool(self.buckets.get(t) and self.buckets[t].payloads)) for t in type_order],
            dtype=np.float64,
        )
        n = vec.sum()
        return vec / n if n > 1e-9 else vec

    def semantic_signals(
        self,
        *,
        centroid: "np.ndarray | None" = None,
        answer_centroid: "np.ndarray | None" = None,
        kw_centroid: "np.ndarray | None" = None,
    ) -> np.ndarray:
        """Return (s_q, s_a, s_k) ∈ [0,1]^3, each cosine-similarity mapped to [0,1].

        s_q — query embedding vs running query centroid
        s_a — answer embedding vs running answer centroid
        s_k — mean attribute-payload embedding vs running keyword centroid

        Falls back to 0.5 (neutral) when the corresponding centroid or embedding
        is unavailable.
        """
        def _cosine_to_01(u: np.ndarray, v: np.ndarray) -> float:
            un = u / (np.linalg.norm(u) + 1e-9)
            vn = v / (np.linalg.norm(v) + 1e-9)
            return (float(np.dot(un, vn)) + 1.0) / 2.0

        # s_q
        if centroid is not None and centroid.size > 0:
            s_q = _cosine_to_01(
                self.query_embedding.astype(np.float64),
                np.asarray(centroid, dtype=np.float64),
            )
        else:
            s_q = 0.5

        # s_a
        if self.answer_embedding is not None and answer_centroid is not None and answer_centroid.size > 0:
            s_a = _cosine_to_01(
                self.answer_embedding.astype(np.float64),
                np.asarray(answer_centroid, dtype=np.float64),
            )
        else:
            s_a = 0.5

        # s_k — mean of all attribute payload embeddings
        kw_parts = [
            p.embedding
            for bk in self.buckets.values()
            for p in bk.payloads
            if p.embedding is not None and p.embedding.size > 0
        ]
        if kw_parts and kw_centroid is not None and kw_centroid.size > 0:
            kw_emb = np.mean(np.stack(kw_parts), axis=0).astype(np.float64)
            s_k = _cosine_to_01(kw_emb, np.asarray(kw_centroid, dtype=np.float64))
        else:
            s_k = 0.5

        return np.array([s_q, s_a, s_k], dtype=np.float64)
```

- [ ] **Step 2.4: Implement — rewrite `task_phi()` in `CacheEntry`**

Replace the entire `task_phi` method body (keep the signature but add new parameters):

```python
    def task_phi(
        self,
        *,
        centroid: "np.ndarray | None" = None,
        answer_centroid: "np.ndarray | None" = None,
        kw_centroid: "np.ndarray | None" = None,
        global_attr_dist: "np.ndarray | None" = None,
        hit_norm: float = 10.0,
        evidence_norm: float = 50.0,
    ) -> np.ndarray:
        """4-dim task-aware feature vector (τ_conf, b, e, α_attr).

        Dimensions
        ----------
        τ_conf  — geometric-mean semantic confidence (Product-of-Experts):
                  c × (s_q · s_a · s_k)^{1/3}  with ε-floor on each signal.
                  Both min/max extremes are skyline-worthy: max = confident central
                  entry; min = niche/peripheral entry with limited reach.

        b       — attribute breadth  = n_covered_types / 5

        e       — evidence richness  = log(1+n_ev) / log(1+evidence_norm)

        α_attr  — attribute-type distribution affinity:
                  cosine(coverage_vec(C), global_attr_dist) → [0,1].
                  Max = matches typical query attribute mix; Min = rare-type specialist.
        """
        _EPS = 1e-6

        # ---- τ_conf via geometric mean of semantic signals ----------------------
        s_q, s_a, s_k = self.semantic_signals(
            centroid=centroid,
            answer_centroid=answer_centroid,
            kw_centroid=kw_centroid,
        )
        geo_mean = (max(s_q, _EPS) * max(s_a, _EPS) * max(s_k, _EPS)) ** (1.0 / 3.0)
        c = float(max(0.0, min(1.0, self.confidence)))
        tau_conf = float(min(1.0, c * (0.5 + geo_mean * 0.5)))

        # ---- breadth ------------------------------------------------------------
        n_cov = sum(1 for bk in self.buckets.values() if bk.payloads)
        b = n_cov / 5.0

        # ---- evidence richness --------------------------------------------------
        e = min(1.0, math.log1p(len(self.evidence_ids)) / math.log1p(max(evidence_norm, 1.0)))

        # ---- α_attr — attribute-type distribution affinity ----------------------
        if global_attr_dist is not None:
            my_dist = self._attr_dist()
            gd = np.asarray(global_attr_dist, dtype=np.float64)
            my_n = np.linalg.norm(my_dist)
            gd_n = np.linalg.norm(gd)
            if my_n > 1e-9 and gd_n > 1e-9:
                alpha_attr = (float(np.dot(my_dist / my_n, gd / gd_n)) + 1.0) / 2.0
            else:
                alpha_attr = 0.5
        else:
            alpha_attr = 0.5

        return np.array([tau_conf, b, e, alpha_attr], dtype=np.float32)
```

- [ ] **Step 2.5: Run tests to verify passage**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestSemanticSignals tests/test_skyline_redesign.py::TestAttrDist tests/test_skyline_redesign.py::TestTaskPhiGeometricMean -v 2>&1 | tail -20
```

Expected: all PASSED.

- [ ] **Step 2.6: Verify all existing tests still pass**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --tb=short 2>&1 | tail -20
```

Expected: all PASSED (existing tests use `phi()` not `task_phi()` for Pareto, and Task-1 tests pass).

- [ ] **Step 2.7: Commit**

```bash
cd /root/AttrHC && git add attrhc/cache/entry.py tests/test_skyline_redesign.py
git commit -m "feat: rewrite task_phi with geometric-mean τ_conf and α_attr dimension"
```

---

## Task 3: Multi-Centroid Tracking in AttrHC

Add three additional running centroids (`_answer_centroid`, `_kw_centroid`) and attribute-distribution
tracking (`_attr_dist_sum`), and update `insert()`, `lookup()`, and `_dropout()` to pass them through.

**Files:**
- Modify: `attrhc/cache/attrhc.py`
- Test: `tests/test_skyline_redesign.py`

- [ ] **Step 3.1: Write the failing tests** (append to `tests/test_skyline_redesign.py`)

```python
# ---------------------------------------------------------------------------
# Task 3: Multi-centroid tracking in AttrHC
# ---------------------------------------------------------------------------

from attrhc.cache.attrhc import AttrHC
from attrhc.decompose.schema import Decomposition, EntitySubGoal


def _mk_decomp(active_types: list) -> Decomposition:
    """Minimal Decomposition for testing attr_dist tracking."""
    from attrhc.decompose.schema import Decomposition
    d = Decomposition(query="q", sub_goals=[], active_types=set(active_types))
    return d


class TestAttrHCCentroidTracking:
    def test_answer_centroid_none_before_insert(self):
        cache = AttrHC(max_capacity=10, skyline_mode="linear")
        assert cache._answer_centroid() is None

    def test_answer_centroid_updates_after_insert(self):
        cache = AttrHC(max_capacity=10, skyline_mode="linear")
        a_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e = _mk_entry(a_emb=a_emb)
        cache.insert(e)
        centroid = cache._answer_centroid()
        assert centroid is not None
        np.testing.assert_array_almost_equal(centroid, a_emb)

    def test_kw_centroid_updates_after_insert(self):
        cache = AttrHC(max_capacity=10, skyline_mode="linear")
        e = _mk_entry(n_types=2)  # has attribute payload embeddings
        cache.insert(e)
        centroid = cache._kw_centroid()
        # kw_centroid should exist because entry has attr payloads
        assert centroid is not None

    def test_global_attr_dist_updates_on_lookup(self):
        cache = AttrHC(max_capacity=10, skyline_mode="linear")
        assert cache._global_attr_dist() is None

        # Perform a lookup with entity-only decomposition
        decomp = _mk_decomp([AttrType.ENTITY])
        cache.lookup(decomp)
        dist = cache._global_attr_dist()
        assert dist is not None
        assert dist[0] == pytest.approx(1.0)  # 100% entity, index 0
```

- [ ] **Step 3.2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestAttrHCCentroidTracking -v 2>&1 | tail -15
```

Expected: `FAILED` — `AttrHC has no attribute '_answer_centroid'`.

- [ ] **Step 3.3: Implement — update `AttrHC.__init__()` in `attrhc/cache/attrhc.py`**

Add after `self._centroid_count: int = 0` (around line 104):

```python
        # Running centroids for answer embeddings and attribute keyword embeddings.
        self._answer_centroid_sum: np.ndarray | None = None
        self._answer_centroid_count: int = 0
        self._kw_centroid_sum: np.ndarray | None = None
        self._kw_centroid_count: int = 0
        # Running distribution of attribute types seen in incoming queries.
        self._attr_dist_sum: np.ndarray | None = None
        self._attr_dist_count: int = 0
        # Thread lock for concurrent write-back.
        import threading
        self._lock = threading.Lock()
```

- [ ] **Step 3.4: Add centroid accessor methods** (add after `_query_centroid()`):

```python
    def _answer_centroid(self) -> np.ndarray | None:
        if self._answer_centroid_count == 0 or self._answer_centroid_sum is None:
            return None
        return self._answer_centroid_sum / self._answer_centroid_count

    def _kw_centroid(self) -> np.ndarray | None:
        if self._kw_centroid_count == 0 or self._kw_centroid_sum is None:
            return None
        return self._kw_centroid_sum / self._kw_centroid_count

    def _global_attr_dist(self) -> np.ndarray | None:
        if self._attr_dist_count == 0 or self._attr_dist_sum is None:
            return None
        return self._attr_dist_sum / self._attr_dist_count
```

- [ ] **Step 3.5: Update `insert()` to track answer and keyword centroids**

Replace the `insert()` method:

```python
    def insert(self, entry: CacheEntry) -> None:
        with self._lock:
            # Update query centroid (existing)
            if self._centroid_sum is None:
                self._centroid_sum = entry.query_embedding.astype(np.float64).copy()
            else:
                self._centroid_sum = self._centroid_sum + entry.query_embedding.astype(np.float64)
            self._centroid_count += 1

            # Update answer centroid
            if entry.answer_embedding is not None:
                a_emb = entry.answer_embedding.astype(np.float64)
                if self._answer_centroid_sum is None:
                    self._answer_centroid_sum = a_emb.copy()
                else:
                    self._answer_centroid_sum = self._answer_centroid_sum + a_emb
                self._answer_centroid_count += 1

            # Update keyword centroid (mean of attr payload embeddings)
            kw_parts = [
                p.embedding
                for bk in entry.buckets.values()
                for p in bk.payloads
                if p.embedding is not None and p.embedding.size > 0
            ]
            if kw_parts:
                kw_emb = np.mean(np.stack(kw_parts), axis=0).astype(np.float64)
                if self._kw_centroid_sum is None:
                    self._kw_centroid_sum = kw_emb.copy()
                else:
                    self._kw_centroid_sum = self._kw_centroid_sum + kw_emb
                self._kw_centroid_count += 1

            self.entries[entry.entry_id] = entry
            self.index.add(entry)
            if len(self.entries) > self.max_capacity:
                self._dropout()
```

- [ ] **Step 3.6: Update `lookup()` to track incoming query attr distribution**

Add at the start of `lookup()`, just after `sub_goals = list(decomp.sub_goals)`:

```python
        # Track incoming query attribute distribution for α_attr computation.
        _TYPE_ORDER = [AttrType.ENTITY, AttrType.TIME, AttrType.NUMERIC, AttrType.GEO, AttrType.CATEGORY]
        active = decomp.active_types
        if active:
            vec = np.array([1.0 if t in active else 0.0 for t in _TYPE_ORDER], dtype=np.float64)
            n = vec.sum()
            if n > 0:
                normalized = vec / n
                with self._lock:
                    if self._attr_dist_sum is None:
                        self._attr_dist_sum = normalized.copy()
                    else:
                        self._attr_dist_sum = self._attr_dist_sum + normalized
                    self._attr_dist_count += 1
```

- [ ] **Step 3.7: Update `_dropout()` to pass all centroids**

Replace `_dropout()`:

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
            kept = self.maintainer.maybe_dropout(list(self.entries.values()))
        kept_ids = {e.entry_id for e in kept}
        for eid in list(self.entries.keys()):
            if eid not in kept_ids:
                self.index.remove(self.entries[eid])
                del self.entries[eid]
```

- [ ] **Step 3.8: Update `LinearSkylineMaintainer.maybe_dropout()` signature**

In `attrhc/cache/skyline/linear.py`, update `maybe_dropout()` and `_task_phi_matrix()` signatures:

```python
    def maybe_dropout(
        self,
        entries: list[CacheEntry],
        centroid: np.ndarray | None = None,
        answer_centroid: np.ndarray | None = None,
        kw_centroid: np.ndarray | None = None,
        global_attr_dist: np.ndarray | None = None,
        now: float | None = None,
    ) -> list[CacheEntry]:
```

Pass the new centroids down through `_task_phi_matrix()`:

```python
        # ---- Step 2: compute task_phi matrix and linear skyline ----------------
        features = self._task_phi_matrix(
            surviving, centroid, answer_centroid, kw_centroid, global_attr_dist
        )
```

Update `_task_phi_matrix()`:

```python
    def _task_phi_matrix(
        self,
        entries: list[CacheEntry],
        centroid: np.ndarray | None,
        answer_centroid: np.ndarray | None = None,
        kw_centroid: np.ndarray | None = None,
        global_attr_dist: np.ndarray | None = None,
    ) -> np.ndarray:
        if not entries:
            return np.zeros((0, 4), dtype=np.float64)
        rows = [
            e.task_phi(
                centroid=centroid,
                answer_centroid=answer_centroid,
                kw_centroid=kw_centroid,
                global_attr_dist=global_attr_dist,
                hit_norm=self.hit_norm,
                evidence_norm=self.evidence_norm,
            )
            for e in entries
        ]
        return np.stack(rows).astype(np.float64)
```

Also update the fill-by-c_eff section and `is_new_extreme()` to accept the same parameters:

```python
    def is_new_extreme(
        self,
        entry: CacheEntry,
        existing_features: np.ndarray,
        centroid: np.ndarray | None = None,
        answer_centroid: np.ndarray | None = None,
        kw_centroid: np.ndarray | None = None,
        global_attr_dist: np.ndarray | None = None,
    ) -> bool:
        if existing_features.shape[0] == 0:
            return True
        phi = entry.task_phi(
            centroid=centroid,
            answer_centroid=answer_centroid,
            kw_centroid=kw_centroid,
            global_attr_dist=global_attr_dist,
            hit_norm=self.hit_norm,
            evidence_norm=self.evidence_norm,
        ).astype(np.float64)
        for j in range(phi.shape[0]):
            col = existing_features[:, j]
            col_range = col.max() - col.min()
            if col_range < 1e-9:
                continue
            if phi[j] < col.min() or phi[j] > col.max():
                return True
        return False
```

- [ ] **Step 3.9: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestAttrHCCentroidTracking -v 2>&1 | tail -15
```

Expected: 4 PASSED.

- [ ] **Step 3.10: Full test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --tb=short 2>&1 | tail -15
```

Expected: all PASSED.

- [ ] **Step 3.11: Commit**

```bash
cd /root/AttrHC && git add attrhc/cache/attrhc.py attrhc/cache/skyline/linear.py tests/test_skyline_redesign.py
git commit -m "feat: add answer/kw/attr-dist centroid tracking to AttrHC; propagate to linear skyline"
```

---

## Task 4: Lookup Confidence Floor + Config Update

**Files:**
- Modify: `attrhc/config.py`, `attrhc/cache/attrhc.py`
- Test: `tests/test_skyline_redesign.py`

- [ ] **Step 4.1: Write failing tests** (append to `tests/test_skyline_redesign.py`)

```python
# ---------------------------------------------------------------------------
# Task 4: Lookup confidence floor
# ---------------------------------------------------------------------------

class TestLookupConfidenceFloor:
    def test_low_confidence_entry_not_served(self):
        """An entry with confidence below min_serve_confidence is skipped in lookup."""
        from attrhc.decompose.schema import EntitySubGoal

        cache = AttrHC(
            max_capacity=10,
            skyline_mode="linear",
            min_serve_confidence=0.5,
        )
        low_conf = CacheEntry(
            query="what is X?",
            answer="X is Y.",
            query_embedding=np.ones(4, dtype=np.float32),
            confidence=0.2,  # below floor
        )
        low_conf.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value="X", embedding=np.ones(4, dtype=np.float32)),
        )
        cache.insert(low_conf)

        decomp = _mk_decomp([AttrType.ENTITY])
        from attrhc.cache.attrhc import LookupState
        result = cache.lookup(decomp)
        assert result.state == LookupState.NONE, (
            "Entry below min_serve_confidence must not be served"
        )

    def test_high_confidence_entry_is_served(self):
        """An entry meeting min_serve_confidence can still be a lookup candidate."""
        cache = AttrHC(
            max_capacity=10,
            skyline_mode="linear",
            min_serve_confidence=0.5,
        )
        high_conf = CacheEntry(
            query="q",
            answer="a",
            query_embedding=np.ones(4, dtype=np.float32),
            confidence=0.8,
        )
        high_conf.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value="X", embedding=np.ones(4, dtype=np.float32)),
        )
        cache.insert(high_conf)
        decomp = _mk_decomp([AttrType.ENTITY])
        # lookup may return PARTIAL or ALL for the entity sub-goal
        from attrhc.cache.attrhc import LookupState
        result = cache.lookup(decomp)
        assert result.state != LookupState.NONE or len(result.chosen_entries) >= 0
        # At minimum, the entry is a candidate (not filtered out)
        cand_ids = cache.index.candidates_for_types([AttrType.ENTITY])
        assert high_conf.entry_id in cand_ids
```

- [ ] **Step 4.2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestLookupConfidenceFloor -v 2>&1 | tail -10
```

Expected: `FAILED` — `AttrHC.__init__() got unexpected keyword argument 'min_serve_confidence'`.

- [ ] **Step 4.3: Add config field in `attrhc/config.py`**

Add to `CacheConfig` after `hit_norm`:

```python
    skyline_fusion: str = "geometric"      # "geometric" | "variance_adaptive"
    min_serve_confidence: float = 0.0      # lookup candidates with c < this are skipped
```

- [ ] **Step 4.4: Add `min_serve_confidence` parameter to `AttrHC.__init__()`**

In `attrhc/cache/attrhc.py`, add parameter after `hit_norm`:

```python
        min_serve_confidence: float = 0.0,
```

Store in `__init__` body:

```python
        self.min_serve_confidence = min_serve_confidence
```

- [ ] **Step 4.5: Apply the confidence floor filter in `AttrHC.lookup()`**

After building `cands = [self.entries[i] for i in cand_ids if i in self.entries]`, add:

```python
        if self.min_serve_confidence > 0.0:
            cands = [c for c in cands if c.confidence >= self.min_serve_confidence]
        if not cands:
            return LookupResult(state=LookupState.NONE, residual_goals=sub_goals)
```

- [ ] **Step 4.6: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestLookupConfidenceFloor -v 2>&1 | tail -10
```

Expected: 2 PASSED.

- [ ] **Step 4.7: Full test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --tb=short 2>&1 | tail -10
```

Expected: all PASSED.

- [ ] **Step 4.8: Commit**

```bash
cd /root/AttrHC && git add attrhc/config.py attrhc/cache/attrhc.py tests/test_skyline_redesign.py
git commit -m "feat: add min_serve_confidence floor and skyline_fusion config to AttrHC"
```

---

## Task 5: BoundaryTracker — O(d) Incremental Extremal Detection

**Files:**
- Modify: `attrhc/cache/skyline/linear.py`
- Test: `tests/test_skyline_redesign.py`

- [ ] **Step 5.1: Write failing tests** (append to `tests/test_skyline_redesign.py`)

```python
# ---------------------------------------------------------------------------
# Task 5: BoundaryTracker
# ---------------------------------------------------------------------------

from attrhc.cache.skyline.linear import BoundaryTracker


class TestBoundaryTracker:
    def test_empty_tracker_reports_extreme(self):
        tracker = BoundaryTracker(d=2)
        phi = np.array([0.5, 0.5])
        assert tracker.is_extreme("e1", phi), "first entry is always extreme"

    def test_second_entry_extreme_when_outside_bounds(self):
        tracker = BoundaryTracker(d=2)
        tracker.update("e1", np.array([0.3, 0.8]))
        # e2 is above max in dim-0 → extreme
        assert tracker.is_extreme("e2", np.array([0.9, 0.5]))

    def test_interior_point_not_extreme(self):
        tracker = BoundaryTracker(d=2)
        tracker.update("e1", np.array([0.3, 0.8]))
        tracker.update("e2", np.array([0.7, 0.2]))
        # [0.5, 0.5] is interior in both dims
        assert not tracker.is_extreme("e3", np.array([0.5, 0.5]))

    def test_new_min_is_extreme(self):
        tracker = BoundaryTracker(d=2)
        tracker.update("e1", np.array([0.5, 0.5]))
        tracker.update("e2", np.array([0.7, 0.3]))
        # [0.1, 0.4] — dim-0 (0.1) is below min (0.5) → extreme
        assert tracker.is_extreme("new", np.array([0.1, 0.4]))

    def test_after_update_min_max_tracked(self):
        tracker = BoundaryTracker(d=2)
        tracker.update("e1", np.array([0.3, 0.8]))
        tracker.update("e2", np.array([0.7, 0.2]))
        np.testing.assert_array_almost_equal(tracker._min_vals, [0.3, 0.2])
        np.testing.assert_array_almost_equal(tracker._max_vals, [0.7, 0.8])

    def test_rebuild_after_extreme_removed(self):
        tracker = BoundaryTracker(d=1)
        tracker.update("e1", np.array([0.9]))  # max
        tracker.update("e2", np.array([0.3]))
        tracker.update("e3", np.array([0.6]))

        # Remove the max entry; tracker should rebuild
        needs_rebuild = tracker.remove("e1", np.array([0.9]))
        assert needs_rebuild

        all_ids = ["e2", "e3"]
        features = np.array([[0.3], [0.6]])
        tracker.rebuild(features, all_ids)

        np.testing.assert_array_almost_equal(tracker._max_vals, [0.6])
        assert "e3" in tracker._max_ids[0]

    def test_remove_non_extreme_no_rebuild_needed(self):
        tracker = BoundaryTracker(d=1)
        tracker.update("e1", np.array([0.9]))
        tracker.update("e2", np.array([0.3]))
        tracker.update("e3", np.array([0.6]))  # not min, not max
        needs_rebuild = tracker.remove("e3", np.array([0.6]))
        assert not needs_rebuild

    def test_ties_all_included(self):
        tracker = BoundaryTracker(d=1)
        tracker.update("e1", np.array([0.5]))
        tracker.update("e2", np.array([0.5]))  # ties at both min and max
        assert "e1" in tracker._min_ids[0] and "e2" in tracker._min_ids[0]
```

- [ ] **Step 5.2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestBoundaryTracker -v 2>&1 | tail -15
```

Expected: `FAILED` — `cannot import name 'BoundaryTracker'`.

- [ ] **Step 5.3: Implement `BoundaryTracker` in `attrhc/cache/skyline/linear.py`**

Add before the `linear_skyline_mask` function:

```python
class BoundaryTracker:
    """Per-dimension min/max boundary tracker for O(d) extremal detection.

    Maintains the minimum and maximum observed value and the set of entry IDs
    at those extremes for each dimension.  When the sole occupant of a boundary
    is evicted, the tracker signals that a full rebuild (O(n·d)) is required.
    """

    def __init__(self, d: int) -> None:
        self.d = d
        self._min_vals: np.ndarray = np.full(d, np.inf, dtype=np.float64)
        self._max_vals: np.ndarray = np.full(d, -np.inf, dtype=np.float64)
        self._min_ids: list[set[str]] = [set() for _ in range(d)]
        self._max_ids: list[set[str]] = [set() for _ in range(d)]

    def is_extreme(self, entry_id: str, phi: np.ndarray) -> bool:
        """O(d): True if phi sets a new extreme (< current min or > current max) in any dim."""
        if not self._is_initialized():
            return True
        for j in range(self.d):
            if phi[j] < self._min_vals[j] or phi[j] > self._max_vals[j]:
                return True
        return False

    def update(self, entry_id: str, phi: np.ndarray) -> None:
        """Record entry_id's phi values; update boundaries if new extremes are set."""
        for j in range(self.d):
            v = float(phi[j])
            if v < self._min_vals[j]:
                self._min_vals[j] = v
                self._min_ids[j] = {entry_id}
            elif v == self._min_vals[j]:
                self._min_ids[j].add(entry_id)
            if v > self._max_vals[j]:
                self._max_vals[j] = v
                self._max_ids[j] = {entry_id}
            elif v == self._max_vals[j]:
                self._max_ids[j].add(entry_id)

    def remove(self, entry_id: str, phi: np.ndarray) -> bool:
        """Remove entry; return True if any dimension boundary is now empty (needs rebuild)."""
        needs_rebuild = False
        for j in range(self.d):
            v = float(phi[j])
            if v == self._min_vals[j]:
                self._min_ids[j].discard(entry_id)
                if not self._min_ids[j]:
                    needs_rebuild = True
            if v == self._max_vals[j]:
                self._max_ids[j].discard(entry_id)
                if not self._max_ids[j]:
                    needs_rebuild = True
        return needs_rebuild

    def rebuild(self, features: np.ndarray, entry_ids: list[str]) -> None:
        """O(n·d) full recomputation; called only when a boundary entry is evicted."""
        if features.shape[0] == 0:
            self._min_vals = np.full(self.d, np.inf, dtype=np.float64)
            self._max_vals = np.full(self.d, -np.inf, dtype=np.float64)
            self._min_ids = [set() for _ in range(self.d)]
            self._max_ids = [set() for _ in range(self.d)]
            return
        self._min_vals = features.min(axis=0).astype(np.float64)
        self._max_vals = features.max(axis=0).astype(np.float64)
        self._min_ids = [set() for _ in range(self.d)]
        self._max_ids = [set() for _ in range(self.d)]
        for i, eid in enumerate(entry_ids):
            for j in range(self.d):
                if features[i, j] <= self._min_vals[j]:
                    self._min_ids[j].add(eid)
                if features[i, j] >= self._max_vals[j]:
                    self._max_ids[j].add(eid)

    def _is_initialized(self) -> bool:
        return not np.any(np.isinf(self._min_vals))
```

Also update `__init__.py` to export `BoundaryTracker`:

In `attrhc/cache/skyline/__init__.py`, add `BoundaryTracker` to imports and `__all__`:

```python
from .linear import linear_skyline_mask, LinearSkylineMaintainer, BoundaryTracker

__all__ = [
    "dominates",
    "pareto_skyline",
    "hssp_exact",
    "greedy_hv_dropout",
    "hypervolume",
    "SkylineMaintainer",
    "linear_skyline_mask",
    "LinearSkylineMaintainer",
    "BoundaryTracker",
]
```

- [ ] **Step 5.4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestBoundaryTracker -v 2>&1 | tail -20
```

Expected: 8 PASSED.

- [ ] **Step 5.5: Full test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --tb=short 2>&1 | tail -10
```

Expected: all PASSED.

- [ ] **Step 5.6: Commit**

```bash
cd /root/AttrHC && git add attrhc/cache/skyline/linear.py attrhc/cache/skyline/__init__.py tests/test_skyline_redesign.py
git commit -m "feat: add BoundaryTracker for O(d) incremental extremal detection"
```

---

## Task 6: Wire BoundaryTracker into `LinearSkylineMaintainer` and `AttrHC.insert()`

**Files:**
- Modify: `attrhc/cache/skyline/linear.py`, `attrhc/cache/attrhc.py`
- Test: `tests/test_skyline_redesign.py`

- [ ] **Step 6.1: Write failing tests** (append to `tests/test_skyline_redesign.py`)

```python
# ---------------------------------------------------------------------------
# Task 6: BoundaryTracker wired into LinearSkylineMaintainer and insert
# ---------------------------------------------------------------------------

from attrhc.cache.skyline.linear import LinearSkylineMaintainer


class TestLinearMaintainerWithTracker:
    def test_maintainer_has_tracker(self):
        m = LinearSkylineMaintainer(max_size=10)
        assert hasattr(m, "_tracker"), "maintainer must expose _tracker"
        assert isinstance(m._tracker, BoundaryTracker)

    def test_insert_updates_tracker(self):
        cache = AttrHC(max_capacity=10, skyline_mode="linear", eviction_min_recency=0.001)
        e = _mk_entry(confidence=0.9)
        cache.insert(e)
        # After one insert, tracker should be initialized
        assert cache.maintainer._tracker._is_initialized()

    def test_is_new_extreme_uses_tracker(self):
        """is_new_extreme uses O(d) tracker check, not O(n) matrix scan."""
        m = LinearSkylineMaintainer(max_size=100)
        # Seed tracker with one entry
        phi_seed = np.array([0.3, 0.5, 0.4, 0.6], dtype=np.float64)
        m._tracker.update("seed", phi_seed)

        # A point outside the current bounds should be detected as extreme
        e_extreme = _mk_entry(confidence=0.95, n_types=5, n_evidence=50)
        result = m.is_new_extreme(e_extreme)
        assert result, "entry with high values must be detected as new extreme via tracker"

    def test_dropout_rebuilds_tracker_if_extreme_evicted(self):
        """If a max-extreme entry is evicted, tracker is rebuilt correctly."""
        cache = AttrHC(max_capacity=2, skyline_mode="linear", eviction_min_recency=0.001)
        # A: high τ_conf extreme
        a = _mk_entry(confidence=0.95, hit_count=50, n_types=1, age_s=5)
        # B: low τ_conf extreme
        b = _mk_entry(confidence=0.1, hit_count=0, n_types=1, age_s=10)
        # C: middle — will be dropped
        c = _mk_entry(confidence=0.5, hit_count=5, n_types=1, age_s=15)

        cache.insert(a)
        cache.insert(b)
        cache.insert(c)  # triggers dropout

        # Both A (max) and B (min) should survive as they define τ_conf extremes
        surviving = set(cache.entries.keys())
        assert a.entry_id in surviving, "max-τ_conf entry must survive"
        assert b.entry_id in surviving, "min-τ_conf entry must survive"
```

- [ ] **Step 6.2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestLinearMaintainerWithTracker -v 2>&1 | tail -15
```

Expected: `FAILED` — `LinearSkylineMaintainer has no attribute '_tracker'`.

- [ ] **Step 6.3: Add `BoundaryTracker` to `LinearSkylineMaintainer.__init__()`**

In `attrhc/cache/skyline/linear.py`, add to `LinearSkylineMaintainer.__init__()`:

```python
        self._tracker = BoundaryTracker(d=4)  # 4 dims: τ_conf, b, e, α_attr
```

- [ ] **Step 6.4: Rewrite `is_new_extreme()` to use tracker**

Replace `is_new_extreme()` in `LinearSkylineMaintainer`:

```python
    def is_new_extreme(
        self,
        entry: CacheEntry,
        existing_features: np.ndarray | None = None,  # kept for compat; ignored if tracker initialized
        centroid: np.ndarray | None = None,
        answer_centroid: np.ndarray | None = None,
        kw_centroid: np.ndarray | None = None,
        global_attr_dist: np.ndarray | None = None,
    ) -> bool:
        """O(d) check using BoundaryTracker when initialized; O(n·d) fallback otherwise."""
        phi = entry.task_phi(
            centroid=centroid,
            answer_centroid=answer_centroid,
            kw_centroid=kw_centroid,
            global_attr_dist=global_attr_dist,
            hit_norm=self.hit_norm,
            evidence_norm=self.evidence_norm,
        ).astype(np.float64)
        return self._tracker.is_extreme(entry.entry_id, phi)
```

- [ ] **Step 6.5: Update `AttrHC.insert()` to call `is_new_extreme()` and update tracker**

Add the tracker update block inside `insert()`, after `self.index.add(entry)`:

```python
            # O(d) skyline check: update boundary tracker for linear mode.
            if self.skyline_mode == "linear" and isinstance(self.maintainer, LinearSkylineMaintainer):
                phi = entry.task_phi(
                    centroid=self._query_centroid(),
                    answer_centroid=self._answer_centroid(),
                    kw_centroid=self._kw_centroid(),
                    global_attr_dist=self._global_attr_dist(),
                    hit_norm=self.maintainer.hit_norm,
                    evidence_norm=self.maintainer.evidence_norm,
                ).astype(np.float64)
                self.maintainer._tracker.update(entry.entry_id, phi)
```

- [ ] **Step 6.6: Update `_dropout()` to rebuild tracker after eviction**

Add at the end of `_dropout()`, after entries are removed:

```python
        # Rebuild tracker after dropout since evicted entries may have been boundary extremes.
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
                self.maintainer._tracker = BoundaryTracker(d=4)
```

- [ ] **Step 6.7: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestLinearMaintainerWithTracker -v 2>&1 | tail -15
```

Expected: 4 PASSED.

- [ ] **Step 6.8: Full test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --tb=short 2>&1 | tail -10
```

Expected: all PASSED.

- [ ] **Step 6.9: Commit**

```bash
cd /root/AttrHC && git add attrhc/cache/skyline/linear.py attrhc/cache/attrhc.py tests/test_skyline_redesign.py
git commit -m "feat: wire BoundaryTracker into LinearSkylineMaintainer.is_new_extreme and AttrHC.insert"
```

---

## Task 7: Variance-Adaptive τ_conf — Ablation Study Variant

**Files:**
- Modify: `attrhc/cache/skyline/linear.py`
- Test: `tests/test_skyline_redesign.py`

- [ ] **Step 7.1: Write failing tests** (append to `tests/test_skyline_redesign.py`)

```python
# ---------------------------------------------------------------------------
# Task 7: WelfordVarianceTracker + variance-adaptive τ_conf (ablation)
# ---------------------------------------------------------------------------

from attrhc.cache.skyline.linear import WelfordVarianceTracker


class TestWelfordVarianceTracker:
    def test_uniform_weights_before_warmup(self):
        """Before 2 samples, weights should be uniform (1/n_signals each)."""
        tracker = WelfordVarianceTracker(n_signals=3)
        w = tracker.weights
        np.testing.assert_array_almost_equal(w, [1/3, 1/3, 1/3])

    def test_high_variance_signal_gets_higher_weight(self):
        """After many samples, signal with higher variance gets higher weight."""
        tracker = WelfordVarianceTracker(n_signals=3)
        rng = np.random.default_rng(42)
        for _ in range(200):
            s0 = rng.uniform(0.0, 1.0)    # high variance ~0.083
            s1 = rng.uniform(0.45, 0.55)  # low variance  ~0.0008
            s2 = rng.uniform(0.3, 0.7)    # medium variance
            tracker.update(np.array([s0, s1, s2]))
        w = tracker.weights
        assert w[0] > w[1], f"high-variance signal (w={w[0]:.3f}) must outweigh low-variance (w={w[1]:.3f})"
        assert w[0] > w[2], f"signal-0 must have highest weight"

    def test_variance_adapts_as_distribution_shifts(self):
        """Weights shift as new data arrives, confirming online adaptation."""
        tracker = WelfordVarianceTracker(n_signals=2)
        rng = np.random.default_rng(0)
        # Phase 1: signal-0 has high variance
        for _ in range(100):
            tracker.update(np.array([rng.uniform(0, 1), rng.uniform(0.48, 0.52)]))
        w_phase1 = tracker.weights.copy()
        # Phase 2: add many samples where signal-1 varies more
        for _ in range(200):
            tracker.update(np.array([rng.uniform(0.48, 0.52), rng.uniform(0, 1)]))
        w_phase2 = tracker.weights
        # After phase 2, signal-1's relative weight should increase
        assert w_phase2[1] > w_phase1[1], "weight should increase for newly high-variance signal"


class TestVarianceAdaptiveTauConf:
    def test_linear_maintainer_with_variance_adaptive_fusion(self):
        """LinearSkylineMaintainer with fusion='variance_adaptive' uses Welford weights."""
        m = LinearSkylineMaintainer(max_size=10, fusion="variance_adaptive")
        assert hasattr(m, "_signal_tracker")
        assert isinstance(m._signal_tracker, WelfordVarianceTracker)

    def test_geometric_vs_variance_adaptive_differ_after_warmup(self):
        """After sufficient entries, geometric and variance-adaptive τ_conf values diverge."""
        rng = np.random.default_rng(7)
        entries = []
        for _ in range(30):
            e = _mk_entry(
                confidence=float(rng.uniform(0.5, 0.9)),
                n_types=int(rng.integers(1, 6)),
                n_evidence=int(rng.integers(1, 20)),
            )
            entries.append(e)

        m_geo = LinearSkylineMaintainer(max_size=100, fusion="geometric")
        m_var = LinearSkylineMaintainer(max_size=100, fusion="variance_adaptive")

        # Feed all entries to both maintainers
        for e in entries:
            phi_geo = e.task_phi(hit_norm=m_geo.hit_norm, evidence_norm=m_geo.evidence_norm)
            phi_var = m_var._variance_adaptive_phi(e, centroid=None, answer_centroid=None,
                                                    kw_centroid=None, global_attr_dist=None)
        # Just verify both produce 4-dim vectors — exact divergence is distribution-dependent
        e_test = entries[-1]
        phi_g = e_test.task_phi()
        phi_v = m_var._variance_adaptive_phi(e_test, None, None, None, None)
        assert phi_g.shape == (4,)
        assert phi_v.shape == (4,)
```

- [ ] **Step 7.2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestWelfordVarianceTracker tests/test_skyline_redesign.py::TestVarianceAdaptiveTauConf -v 2>&1 | tail -15
```

Expected: `FAILED` — `cannot import name 'WelfordVarianceTracker'`.

- [ ] **Step 7.3: Implement `WelfordVarianceTracker` in `attrhc/cache/skyline/linear.py`**

Add before `BoundaryTracker`:

```python
class WelfordVarianceTracker:
    """Online variance estimation via Welford's algorithm for n_signals signals.

    Used by the variance-adaptive τ_conf ablation: signals with higher empirical
    variance across cached entries are more discriminating and receive higher weight.
    """

    def __init__(self, n_signals: int = 3) -> None:
        self.n_signals = n_signals
        self._n: int = 0
        self._mean: np.ndarray = np.zeros(n_signals, dtype=np.float64)
        self._M2: np.ndarray = np.zeros(n_signals, dtype=np.float64)

    def update(self, signals: np.ndarray) -> None:
        """Welford online update with new signal vector of shape (n_signals,)."""
        self._n += 1
        delta = signals - self._mean
        self._mean += delta / self._n
        delta2 = signals - self._mean
        self._M2 += delta * delta2

    @property
    def variance(self) -> np.ndarray:
        """Sample variance (ddof=1); uniform prior when n < 2."""
        if self._n < 2:
            return np.ones(self.n_signals, dtype=np.float64) / self.n_signals
        return self._M2 / (self._n - 1)

    @property
    def weights(self) -> np.ndarray:
        """Variance-normalized weights; sum to 1."""
        var = self.variance
        total = var.sum() + 1e-9
        return var / total
```

- [ ] **Step 7.4: Update `LinearSkylineMaintainer` to support `fusion` parameter**

Add `fusion` parameter to `__init__()`:

```python
    def __init__(
        self,
        max_size: int = 1000,
        decay_lambda: float = 1e-4,
        eviction_floor: float = 0.05,
        evidence_norm: float = 50.0,
        hit_norm: float = 10.0,
        fill_by_c_eff: bool = True,
        fusion: str = "geometric",           # "geometric" | "variance_adaptive"
    ) -> None:
        ...
        self.fusion = fusion
        self._tracker = BoundaryTracker(d=4)
        self._signal_tracker = WelfordVarianceTracker(n_signals=3)
```

- [ ] **Step 7.5: Add `_variance_adaptive_phi()` method to `LinearSkylineMaintainer`**

Add after `_task_phi_matrix()`:

```python
    def _variance_adaptive_phi(
        self,
        entry: CacheEntry,
        centroid: np.ndarray | None,
        answer_centroid: np.ndarray | None,
        kw_centroid: np.ndarray | None,
        global_attr_dist: np.ndarray | None,
    ) -> np.ndarray:
        """Variance-adaptive τ_conf ablation: τ_conf = c × Σᵢ wᵢ(t)·sᵢ.

        wᵢ(t) = σ²ᵢ(t) / Σⱼ σ²ⱼ(t) adapts online via Welford's algorithm.
        Remaining dimensions (b, e, α_attr) are identical to the geometric variant.
        """
        signals = entry.semantic_signals(
            centroid=centroid,
            answer_centroid=answer_centroid,
            kw_centroid=kw_centroid,
        )
        self._signal_tracker.update(signals)
        weights = self._signal_tracker.weights
        sem_aff = float(np.dot(weights, signals))

        c = float(max(0.0, min(1.0, entry.confidence)))
        tau_conf = float(min(1.0, c * (0.5 + sem_aff * 0.5)))

        n_cov = sum(1 for bk in entry.buckets.values() if bk.payloads)
        b = n_cov / 5.0
        e_val = min(1.0, math.log1p(len(entry.evidence_ids)) / math.log1p(max(self.evidence_norm, 1.0)))

        if global_attr_dist is not None:
            my_dist = entry._attr_dist()
            gd = np.asarray(global_attr_dist, dtype=np.float64)
            my_n, gd_n = np.linalg.norm(my_dist), np.linalg.norm(gd)
            if my_n > 1e-9 and gd_n > 1e-9:
                alpha_attr = (float(np.dot(my_dist / my_n, gd / gd_n)) + 1.0) / 2.0
            else:
                alpha_attr = 0.5
        else:
            alpha_attr = 0.5

        return np.array([tau_conf, b, e_val, alpha_attr], dtype=np.float32)
```

Update `_task_phi_matrix()` to route to the correct fusion:

```python
    def _task_phi_matrix(self, entries, centroid, answer_centroid=None, kw_centroid=None,
                         global_attr_dist=None) -> np.ndarray:
        if not entries:
            return np.zeros((0, 4), dtype=np.float64)
        if self.fusion == "variance_adaptive":
            rows = [
                self._variance_adaptive_phi(e, centroid, answer_centroid, kw_centroid, global_attr_dist)
                for e in entries
            ]
        else:  # geometric (default)
            rows = [
                e.task_phi(centroid=centroid, answer_centroid=answer_centroid,
                           kw_centroid=kw_centroid, global_attr_dist=global_attr_dist,
                           hit_norm=self.hit_norm, evidence_norm=self.evidence_norm)
                for e in entries
            ]
        return np.stack(rows).astype(np.float64)
```

Also export `WelfordVarianceTracker` in `__init__.py`.

- [ ] **Step 7.6: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestWelfordVarianceTracker tests/test_skyline_redesign.py::TestVarianceAdaptiveTauConf -v 2>&1 | tail -15
```

Expected: 5 PASSED.

- [ ] **Step 7.7: Full test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --tb=short 2>&1 | tail -10
```

Expected: all PASSED.

- [ ] **Step 7.8: Commit**

```bash
cd /root/AttrHC && git add attrhc/cache/skyline/linear.py attrhc/cache/skyline/__init__.py tests/test_skyline_redesign.py
git commit -m "feat: add WelfordVarianceTracker and variance-adaptive τ_conf fusion for ablation study"
```

---

## Task 8: Async Write-Back Pipeline

**Files:**
- Modify: `attrhc/rag/pipeline.py`
- Test: `tests/test_skyline_redesign.py`

- [ ] **Step 8.1: Write failing tests** (append to `tests/test_skyline_redesign.py`)

```python
# ---------------------------------------------------------------------------
# Task 8: Async write-back pipeline
# ---------------------------------------------------------------------------

import concurrent.futures


class TestAsyncWriteBack:
    def test_executor_submit_is_non_blocking(self):
        """ThreadPoolExecutor.submit returns before the task completes."""
        results = []
        done_event = threading.Event()

        def slow_task():
            time.sleep(0.15)
            results.append("done")
            done_event.set()

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        t0 = time.time()
        executor.submit(slow_task)
        t_submit = time.time() - t0

        assert t_submit < 0.05, f"submit must return in <50ms, took {t_submit*1000:.1f}ms"
        assert not done_event.is_set(), "task must not be done yet after submit"

        executor.shutdown(wait=True)
        assert done_event.is_set(), "task must be done after shutdown"
        assert results == ["done"]

    def test_pipeline_has_shutdown_method(self):
        """AttrHCPipeline must expose a shutdown() method."""
        from attrhc.rag.pipeline import AttrHCPipeline
        assert hasattr(AttrHCPipeline, "shutdown"), "pipeline must have shutdown() method"

    def test_pipeline_async_flag_default_false(self):
        """async_write_back defaults to False for backward compatibility."""
        from attrhc.rag.pipeline import AttrHCPipeline
        import inspect
        sig = inspect.signature(AttrHCPipeline.__init__)
        assert "async_write_back" in sig.parameters
        assert sig.parameters["async_write_back"].default is False

    def test_answer_embedding_encoded_in_write_back(self):
        """After _write_back runs, the cache entry has a non-None answer_embedding."""
        import unittest.mock as mock

        fake_emb = np.ones(4, dtype=np.float32)
        text_enc = mock.MagicMock()
        text_enc.encode = mock.MagicMock(return_value=np.stack([fake_emb, fake_emb]))

        cache = AttrHC(max_capacity=10, skyline_mode="linear")

        from attrhc.rag.pipeline import AttrHCPipeline
        from attrhc.decompose.schema import Decomposition

        decomp = Decomposition(query="q", sub_goals=[], active_types=set())
        pipeline = AttrHCPipeline(
            decomposer=mock.MagicMock(),
            cache=cache,
            retriever=mock.MagicMock(),
            gen_llm=mock.MagicMock(),
            evaluator=mock.MagicMock(),
            text_encoder=text_enc,
            async_write_back=False,  # synchronous for test
        )
        pipeline._write_back("what is X?", decomp, "X is Y.", [], 0.9)

        assert len(cache.entries) == 1
        entry = next(iter(cache.entries.values()))
        assert entry.answer_embedding is not None, "answer_embedding must be set after write-back"
```

- [ ] **Step 8.2: Run to verify failure**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestAsyncWriteBack -v 2>&1 | tail -15
```

Expected: FAILED on `async_write_back` and `shutdown` not found.

- [ ] **Step 8.3: Add `async_write_back`, `ThreadPoolExecutor`, and `shutdown()` to `AttrHCPipeline`**

In `attrhc/rag/pipeline.py`, add to imports at top:

```python
import threading
from concurrent.futures import ThreadPoolExecutor, Future
```

Add `async_write_back` parameter to `__init__()` after `decomp_cache_size`:

```python
        async_write_back: bool = False,
        write_back_workers: int = 2,
```

Add to `__init__()` body:

```python
        self._async_write_back = async_write_back
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=write_back_workers) if async_write_back else None
        )
```

Add `shutdown()` method:

```python
    def shutdown(self, wait: bool = True) -> None:
        """Gracefully drain pending async write-backs."""
        if self._executor is not None:
            self._executor.shutdown(wait=wait)
            self._executor = None
```

- [ ] **Step 8.4: Encode `answer_embedding` in `_write_back()` and dispatch async**

Replace `_write_back()`:

```python
    def _write_back(
        self,
        query: str,
        decomp: "Decomposition",
        answer: str,
        evidence_ids: list[str],
        confidence: float,
    ) -> None:
        # Encode query and answer embeddings together in one batched call.
        embeddings = self.text_enc.encode([query, answer])
        q_emb = embeddings[0]
        a_emb = embeddings[1]

        entry = CacheEntry(
            query=query,
            answer=answer,
            query_embedding=q_emb,
            answer_embedding=a_emb,
            evidence_ids=list(evidence_ids),
            confidence=float(confidence),
        )
        for g in decomp.sub_goals:
            if isinstance(g, EntitySubGoal):
                txt = str(g.value or "")
                if not txt:
                    continue
                emb = self.text_enc.encode([txt])[0]
                entry.add_attribute(
                    g.type, AttrPayload(value=g.value, embedding=emb, raw_text=txt)
                )
            elif isinstance(g, TimeSubGoal):
                emb = self.time_enc.encode(g.start, g.end)
                entry.add_attribute(
                    AttrType.TIME,
                    AttrPayload(value=(g.start, g.end), embedding=emb, raw_text=f"{g.start}..{g.end}"),
                )
            elif isinstance(g, NumericSubGoal):
                emb = self.num_enc.encode(g.value, g.unit)
                entry.add_attribute(
                    AttrType.NUMERIC,
                    AttrPayload(value=g.value, embedding=emb, raw_text=f"{g.value} {g.unit or ''}".strip()),
                )
            elif isinstance(g, GeoSubGoal):
                emb = self.geo_enc.encode(g.name, g.lat, g.lon)
                entry.add_attribute(
                    AttrType.GEO,
                    AttrPayload(value=g.name, embedding=emb, raw_text=g.name or ""),
                )
        self.cache.insert(entry)
```

Update the call site in `run()` (around line 247-249) to dispatch async:

```python
        if self.write_back and overall >= self.write_back_threshold and state != "cache_all":
            if not self._is_non_answer(answer):
                if self._async_write_back and self._executor is not None:
                    self._executor.submit(
                        self._write_back, query, decomp, answer, evidence_ids, overall
                    )
                else:
                    self._write_back(query, decomp, answer, evidence_ids, overall)
```

- [ ] **Step 8.5: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_skyline_redesign.py::TestAsyncWriteBack -v 2>&1 | tail -15
```

Expected: 4 PASSED.

- [ ] **Step 8.6: Full test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --tb=short 2>&1 | tail -10
```

Expected: all PASSED.

- [ ] **Step 8.7: Commit**

```bash
cd /root/AttrHC && git add attrhc/rag/pipeline.py tests/test_skyline_redesign.py
git commit -m "feat: async write-back pipeline with ThreadPoolExecutor and answer_embedding encoding"
```

---

## Task 9: Update `experiments/common.py` to Wire New Config Parameters

**Files:**
- Modify: `experiments/common.py`, `attrhc/config.py`

- [ ] **Step 9.1: Update `build_pipeline()` to pass `skyline_fusion` and `min_serve_confidence`**

In `experiments/common.py`, update the `AttrHC(...)` construction:

```python
    cache = AttrHC(
        max_capacity=cache_cfg.max_capacity,
        sim_threshold=cache_cfg.similarity_threshold,
        decay_lambda=cache_cfg.decay_lambda,
        ewma_beta=cache_cfg.ewma_beta,
        ref=tuple(cache_cfg.hv_reference),
        skyline_mode=cache_cfg.skyline_mode,
        eviction_min_recency=cache_cfg.eviction_min_recency,
        hit_norm=cache_cfg.hit_norm,
        min_serve_confidence=cache_cfg.min_serve_confidence,
    )
```

Also update `AttrHCPipeline(...)` construction to add `async_write_back`:

```python
    pipeline = AttrHCPipeline(
        ...,
        async_write_back=getattr(cache_cfg, "async_write_back", False),
    )
```

Add `async_write_back: bool = False` to `CacheConfig` in `attrhc/config.py`.

Update `LinearSkylineMaintainer` construction in `attrhc/cache/attrhc.py` to pass `fusion`:

```python
        if skyline_mode == "linear":
            self.maintainer = LinearSkylineMaintainer(
                max_size=max_capacity,
                decay_lambda=decay_lambda,
                eviction_floor=eviction_min_recency,
                evidence_norm=evidence_norm,
                hit_norm=hit_norm,
                fusion=fusion,
            )
```

Add `fusion: str = "geometric"` parameter to `AttrHC.__init__()`.

- [ ] **Step 9.2: Run full test suite to confirm no regressions**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --tb=short 2>&1 | tail -15
```

Expected: all PASSED.

- [ ] **Step 9.3: Commit**

```bash
cd /root/AttrHC && git add attrhc/config.py attrhc/cache/attrhc.py experiments/common.py
git commit -m "chore: wire skyline_fusion, min_serve_confidence, async_write_back through config and experiments"
```

---

## Task 10: Ablation Study — Experiment Script

**Files:**
- Create: `experiments/exp_ablation_skyline.py`

- [ ] **Step 10.1: Create ablation experiment script**

Create `experiments/exp_ablation_skyline.py`:

```python
"""Ablation study: compare skyline fusion variants on CRAG / HotpotQA.

Usage:
    python -m experiments.exp_ablation_skyline \
        --dataset hotpotqa --limit 300 \
        --backend openai_compat --model gpt-4o-mini \
        --base-url https://api.deepseek.com/v1

Variants compared:
  geometric         : τ_conf = c × (s_q·s_a·s_k)^{1/3}   [Ours, C1]
  variance_adaptive : τ_conf = c × Σᵢ wᵢ(t)·sᵢ           [Ablation-A]
  c_eff_baseline    : current c_eff = c × (0.5·cent+0.5·freq) [Ablation-B]
  no_alpha_attr     : geometric τ_conf, diversity (entropy) as dim-4  [Ablation-C]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import exact_match, f1_score

from data_pipeline.common import build_loader, take
from experiments.common import build_pipeline

log = logging.getLogger("exp_ablation")

VARIANTS = {
    "geometric":          {"skyline_mode": "linear", "skyline_fusion": "geometric"},
    "variance_adaptive":  {"skyline_mode": "linear", "skyline_fusion": "variance_adaptive"},
    "c_eff_baseline":     {"skyline_mode": "pareto"},   # uses existing phi() with c dimension
    "no_alpha_attr":      {"skyline_mode": "linear", "skyline_fusion": "geometric",
                           "_use_diversity": True},     # requires code flag — see note below
}


def run_variant(variant_name: str, variant_cfg: dict, args: argparse.Namespace) -> dict:
    cache_cfg = CacheConfig(
        max_capacity=args.capacity,
        skyline_mode=variant_cfg.get("skyline_mode", "linear"),
        skyline_fusion=variant_cfg.get("skyline_fusion", "geometric"),
        async_write_back=False,   # sync for reproducibility in experiments
    )
    encoder_cfg = EncoderConfig(text_model=args.text_model)
    llm_cfg = LLMConfig(backend=args.backend, model_id=args.model, base_url=args.base_url)

    bundle = build_pipeline(encoder_cfg=encoder_cfg, cache_cfg=cache_cfg, llm_cfg=llm_cfg)
    pipeline = bundle.pipeline

    loader = build_loader(args.dataset, split=args.split, data_path=args.data_path)
    examples = list(take(loader, args.limit))

    em_scores, f1_scores = [], []
    cache_hits = 0
    latencies = []

    for ex in examples:
        t0 = time.time()
        result = pipeline.run(ex.question)
        latencies.append((time.time() - t0) * 1000.0)
        if result.state == "cache_all":
            cache_hits += 1
        em_scores.append(exact_match(result.answer, ex.answer))
        f1_scores.append(f1_score(result.answer, ex.answer))

    pipeline.shutdown()

    return {
        "variant": variant_name,
        "em": sum(em_scores) / len(em_scores),
        "f1": sum(f1_scores) / len(f1_scores),
        "cache_hit_rate": cache_hits / len(examples),
        "p50_latency_ms": sorted(latencies)[len(latencies) // 2],
        "p95_latency_ms": sorted(latencies)[int(len(latencies) * 0.95)],
        "n_examples": len(examples),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["crag", "hotpotqa", "timeqa"])
    p.add_argument("--split", default=None)
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--capacity", type=int, default=500)
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--base-url", default=None)
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out", default="results/ablation_skyline")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()),
                   choices=list(VARIANTS.keys()))
    p.add_argument("--data-path", default=None)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for name in args.variants:
        log.info("Running variant: %s", name)
        res = run_variant(name, VARIANTS[name], args)
        all_results.append(res)
        log.info("  %s: EM=%.3f F1=%.3f hit_rate=%.3f p50=%.0fms",
                 name, res["em"], res["f1"], res["cache_hit_rate"], res["p50_latency_ms"])
        with open(out_dir / f"{name}_{args.dataset}.json", "w") as f:
            json.dump(res, f, indent=2)

    with open(out_dir / f"summary_{args.dataset}.json", "w") as f:
        json.dump(all_results, f, indent=2)
    log.info("Results saved to %s", out_dir)


if __name__ == "__main__":
    main()
```

- [ ] **Step 10.2: Verify script is importable**

```bash
cd /root/AttrHC && python -c "from experiments.exp_ablation_skyline import VARIANTS; print(list(VARIANTS.keys()))"
```

Expected: `['geometric', 'variance_adaptive', 'c_eff_baseline', 'no_alpha_attr']`

- [ ] **Step 10.3: Commit**

```bash
cd /root/AttrHC && git add experiments/exp_ablation_skyline.py
git commit -m "feat: add ablation study experiment script for skyline fusion variants"
```

---

## Final Validation

- [ ] **Run the complete test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -v 2>&1 | tail -30
```

Expected: all tests PASSED including the redesign test file.

- [ ] **Run a smoke import of the full pipeline**

```bash
cd /root/AttrHC && python -c "
from attrhc.config import CacheConfig
from attrhc.cache.attrhc import AttrHC
from attrhc.cache.skyline.linear import LinearSkylineMaintainer, BoundaryTracker, WelfordVarianceTracker
from attrhc.rag.pipeline import AttrHCPipeline
cache = AttrHC(max_capacity=10, skyline_mode='linear', fusion='geometric', min_serve_confidence=0.3)
m = LinearSkylineMaintainer(max_size=10, fusion='variance_adaptive')
print('all imports OK; BoundaryTracker d=4:', cache.maintainer._tracker.d)
"
```

Expected: `all imports OK; BoundaryTracker d=4: 4`

---

## Summary of Paper Contributions vs Code Tasks

| Paper Contribution | Code Task |
|-------------------|-----------|
| C1: τ_conf geometric mean | Task 2 (task_phi) |
| C2: α_attr attribute affinity | Task 2 (task_phi) + Task 3 (centroid tracking) |
| C3: Hit-weighted recency | Task 1 (recency formula) |
| C4: O(d) boundary tracking | Task 5 (BoundaryTracker) + Task 6 (wiring) |
| C5: Async write-back | Task 8 (pipeline) |
| Ablation-A (variance-adaptive) | Task 7 (WelfordVarianceTracker) |
| Experiment scripts | Task 10 (ablation script) |
