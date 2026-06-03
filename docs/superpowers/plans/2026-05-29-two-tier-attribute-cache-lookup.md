# Two-Tier Attribute Cache Lookup: Hard Gate + Soft Match

**Date:** 2026-05-29  
**Status:** Design / Not yet implemented  
**Supersedes:** `lookup_three_signal()` soft-threshold-only approach

---

## 1. Problem: The Accuracy-Efficiency Tradeoff Is Not Solved

### What GPTCache does (and why it fails)

```
score = cosine(q_emb, cached_q_emb)
if score >= threshold → return cached answer
```

One continuous signal, one threshold. The tradeoff is **hard and symmetric**:
- Low threshold → high hit rate, high false-positive rate (wrong entity served)
- High threshold → zero FP, near-zero hit rate (our experiment: GPTCache hit=0.000)

Root cause: embedding space does not separate same-predicate / different-entity queries.
"What year was Apple founded?" and "What year was Microsoft founded?" have high cosine similarity,
but completely different answers.

### What current AttrHC `lookup_three_signal()` does

```
score = 0.70×ω + 0.15×φ_attr + 0.15×φ_pres
if score >= 0.87 → return cached answer
```

This shifts the Pareto frontier (φ_pres guards against entity mismatch), but **the
architecture is still: continuous multi-dim score + single soft threshold**. The
tradeoff shape is improved, not eliminated. Specifically:

- `φ_attr` checks only whether the cached entry *has* an attribute bucket of the right type —
  not whether the stored value matches the new query's value.
- `φ_pres` uses key-term string containment as a proxy for value matching — imprecise
  (case sensitivity, partial names, aliases).

---

## 2. Proposed Solution: Two-Tier Lookup

Decouple the two concerns with two independent stages:

```
Tier 1 (HARD GATE)  — attribute value filter
    EntitySubGoal.value     → exact normalized string match
    TimeSubGoal             → interval overlap (Jaccard ≥ τ_time)
    NumericSubGoal.value    → proximity ≥ τ_num  (already in _covers_subgoal)
    GeoSubGoal.name         → exact normalized string match
    SemanticSubGoal         → pass-through (no hard attribute value)

    Result: candidate set C ⊆ entries  (only entries that attribute-match ALL sub-goals)
    If C is empty → LookupState.NONE immediately (no soft match attempted)

Tier 2 (SOFT MATCH) — semantic similarity within C
    ω = plateau_cosine(q_emb, c.query_embedding)  for c in C
    if max(ω) >= ω_threshold → LookupState.ALL (return best c)
    else → LookupState.NONE
```

### Why this decouples the tradeoff

- **Accuracy** is owned entirely by Tier 1. If the entity doesn't match, the entry
  never reaches Tier 2. No threshold tuning can accidentally serve a wrong-entity answer.
- **Efficiency** (hit rate) is governed by Tier 2 (ω_threshold) acting only within the
  attribute-filtered pool. Lowering ω_threshold no longer increases FP rate — the hard
  gate already eliminated cross-entity confusion.
- The two thresholds are now **independently tunable** without coupling.

---

## 3. Design Details

### 3.1 Tier 1: Attribute Hard Gate

Reuse the existing `_covers_subgoal(entry, sub_goal, emb)` method but call it as a
**mandatory filter** rather than a coverage scorer:

```python
def _passes_hard_gate(entry: CacheEntry, sub_goals: list[SubGoal]) -> bool:
    """Return True iff entry attribute-matches EVERY typed sub-goal."""
    for g in sub_goals:
        if isinstance(g, SemanticSubGoal):
            continue   # no hard constraint on semantic goals
        if not _covers_subgoal(entry, g, emb=None):
            return False
    return True
```

Entity matching inside `_covers_subgoal` (current):
```python
# EntitySubGoal: cosine(entity_emb, cached_entity_emb) >= theta_tau
```
This must be **tightened to exact normalized match** for the hard gate to work:
```python
# EntitySubGoal hard gate: normalize(g.value) == normalize(stored_entity_value)
# Normalization: lowercase, strip punctuation, canonical whitespace
# Fallback to embedding cosine only when stored value is missing (legacy entries)
```

Time and Numeric use the existing `_covers_subgoal` interval/proximity logic — these
already provide a meaningful hard gate (non-overlapping intervals = automatic miss).

### 3.2 Tier 2: Semantic Soft Match

Within the surviving candidates C, rank by plateau-binned cosine and apply a **lower**
threshold than the current all-in-one threshold (0.87):

```python
ω_threshold = 0.70  # can be lower because FP is already blocked by Tier 1
```

This is the key efficiency gain: relaxing ω_threshold within the attribute-filtered pool
should meaningfully increase hit rate without increasing FP.

### 3.3 New method signature

```python
def lookup_two_tier(
    self,
    sub_goals: list[SubGoal],
    query_emb: np.ndarray,
    *,
    omega_threshold: float = 0.70,
) -> LookupResult:
    """Two-tier cache lookup: attribute hard gate then cosine soft match.

    Tier 1: entry passes iff it attribute-matches every typed sub-goal.
    Tier 2: among passing entries, return best by plateau-binned cosine
            if cosine >= omega_threshold.
    """
```

The `w_omega`, `w_attr`, `w_pres` weights from `lookup_three_signal` are no longer
needed — the two tiers replace the weighted combination.

### 3.4 Entity normalization helper

```python
def _normalize_entity(value: str) -> str:
    """Canonical form for exact entity matching."""
    import re
    return re.sub(r"[^\w\s]", "", value.lower()).strip()
```

Applied both at insert time (stored in `AttrPayload.raw_text` normalized) and at lookup
time (on `EntitySubGoal.value`).

---

## 4. Changes to Existing Code

### 4.1 `attrhc/cache/attrhc.py`

| Change | Detail |
|--------|--------|
| Add `lookup_two_tier()` | New method implementing two-tier logic |
| Modify `_covers_subgoal()` for EntitySubGoal | Add exact normalized match path; fall back to cosine when no stored value |
| Add `_normalize_entity()` | Static/module-level helper |
| `insert()` | Normalize entity value before storing in `AttrPayload.raw_text` |

### 4.2 `attrhc/rag/pipeline.py` (`_run_skyline`)

Replace `lookup_three_signal()` call with `lookup_two_tier()`:
```python
# Before
lookup = self.cache.lookup_three_signal(
    list(decomp.sub_goals), query_emb,
    hit_threshold=self.hit_threshold,
)
# After
lookup = self.cache.lookup_two_tier(
    list(decomp.sub_goals), query_emb,
    omega_threshold=self.omega_threshold,  # new param, default 0.70
)
```

Add `omega_threshold: float = 0.70` to `__init__` and remove `hit_threshold`
(or keep both for ablation).

### 4.3 `experiments/exp_cache_modes.py`

Add `skyline_two_tier` config alongside `skyline_new` for ablation:
```python
dict(name="skyline_two_tier", cache_mode=CacheMode.ENABLED, use_skyline_retrieval=True,
     write_back=True, use_two_tier_lookup=True, omega_threshold=0.70),
```

### 4.4 Tests

| File | Tests to add |
|------|-------------|
| `tests/test_attrhc_two_tier.py` | `test_hard_gate_blocks_wrong_entity` — different entity → Tier 1 miss even at ω=1.0 |
| | `test_hard_gate_passes_same_entity` → proceeds to Tier 2 |
| | `test_tier2_omega_threshold_hit` — same entity, high cosine → ALL |
| | `test_tier2_omega_threshold_miss` — same entity, low cosine → NONE |
| | `test_time_nonoverlap_hard_miss` — non-overlapping time → Tier 1 miss |
| | `test_semantic_subgoal_passthrough` — SemanticSubGoal skips Tier 1, Tier 2 decides |
| | `test_normalize_entity_variants` — "Apple Inc." vs "apple inc" → same canonical form |

---

## 5. Expected Behaviour Change

| Scenario | `lookup_three_signal` | `lookup_two_tier` |
|----------|-----------------------|-------------------|
| Same entity, same question (exact warmup repeat) | HIT (ω≈1, φ_pres=1 → score≈1.0) | HIT (Tier1 pass, ω≈1 ≥ 0.70) |
| Same entity, paraphrased question | HIT if score ≥ 0.87 | HIT if ω ≥ 0.70 (easier) |
| Different entity, same predicate | MISS if φ_pres=0 → score=0.85 < 0.87 | MISS (Tier 1 blocks regardless of ω) |
| Same entity, very different semantics | MISS (ω low) | MISS (Tier 2 blocks) |
| Query has only SemanticSubGoal | MISS unless all three signals align | depends on ω alone |

Key prediction: **hit rate increases** (lower ω_threshold = 0.70 vs effective ~0.85 before)
while **FP rate stays near zero** (hard gate removes entity mismatch cases entirely).

---

## 6. Open Questions / Risks

1. **Entity normalization brittleness**: "Barack Obama" vs "Obama" vs "President Obama" —
   exact match will miss legitimate paraphrases. May need alias expansion or a loose
   match (substring or set-overlap on tokens).

2. **Legacy cache entries without stored entity values**: Entries inserted before
   normalization won't have `raw_text` in canonical form. Fallback to current
   φ_pres proxy for these, or re-index on load.

3. **No-entity queries**: If a query decomposes to only SemanticSubGoals, Tier 1 is
   a no-op (all entries pass). Tier 2 then behaves like GPTCache — risk of FP on
   factoid questions without explicit entity. May need a minimum Tier-1 coverage
   requirement (skip cache if < N typed sub-goals).

4. **Threshold calibration**: ω_threshold=0.70 is chosen by intuition. Needs empirical
   calibration on a held-out validation set (sweep 0.60–0.85, measure hit rate vs FP).

5. **Interaction with plateau binning**: At B=10 bins, ω=0.70 corresponds to raw
   cosine ≥ 0.40 (remapped from [-1,1] to [0,1]). This may be too loose. Consider
   raising plateau bins to B=20 for finer resolution at the new lower threshold.

---

## 7. Implementation Order

1. `_normalize_entity()` helper + update `_covers_subgoal` EntitySubGoal path  
2. `lookup_two_tier()` method (Tier 1 filter + Tier 2 cosine)  
3. Tests in `test_attrhc_two_tier.py`  
4. Pipeline wiring (`_run_skyline` → `lookup_two_tier`)  
5. Ablation config in `exp_cache_modes.py`  
6. Empirical threshold calibration on MS MARCO / HotpotQA held-out set
