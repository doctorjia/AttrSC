# Lookup-Aligned Cache Eviction Design

**Date**: 2026-06-11  
**Status**: Approved  
**Replaces**: Pareto/Skyline eviction (`attrhc/cache/skyline/`, `three_signal.py`)

---

## 1. Motivation

The previous eviction mechanism used a three-signal Pareto/hypervolume skyline
(`ω_static`, `φ_attr_static`, `φ_pres_static`) inherited from vCache's
content-coverage objective.  These signals measure static properties of entries
themselves (centroid proximity, bucket count, vocabulary richness) and have no
direct relationship to the two-tier lookup pipeline:

| Old signal | What it measures | What lookup actually uses |
|---|---|---|
| `ω_static = cosine(entry.emb, centroid)` | proximity to historical average query | Tier 2: cosine to the *current* query |
| `φ_attr_static = non-empty buckets / 4` | attribute breadth | Tier 1: *type match* to current sub-goals |
| `φ_pres_static = vocab richness` | keyword coverage | not used in either tier |

AttrSC is a **semantic cache**, not a content-coverage index.  The right
question at eviction time is: *which entries are least likely to be hit by
future queries under the two-tier lookup?*

---

## 2. Design Goals

1. **Utility aligned with lookup**: eviction score directly reflects each
   entry's historical performance in Tier 1 (attribute hard gate) and
   Tier 2 (cosine soft match).
2. **Light diversity bonus**: prevent all entries of a rare attribute type
   from being evicted, since Tier 1 is a typed hard gate — a cache empty of
   TIME entries will always miss on time-sensitive queries.
3. **Online, zero-overhead updates**: statistics are updated inside
   `lookup_two_tier` as a by-product of work already done; no extra passes.
4. **Original/derived priority preserved**: warmup originals evict last.

---

## 3. New Fields on `CacheEntry`

```python
tier2_exposure_count: int = 0   # times this entry passed Tier 1 and entered Tier 2
tier2_cos_sum: float = 0.0      # cumulative Tier-2 cosine score across exposures
```

**Semantics**:
- `tier2_exposure_count / global_lookup_count` ≈ Tier-1 pass rate for this entry
- `tier2_cos_sum / tier2_exposure_count` = mean Tier-2 cosine (proxy for hit
  quality if threshold were lowered)

**Cold-start fallback** (new entries with `tier2_exposure_count == 0`):
both quantities default to `0.5` (neutral — neither biased toward retention
nor eviction).

**Removed fields**: `learner_observations`, `learner_coefs`, `learner_pending`,
`learner_v8_cos/attr/pres` (v8 stacking learner), `semantic_signals()`,
`task_phi()`, `AttrCoverage` dataclass and all related methods.

---

## 4. Eviction Score Formula

```
score(e) = utility(e) × recency(e) + diversity_bonus(e) + original_bonus(e)
```

Higher score = keep longer.  Entries with the lowest score are evicted first.

### 4.1 Utility

```
tier1_pass_rate(e) = tier2_exposure_count / max(global_lookup_count, 1)
                     [fallback 0.5 when tier2_exposure_count == 0]

avg_cos(e)         = tier2_cos_sum / max(tier2_exposure_count, 1)
                     [fallback 0.5]

utility(e)         = tier1_pass_rate(e) × avg_cos(e)   ∈ [0, 1]
```

### 4.2 Recency

Hit-weighted exponential decay (preserves existing `entry.recency()` semantics):

```
recency(e) = exp(−λ · age / (1 + log(1 + hit_count)))   ∈ (0, 1]
```

Default `λ = 1e-4`.  Entries with more historical hits decay slower,
analogous to LRU-K.

### 4.3 Diversity Bonus

```
rarity(t)           = 1 − count_of_type_t_in_cache / total_entries

diversity_bonus(e)  = γ × max{ rarity(t) : t ∈ e.types_covered() }
                      [0 when entry has no typed buckets]
```

Default `γ = 0.2`.  An entry covering a type held by only 10% of cache entries
gets `rarity = 0.9`, bonus = `0.18` — enough to tip eviction order when utility
scores are close.

### 4.4 Original Bonus

```
original_bonus(e) = δ   if e.priority == "original"
                  = 0   otherwise
```

Default `δ = 1.0`.  Since `utility × recency ≤ 1.0`, this guarantees any
`original` entry outscores any `derived` entry with equal utility, regardless
of recency.

---

## 5. Online Update in `lookup_two_tier`

```python
# after Tier-1 candidates are computed, before Tier-2 argmax:
self._lookup_count += 1
q_n = query_emb / (norm(query_emb) + 1e-9)
for entry in candidates:               # all Tier-1 passers
    e_n = entry.query_embedding / (norm(entry.query_embedding) + 1e-9)
    cos = float(dot(e_n, q_n))
    entry.tier2_exposure_count += 1
    entry.tier2_cos_sum += cos
```

The cosine computation is already required by Tier-2 argmax; recording it
adds only two integer/float increments per candidate — O(1) per entry.

---

## 6. `AttrSC` Changes

### Added
```python
self._lookup_count: int = 0
```

### Removed constructor parameters
`skyline_mode`, `ref`, `hit_norm`, `fusion`, `eviction_min_recency`,
`theta_tau`, `theta_omega`, `score_plateau_bins`

### Removed instance state
`_centroid_sum/count`, `_answer_centroid_sum/count`,
`_kw_centroid_sum/count`, `_attr_dist_sum/count`

### `insert()` simplified
Centroid update and `LinearSkylineMaintainer._tracker` update blocks removed.
Only: add to `self.entries`, `self.index.add(entry)`, conditional `_dropout()`.

### `_dropout()` rewritten
```python
from .eviction import evict_to_capacity
to_remove = evict_to_capacity(
    self.entries, self.max_capacity,
    global_lookup_count=self._lookup_count,
    gamma=0.2, delta=1.0,
)
for eid in to_remove:
    self.index.remove(self.entries[eid])
    del self.entries[eid]
```

---

## 7. `eviction.py` Rewrite

Replaces `eviction_priority()` / `_LAMBDA` / `_ORIGINAL_BONUS` entirely.

### `eviction_score()`

```python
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
    # utility
    if entry.tier2_exposure_count > 0:
        tier1_pass_rate = entry.tier2_exposure_count / max(global_lookup_count, 1)
        avg_cos = entry.tier2_cos_sum / entry.tier2_exposure_count
    else:
        tier1_pass_rate = avg_cos = 0.5
    utility = tier1_pass_rate * avg_cos

    # recency
    age = max(0.0, now - entry.last_hit_at)
    recency = math.exp(-decay_lambda * age / (1.0 + math.log1p(entry.hit_count)))

    # diversity bonus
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
```

### `evict_to_capacity()`

```python
def evict_to_capacity(
    entries: dict[str, CacheEntry],
    max_capacity: int,
    *,
    global_lookup_count: int,
    gamma: float = 0.2,
    delta: float = 1.0,
    decay_lambda: float = 1e-4,
) -> set[str]:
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

---

## 8. Files Deleted

| Path | Reason |
|---|---|
| `attrhc/cache/skyline/maintainer.py` | Pareto/HV dropout replaced |
| `attrhc/cache/skyline/dominance.py` | Pareto skyline logic |
| `attrhc/cache/skyline/greedy_hv.py` | HV dropout |
| `attrhc/cache/skyline/hssp.py` | HSSP solver |
| `attrhc/cache/skyline/linear.py` | LinearSkylineMaintainer |
| `attrhc/cache/skyline/typed_skyline.py` | compute_phi / compute_omega |
| `attrhc/cache/skyline/lru_fifo.py` | LRU/FIFO fallback modes |
| `attrhc/cache/three_signal.py` | ω/φ_attr/φ_pres static proxies |

---

## 9. Experiment Impact

Eviction is not triggered in the main CRAG/MS-MARCO experiments because
`capacity == warmup_count == 200` — the cache never exceeds capacity during
test.  The new design takes effect in:

- **EXP-N-Scale**: capacity < pool size, eviction fires during warmup
- **A10 write-back ablation**: misses are inserted, forcing eviction
- Future online / streaming scenarios

Existing experiment numbers are not affected by this change.

---

## 10. Hyperparameter Summary

| Parameter | Default | Meaning |
|---|---|---|
| `γ` (gamma) | 0.2 | weight of diversity bonus |
| `δ` (delta) | 1.0 | original-entry bonus (> max utility×recency) |
| `λ` (decay_lambda) | 1e-4 | recency decay rate |
| cold-start tier1_pass_rate | 0.5 | neutral fallback for unseen entries |
| cold-start avg_cos | 0.5 | neutral fallback for unseen entries |
