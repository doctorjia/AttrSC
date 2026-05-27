# Motivation Experiments: GPTCache Semantic Cache Limitations

> **Protocol:** Oracle LLM — cache miss returns gold answer (`ex.answers[0]`), isolating cache's false-positive contribution to accuracy loss from LLM quality.  
> **Cache:** GPTCacheWrapper using GPTCache's Onnx embedding (768d BERT-based, same as GPTCache default), cosine similarity matching, FIFO eviction.  
> **Quick test:** warmup=30, test=30 per dataset. Full-scale run: warmup=250, test=250 per dataset.

---

## Claim 2: Semantic Cache Faces a Hard Accuracy-Efficiency Tradeoff

A semantic cache must choose between two bad options:

- **Low threshold** → high hit rate → many false positives → accuracy collapse  
- **High threshold** → near-zero hit rate → cache never fires → no efficiency gain

There is no operating point that achieves both acceptable hit rate and acceptable F1.

### 2a. Threshold Sweep (fixed capacity=2000)

**HotpotQA** (multi-hop, complex):

| Threshold | HitRate | F1(hits) | F1(all) |
|-----------|---------|----------|---------|
| 0.60      | 0.000   | —        | 1.000   |
| 0.70      | 0.000   | —        | 1.000   |
| 0.75      | 0.000   | —        | 1.000   |
| 0.80      | 0.000   | —        | 1.000   |
| 0.85      | 0.000   | —        | 1.000   |
| 0.90      | 0.000   | —        | 1.000   |
| 0.95      | 0.000   | —        | 1.000   |

> Max cosine across all test-vs-warmup pairs: **0.57** (never reaches 0.60).  
> Semantic cache is entirely ineffective for complex multi-hop queries — it cannot fire at any threshold.

**PopQA** (single-hop attribute queries, more templated):

| Threshold | HitRate | F1(hits) | F1(all) |
|-----------|---------|----------|---------|
| 0.60      | 0.900   | 0.111    | **0.200** |
| 0.70      | 0.133   | 0.000    | 0.867   |
| 0.75      | 0.033   | 0.000    | 0.967   |
| 0.80      | 0.000   | —        | 1.000   |
| 0.85      | 0.000   | —        | 1.000   |
| 0.90      | 0.000   | —        | 1.000   |
| 0.95      | 0.000   | —        | 1.000   |

> At threshold=0.60: 90% hit rate, but F1 drops from 1.0 to **0.20** (−80%).  
> At threshold≥0.80: F1 recovers to 1.0, but hit rate collapses to 0%. No middle ground exists.

### 2b. Capacity Sweep (fixed threshold=0.85)

Both HotpotQA and PopQA: hit rate = 0.000 across all capacities [50, 100, 200, 500, 1000, 2000].

> Even with a cache large enough to hold the entire warmup set (capacity ≥ warmup),  
> threshold=0.85 is too strict for either dataset to produce hits.  
> This confirms that the cache's "safe" threshold provides no efficiency gain.

---

## Claim 3b: Attribute Differences Are Invisible to Cosine Similarity

Queries differing only in a named entity, year, or count appear nearly identical to semantic embeddings, causing the cache to return answers from the wrong cached question.

### False Positive Attribution — PopQA (threshold=0.60, warmup=30)

| Cosine Bucket   | Hits | FPs | FP Rate | Mismatch Type |
|-----------------|------|-----|---------|---------------|
| [0.60, 0.70)    |  23  |  20 | **87%** | ENTITY: 20    |
| [0.70, 0.80)    |   4  |   4 | **100%**| ENTITY: 4     |
| [0.80, 0.85)    |   0  |   0 | —       | —             |
| [0.85, 0.90)    |   0  |   0 | —       | —             |
| [0.90, 0.95)    |   0  |   0 | —       | —             |
| [0.95, 1.00]    |   0  |   0 | —       | —             |

> 87–100% of all cache hits are false positives. Every false positive is caused by an **entity mismatch**:  
> the embedding treats "What is X's occupation?" and "What is Y's occupation?" as nearly identical,  
> even though X ≠ Y and their occupations are completely different.

### Representative False Positive Examples

```
cosine=0.761  type=ENTITY
  Q_test:   "What is Ole Krarup's occupation?"      → gold: politician
  Q_cached: "What is Jacob Kraemer's occupation?"   → cached: actor

cosine=0.707  type=ENTITY
  Q_test:   "What is Tsutomu Seki's occupation?"    → gold: astronomer
  Q_cached: "What is Sachiko Kokubu's occupation?"  → cached: actor

cosine=0.669  type=ENTITY
  Q_test:   "What is Thomas McMurtry's occupation?" → gold: test pilot
  Q_cached: "What is Richard Martin's occupation?"  → cached: actor

cosine=0.639  type=ENTITY
  Q_test:   "What is Fred C. Newmeyer's occupation?"→ gold: film director
  Q_cached: "What is Herman A. Barnett's occupation?"→ cached: surgeon
```

The cached answer for a structurally similar but semantically different question is served as if it were correct — the embedding has no mechanism to detect that the entity has changed.

### HotpotQA Cosine Distribution (warmup=30)

| Metric | Value |
|--------|-------|
| Max cosine (any test-vs-warmup pair) | 0.57 |
| Mean cosine | 0.42 |
| Pairs exceeding 0.60 | 0 / 30 |

> Multi-hop questions are semantically distinct enough that no pair reaches the 0.60 threshold.  
> This means attribute-level false positives cannot even occur for complex queries —  
> the cache simply never fires, regardless of threshold.

---

## Summary

| Dataset | Cache Behavior | Root Cause |
|---------|----------------|------------|
| HotpotQA | Cache never fires (max cosine 0.57) | Multi-hop queries are too semantically diverse |
| PopQA | Cache fires at low threshold but FP rate 87–100% | Template structure identical; entity swapped silently |

Semantic cache fails in two distinct modes:
1. **Silence** — complex queries never trigger the cache (no efficiency gain)
2. **Noise** — simple templated queries trigger the cache constantly but serve wrong answers (accuracy loss)

Both failure modes arise from the same root cause: **cosine similarity over full question embeddings is blind to attribute-level differences** (entity name, year, numeric value). AttrHC addresses this by decomposing queries into typed sub-goals and matching cache entries at the attribute level.

---

---

## Full-Scale Results (limit=500, warmup=250, test=250, seed=42)

### Claim 2a — Threshold Sweep (capacity=2000)

**HotpotQA:**

| Threshold | HitRate | F1(hits) | F1(all) |
|-----------|---------|----------|---------|
| 0.60      | 0.064   | 0.062    | **0.940** |
| 0.70      | 0.008   | 0.000    | 0.992   |
| 0.75      | 0.004   | 0.000    | 0.996   |
| 0.80      | 0.004   | 0.000    | 0.996   |
| 0.85      | 0.000   | —        | 1.000   |
| 0.90      | 0.000   | —        | 1.000   |
| 0.95      | 0.000   | —        | 1.000   |

With 250 warmup entries, HotpotQA now shows 6.4% hit rate at threshold=0.60, but F1 on those hits is 0.062 (93.8% false positive rate). Even this minimal signal disappears at threshold≥0.85.

**PopQA:**

| Threshold | HitRate | F1(hits) | F1(all) |
|-----------|---------|----------|---------|
| 0.60      | **0.992** | 0.181  | **0.188** |
| 0.70      | 0.576   | 0.201    | 0.540   |
| 0.75      | 0.192   | 0.188    | 0.844   |
| 0.80      | 0.060   | 0.200    | 0.952   |
| 0.85      | 0.020   | 0.200    | 0.984   |
| 0.90      | 0.004   | 0.000    | 0.996   |
| 0.95      | 0.004   | 0.000    | 0.996   |

The tradeoff is stark and continuous: to achieve >57% hit rate (threshold≤0.70), F1 drops to 0.54. F1>0.95 requires threshold≥0.85, but then hit rate collapses to 2%. F1(hits) ≈ 0.18–0.20 is **constant across all thresholds** where hits occur — the cache accuracy is consistently ~80% wrong regardless of threshold setting.

### Claim 2b — Capacity Sweep (threshold=0.85)

**PopQA:**

| Capacity | HitRate | F1(hits) | F1(all) |
|----------|---------|----------|---------|
| 50       | 0.004   | 0.000    | 0.996   |
| 100      | 0.012   | 0.000    | 0.988   |
| 200      | 0.020   | 0.200    | 0.984   |
| 500      | 0.020   | 0.200    | 0.984   |
| 1000     | 0.020   | 0.200    | 0.984   |
| 2000     | 0.020   | 0.200    | 0.984   |

Hit rate plateaus at 2% once capacity reaches 200 — not because the cache is full, but because similarity structure limits how many test queries can reach threshold=0.85. Increasing cache size beyond 200 provides zero additional benefit. HotpotQA: hit rate = 0% across all capacities at threshold=0.85.

### Claim 3b — False Positive Attribution (full-scale)

**HotpotQA** (threshold=0.60, 250 test queries):

| Cosine Bucket   | Hits | FPs | FP Rate | Mismatch Distribution |
|-----------------|------|-----|---------|----------------------|
| [0.60, 0.70)    |  14  |  13 | **92.9%** | ENTITY:8  TIME:5    |
| [0.70, 0.80)    |   1  |   1 | **100%**  | ENTITY:1            |
| [0.80, 0.85)    |   1  |   1 | **100%**  | ENTITY:1            |

**PopQA** (threshold=0.75, 250 test queries):

| Cosine Bucket   | Hits | FPs | FP Rate | Mismatch Distribution |
|-----------------|------|-----|---------|----------------------|
| [0.70, 0.80)    |  33  |  27 | **81.8%** | ENTITY:27           |
| [0.80, 0.85)    |  10  |   8 | **80.0%** | ENTITY:8            |
| [0.85, 0.90)    |   4  |   3 | **75.0%** | ENTITY:3            |
| [0.95, 1.00]    |   1  |   1 | **100%**  | SEMANTIC:1          |

> **Notable edge case (cosine=1.000):** "What is Will Smith's occupation?" matched itself exactly, yet returned the wrong answer (cached: 'record producer', gold: 'screenwriter'). The same question appears in both warmup and test sets with different gold answers — a reminder that even perfect similarity does not guarantee correct answers when the underlying knowledge is ambiguous or multi-valued.

Representative false positive pairs:

```
[HotpotQA, cos=0.825, ENTITY]
  Q_test:   "Which battle occurred first, the Battle of Manila or the Battle of Guam?"
  Q_cached: "Which was fought earlier, the Seven Days Battles or [other battle]?"
  gold='Battle of Guam'  cached='The Seven Days Battles'

[PopQA, cos=0.877, ENTITY]
  Q_test:   "What is Bala's occupation?"     → gold: film director
  Q_cached: "What is Nandor Balazs's occupation?" → cached: physicist

[PopQA, cos=0.812, ENTITY]
  Q_test:   "What is Ernst Theodor Echtermeyer's occupation?"  → gold: philosopher
  Q_cached: "What is Christoph Schlingensief's occupation?"   → cached: theatrical director
```

ENTITY mismatch dominates across both datasets: the embedding treats different-subject questions as interchangeable whenever the question template is shared. TIME mismatch (5 cases in HotpotQA) appears in comparison questions involving different events or dates.

---

## Experiment Metadata

| Parameter | Quick test | Full-scale |
|-----------|-----------|------------|
| limit     | 60        | 500        |
| warmup    | 30        | 250        |
| test      | 30        | 250        |
| seed      | 42        | 42         |
| Embedding | GPTCache Onnx (768d) | same |
| Datasets  | HotpotQA, PopQA | same |
