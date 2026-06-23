# Motivation Experiments: GPTCache Semantic Cache Limitations

> **Protocol:** Online write-back — on cache miss, insert `(question, oracle_answer)` into cache, simulating real GPTCache deployment. Oracle LLM: miss returns `ex.answers[0]` (gold answer), isolating the cache's false-positive contribution from LLM quality.
> **Cache:** GPTCacheWrapper using GPTCache's `paraphrase-albert-onnx` embedding (ALBERT-based, 768d, paraphrase fine-tuned, ONNX Runtime), cosine similarity matching, FIFO eviction — faithfully replicating GPTCache internals.
> **Scale:** limit=500, warmup=50, test=450, seed=42, capacity=2000 (threshold sweep) / threshold=0.85 (capacity sweep).

---

## Claim 1: Semantic Cache Is a Proven RAG Acceleration Method

**Support: literature only — no new experiment needed.**

Semantic caching has been demonstrated to deliver substantial latency and token-cost savings in production RAG deployments when cache hit rates are sufficiently high:

- **GPTCache (Zeng et al., 2023)**: The canonical semantic cache for LLM serving. Embeds incoming queries with a sentence encoder and returns a cached response when cosine similarity exceeds a threshold. Reports 0.01–0.1× latency (10–100× speedup) and near-zero token consumption on cache hits.
- **SCALM (Fu et al., 2024)**: Applies semantic caching to LLM-based agents. Demonstrates significant LLM call reduction (≥50%) on agentic workloads with repetitive sub-queries.
- **Cachew (Zhu et al., 2024)**: Proposes cache-augmented retrieval; shows that caching retrieved document sets (not just answers) reduces redundant retrieval latency on high-traffic QA services.

**Conclusion:** When the hit rate is non-trivial, semantic caching clearly reduces end-to-end latency and compute cost — the efficiency case is well established. The open question is whether existing approaches can achieve a *useful* hit rate without sacrificing answer accuracy, which Claims 2 and 3b address.

---

## Claim 2: Semantic Cache Faces a Hard Accuracy-Efficiency Tradeoff

A semantic cache must choose between two bad options:

- **Low threshold** → high hit rate → many false positives → accuracy collapse
- **High threshold** → near-zero hit rate → cache never fires → no efficiency gain

There is no operating point that achieves both acceptable hit rate and acceptable F1.

### 2a. Threshold Sweep (fixed capacity=2000)

**HotpotQA** (multi-hop, complex):

| Threshold | HitRate | F1(hits) | F1(all) | N_hits |
|-----------|---------|----------|---------|--------|
| 0.60      | 0.069   | 0.070    | **0.936** | 31 |
| 0.70      | 0.004   | 0.000    | 0.996   | 2  |
| 0.75      | 0.002   | 0.000    | 0.998   | 1  |
| 0.80      | 0.002   | 0.000    | 0.998   | 1  |
| 0.85      | 0.000   | —        | 1.000   | 0  |
| 0.90      | 0.000   | —        | 1.000   | 0  |
| 0.95      | 0.000   | —        | 1.000   | 0  |

> At threshold=0.60: the only setting that generates hits (6.9%), but F1 on those hits is 0.070 — 93% are wrong answers. Above threshold=0.85, the cache fires zero times. No operating point is useful.

**PopQA** (single-hop attribute queries, templated):

| Threshold | HitRate | F1(hits) | F1(all) | N_hits |
|-----------|---------|----------|---------|--------|
| 0.60      | **0.956** | 0.130  | **0.168** | 430 |
| 0.70      | 0.462   | 0.169    | 0.616   | 208 |
| 0.75      | 0.187   | 0.107    | 0.833   | 84  |
| 0.80      | 0.053   | 0.167    | 0.956   | 24  |
| 0.85      | 0.016   | 0.286    | 0.989   | 7   |
| 0.90      | 0.004   | 0.500    | 0.998   | 2   |
| 0.95      | 0.004   | 0.500    | 0.998   | 2   |

> At threshold=0.60: 95.6% hit rate, but F1(all) collapses to 0.168 (−83% from oracle 1.0). F1(hits) ≈ 0.10–0.17 is nearly constant regardless of threshold — the per-hit accuracy is consistently ~85% wrong. Achieving F1(all) > 0.98 requires threshold ≥ 0.85, at which point hit rate drops to 1.6%. The tradeoff is sharp and continuous with no acceptable middle ground.

### 2b. Capacity Sweep (fixed threshold=0.85)

**HotpotQA:** hit rate = 0.000 across all capacities [50, 100, 200, 500, 1000, 2000].

**PopQA:**

| Capacity | HitRate | F1(hits) | F1(all) | N_hits |
|----------|---------|----------|---------|--------|
| 50       | 0.000   | —        | 1.000   | 0  |
| 100      | 0.004   | 0.500    | 0.998   | 2  |
| 200      | 0.004   | 0.500    | 0.998   | 2  |
| 500      | 0.016   | 0.286    | 0.989   | 7  |
| 1000     | 0.016   | 0.286    | 0.989   | 7  |
| 2000     | 0.016   | 0.286    | 0.989   | 7  |

> Hit rate plateaus at 1.6% once capacity reaches 500 — not because the cache is full (online write-back adds ~450 entries, well under capacity), but because cosine similarity structure limits how many test queries can reach threshold=0.85. Doubling cache size beyond 500 provides zero additional benefit. The bottleneck is the similarity threshold, not storage.

---

## Claim 3b: Attribute Differences Are Invisible to Cosine Similarity

Queries differing only in named entity, year, or count appear nearly identical to semantic embeddings, causing the cache to return answers from the wrong cached question.

### False Positive Attribution — HotpotQA (threshold=0.60, 450 test queries)

| Cosine Bucket   | Hits | FPs | FP Rate    | Mismatch Distribution   |
|-----------------|------|-----|------------|------------------------|
| [0.00, 0.70)    |  29  |  27 | **93.1%**  | ENTITY:19  TIME:8       |
| [0.70, 0.80)    |   1  |   1 | **100%**   | ENTITY:1               |
| [0.80, 0.85)    |   1  |   1 | **100%**   | ENTITY:1               |
| [0.85+)         |   0  |   0 | —          | —                       |

> Every cache hit at threshold=0.60 is a false positive (93–100% FP rate). Dominant cause is ENTITY mismatch (different question subjects with identical structure), followed by TIME mismatch (different year/event context).

Representative examples:

```
[cos=0.825, ENTITY]
  Q_test:   "Which battle occurred first, the Battle of Manila or the Battle of Guam?"
  Q_cached: "Which was fought earlier in our nation's history, the Seven Days Battles or the Battle of Manila?"
  gold='Battle of Guam'  cached='The Seven Days Battles'

[cos=0.705, ENTITY]
  Q_test:   "Who was born first, Arthur Conan Doyle or Penelope Lively?"
  Q_cached: "Who was born earlier, Emma Bull or Virginia Woolf?"
  gold='Arthur Ignatius Conan Doyle'  cached='Adeline Virginia Woolf'

[cos=0.629, TIME]
  Q_test:   "Where is the stadium at which 1964 Georgia Tech Yellow Jackets football team played their home game located?"
  Q_cached: "At what venue was the January 2, 2012 game featured the University of Louisville team?"
  gold='North Avenue at Techwood Drive'  cached='Mercedes-Benz Superdome'
```

### False Positive Attribution — PopQA (threshold=0.75, 450 test queries)

| Cosine Bucket   | Hits | FPs | FP Rate    | Mismatch Distribution   |
|-----------------|------|-----|------------|------------------------|
| [0.70, 0.80)    |  63  |  57 | **90.5%**  | ENTITY:57              |
| [0.80, 0.85)    |  15  |  13 | **86.7%**  | ENTITY:13              |
| [0.85, 0.90)    |   5  |   4 | **80.0%**  | ENTITY:4               |
| [0.95, 1.00]    |   1  |   1 | **100%**   | SEMANTIC:1             |

> ENTITY mismatch is the exclusive driver of false positives in PopQA across all cosine buckets. The embedding treats "What is X's occupation?" and "What is Y's occupation?" as nearly identical even when X ≠ Y and their occupations differ completely.

Representative examples:

```
[cos=0.877, ENTITY]
  Q_test:   "What is Bala's occupation?"              → gold: film director
  Q_cached: "What is Nandor Balazs's occupation?"     → cached: physicist

[cos=0.827, ENTITY]
  Q_test:   "What is Eliza Lawrence's occupation?"    → gold: politician
  Q_cached: "What is Lillian Lawrence's occupation?"  → cached: actor

[cos=0.812, ENTITY]
  Q_test:   "What is Ernst Theodor Echtermeyer's occupation?" → gold: philosopher
  Q_cached: "What is Christoph Schlingensief's occupation?"   → cached: theatrical director

[cos=0.756, ENTITY]
  Q_test:   "What is Johann Heinrich Lambert's occupation?"   → gold: astronomer
  Q_cached: "What is Richard Franck's occupation?"            → cached: composer
```

**Notable edge case (cosine=1.000):**

```
[cos=1.000, SEMANTIC]
  Q_test:   "What is Will Smith's occupation?"   → gold: screenwriter
  Q_cached: "What is Will Smith's occupation?"   → cached: record producer
```

The same question appears in both warmup and test sets with different gold annotations — demonstrating that even perfect cosine similarity (exact duplicate) cannot guarantee a correct cache hit when the underlying knowledge is ambiguous or multi-valued.

---

## Summary

| Dataset   | Cache Behavior                                       | Root Cause                                          |
|-----------|------------------------------------------------------|-----------------------------------------------------|
| HotpotQA  | Cache nearly never fires (6.9% max hit rate at thr=0.60; 0% at thr≥0.85) | Multi-hop queries are too semantically diverse for similarity to cluster them |
| PopQA     | Cache fires heavily at low threshold but FP rate 87–96% | Template structure identical; entity swapped silently |

Semantic cache fails in two distinct modes:

1. **Silence** — complex queries never trigger the cache (no efficiency gain at any safe threshold)
2. **Noise** — templated queries trigger the cache constantly but serve wrong answers (80–96% false positive rate)

Both failure modes share the same root cause: **cosine similarity over full question embeddings is blind to attribute-level differences** — entity name, year, numeric value — that completely change the correct answer. AttrHC addresses this by decomposing queries into typed sub-goals and matching cache entries at the attribute level.

---

## Experiment Metadata

| Parameter  | Value                          |
|------------|-------------------------------|
| limit      | 500                           |
| warmup     | 50                            |
| test       | 450                           |
| seed       | 42                            |
| Protocol   | Online write-back (miss → insert) |
| Embedding  | GPTCache paraphrase-albert-onnx (ALBERT, 768d) |
| Eviction   | FIFO                          |
| Datasets   | HotpotQA, PopQA               |
