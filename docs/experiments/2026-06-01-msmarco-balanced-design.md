# MS MARCO Balanced Evaluation Dataset

> **Version:** v1 (2026-06-01)
> **Purpose:** Fair multi-system cache comparison that exposes accuracy–efficiency tradeoffs
>              across paraphrase hits, structural hard negatives, and unrelated novel queries.

---

## Motivation

The previous `MS MARCO Repeated` dataset had every test query as a paraphrase of a warmup
question (100% should-hit). This inflates all systems' hit rates and hides false-positive
problems — a threshold-based cache like GPTCache and vCache looks near-perfect because
every test query is semantically close to some warmup entry.

The new benchmark introduces three query types so that accuracy and efficiency can be
measured independently:

| Query type | Cache should … | What it reveals |
|------------|---------------|-----------------|
| **Paraphrase** | HIT (correct answer) | Cache recall on semantically identical queries |
| **Hard negative** | MISS | Cache precision — can it distinguish same-template but different-entity queries? |
| **Novel** | MISS | Cache precision on completely unrelated queries |

**Primary goal:** expose GPTCache/vCache static's structural weakness — they fire on
hard negatives because the sentence template is identical; AttrHC's entity gate should
prevent those hits.

---

## Dataset Composition

### Warmup (100 queries, not counted as test)

- Source: first 100 questions from MS MARCO validation split with non-empty answers
- Same 100 questions as in `msmarco_repeat_100x400.jsonl`
- Warmup protocol: **direct gold injection** for ALL systems
  - `cache.insert(question, ex.answers[0])` — no LLM generation
  - Cached answer = exact gold string → F1 = 1.0 on valid hits
  - Eliminates "LLM answer verbosity" confounder from accuracy metrics

### Test Set (500 queries)

| Stratum | Count | Construction |
|---------|-------|-------------|
| **Paraphrase** | 200 | `para_idx` 0 and 1 from `msmarco_repeat_100x400.jsonl` (reused) |
| **Hard negative** | 150 | MS MARCO questions with same 2-word template prefix as a warmup question; different content |
| **Novel** | 150 | MS MARCO questions whose 2-word prefix does NOT match any warmup template |

---

## Template Matching (Hard Negatives)

A **2-word template** is the first two lowercased, punctuation-stripped words of the question.

Examples:
```
warmup:   ". symptoms of a cold?"          → template "symptoms of"
hard_neg: "symptoms of cannabinoid hype…"  → same template "symptoms of"

warmup:   "how long is a football game?"   → template "how long"
hard_neg: "how long should central air…"   → same template "how long"

warmup:   "what is a corporation?"         → template "what is"
hard_neg: "what is a patent?"              → same template "what is"
```

Hard negatives with the same template will produce high cosine similarity to warmup entries
(0.4–0.75 range), making them realistic false-positive candidates for threshold-based caches.

---

## File Schema

### `cache/msmarco_balanced/warmup.jsonl`

One JSON object per line:

```json
{
  "qid":      "1102432",
  "question": ". what is a corporation?",
  "answers":  ["A corporation is a company or group of people authorized to act as …"]
}
```

### `cache/msmarco_balanced/test.jsonl`

One JSON object per line:

```json
{
  "qid":          "1102432_para_0",
  "question":     "What does the term corporation mean?",
  "answers":      ["A corporation is a company or group of people authorized to act as …"],
  "type":         "paraphrase",
  "original_qid": "1102432"
}
```

```json
{
  "qid":          "1102431_hn",
  "question":     "what is a patent?",
  "answers":      ["A patent is a government authority or licence conferring …"],
  "type":         "hard_negative",
  "original_qid": "1102431",
  "template":     "what is"
}
```

```json
{
  "qid":          "9876543_nov",
  "question":     "how do solar panels convert sunlight to electricity?",
  "answers":      ["Solar panels use photovoltaic cells …"],
  "type":         "novel",
  "original_qid": "9876543"
}
```

**Field definitions:**

| Field | Type | Description |
|-------|------|-------------|
| `qid` | str | Unique ID for this test example |
| `question` | str | The query text |
| `answers` | list[str] | Gold answer strings |
| `type` | str | `"paraphrase"` \| `"hard_negative"` \| `"novel"` |
| `original_qid` | str | Source question ID in MS MARCO |
| `template` | str | (hard_negative only) 2-word template that triggered selection |

---

## Warmup Protocol

All systems use **gold injection** (not LLM-generated answers):

```python
for ex in warmup_examples:
    gold = ex.answers[0]
    gptcache.insert(ex.question, gold)
    vcache_static.insert(ex.question, gold)
    # AttrHC: inject_warmup(pipeline, ex.question, gold)
```

This ensures:
- Valid cache hits return the exact gold string → EM/F1 ≈ 1.0 on correct hits
- False positives return a wrong gold string → EM = 0, F1 < 0.5 (clean signal)

No LLM calls needed for warmup.

---

## Evaluation Metrics

Reported per stratum and overall:

| Metric | Definition |
|--------|-----------|
| `hit_rate` | fraction of queries served from cache |
| `fp_rate` | fraction of cache hits where F1 < 0.5 (wrong answer returned) |
| `f1` | average F1 over all test queries (miss = LLM-generated answer or gold depending on mode) |
| `p50_ms` | median end-to-end latency |

**Key comparisons:**

- `hit_rate@paraphrase`: should be high for all caches (recall)
- `fp_rate@hard_negative`: should be near 0 for AttrHC (entity gate blocks); high for GPTCache/vCache
- `fp_rate@novel`: should be near 0 for all systems

---

## Expected Behavior

| System | Para hit rate | HN hit rate | Novel hit rate | F1@hit |
|--------|:------------:|:-----------:|:--------------:|:------:|
| GPTCache (θ=0.85) | high | moderate | low | high |
| vCache static (θ=0.85) | high | moderate | low | high |
| vCache verified (δ=0.02) | moderate (cold-start) | moderate | low | high |
| AttrHC two-tier | high | **very low** (entity gate) | low | high |

The hard-negative column is where AttrHC should differentiate itself from threshold-based caches.

---

## Generation

```bash
python -m experiments.gen_msmarco_balanced \
    --paraphrase-file cache/msmarco_repeat_100x400.jsonl \
    --n-hard-neg 150 --n-novel 150 \
    --out-dir cache/msmarco_balanced
```

## Experiment

```bash
python -m experiments.exp_msmarco_balanced \
    --balanced-dir cache/msmarco_balanced \
    --db-cache cache/msmarco_enriched_local.pkl \
    --encoder-type local --text-model BAAI/bge-base-en-v1.5 \
    --backend openai_compat --model gpt-4.1-mini \
    --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \
    --configs gptcache_on vcache_static_on \
    --out results/exp_msmarco_balanced_v1
```
