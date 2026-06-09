# v6 main v2 — Calibration-aware Evaluation Results

**Date:** 2026-06-09
**Status:** ✅ Complete (2h 32m wall, 12/12 systems)
**Owner:** sc branch
**Related:**
- [Data Gen Results](2026-06-08-v6v2-data-gen-results.md)
- [Spec](../../superpowers/specs/2026-06-08-v6v2-main-eval-design.md)
- [Plan](../../superpowers/plans/2026-06-08-v6v2-main-eval.md)

## Run setup

| Field | Value |
|---|---|
| Warmup | 200 originals + 1658 paraphrase + 125 hn = **1983 entries** |
| Test | 273 v7 high_cos_hn + 362 v6v2 paraphrase + 119 v6v2 hn + 200 v6v2 novel = **954 queries** |
| Systems | 12 (all of: gptcache_off, gptcache_on, vcache_static, vcache_verified, gencache, category_cache, context_cache, cortex, krites, attrhc_off, attrhc_static, attrhc_adaptive) |
| Capacity | 200 |
| Threshold (static) | 0.85 |
| LLM | gpt-4.1-mini via openai_compat |
| Judge model (Cortex/Krites) | gpt-4.1-mini |
| Encoder | BAAI/bge-base-en-v1.5 |
| Seed | 42 |
| Wall time | **2h 32m** (06:18:23 → 08:50:47) |
| Calibration (attrhc_adaptive) | 1983-entry warmup → 121/200 originals got obs → 27 per-entry models fit → pop model τ=0.93 |

## Headline result

### 🏆 Primary metric: Effective Hit Rate (EHR)

The primary evaluation metric is **Effective Hit Rate (EHR)** — the rate at which the cache produces useful work. EHR penalizes hn/novel hits (active mistakes) and rewards paraphrase hits (useful work):

$$
\text{EHR} = \frac{|\text{paraphrase\_hits}| - |\text{hn\_hits}| - |\text{novel\_hits}|}{N}
= \frac{2 \cdot |\text{paraphrase\_hits}| - |\text{total\_hits}|}{N}
$$

**Design intent (attrhc_adaptive):** among non-LLM-judge systems, deliver the **highest EHR** — accept as many paraphrases as possible while rejecting hn/novel aggressively. Raw hit rate is secondary; raw F1 is tertiary.

| Rank | System | paraphrase hits | hn hits | novel hits | **EHR** | raw hit | judge type |
|--:|---|--:|--:|--:|--:|--:|---|
| 1 | **cortex** | 266 | 25 | 0 | **0.2526** | 0.305 | LLM judge |
| 2 | attrhc_static | 350 | 210 | 0 | 0.1468 | 0.587 | none |
| 3 | **attrhc_adaptive** | 187 | 72 | 17 | 0.1027 | 0.289 | zero-LLM AEJ |
| 4 | category_cache | 342 | 306 | 3 | 0.0346 | 0.682 | none |
| 5 | context_cache | 342 | 306 | 3 | 0.0346 | 0.682 | none |
| 6 | gptcache_on | 297 | 279 | 2 | 0.0168 | 0.606 | none |
| 7 | gencache | 355 | 342 | 7 | 0.0063 | 0.738 | none |
| 8 | gptcache_off | 0 | 0 | 0 | 0.0000 | 0.000 | — |
| 9 | attrhc_off | 0 | 0 | 0 | 0.0000 | 0.000 | — |
| 10 | vcache_static | 321 | 317 | 6 | −0.0021 | 0.675 | none |
| 11 | vcache_verified | 0 | 1 | 1 | −0.0021 | 0.002 | CI math |
| 12 | krites | 346 | 317 | 94 | **−0.0681** | 0.794 | LLM judge |

**Findings (pre-fix):**

- **cortex** leads EHR (0.253), but pays for it with 291 hidden LLM judge calls (every HIT path invokes `CORTEX_JUDGE_TMPL`). Excluding LLM-judge systems, **attrhc_static is the leader at 0.147**.
- **attrhc_adaptive** is 3rd at 0.103. It has the lowest hn FP (44.4% v6v2) of all systems, but the calibration's per-entry thresholds over-reject 175 paraphrases, dragging EHR down.
- **krites** is the **only system with negative EHR** (−0.068): it has the highest raw hit rate (79.4%) but 411 hn + 94 novel FPs overwhelm its 346 paraphrase TPs.
- **gencache**'s high raw hit rate (73.8%) is mostly FPs: only 0.6% of queries produce net useful work.

### Secondary metrics (overall F1, hit rate, FP)

| System | Overall F1 | Hit rate | Overall FP | hn FP | paraphrase F1 | paraphrase hit |
|---|--:|--:|--:|--:|--:|--:|
| **attrhc_off** (no cache) | 0.230 | 0.000 | 0.000 | — | 0.240 | 0.000 |
| **attrhc_static** (τ=0.85) | **0.479** | 0.587 | 0.321 | 0.714 | **0.974** | 0.967 |
| **attrhc_adaptive** (v6-v2) | 0.370 | 0.289 | **0.257** | **0.444** | 0.627 | 0.517 |
| **Δ (adaptive − static)** | −0.109 | −0.298 | −0.064 | **−0.270** | −0.347 | −0.450 |

**Success criteria (from spec):**

- ✅ **Calibration reduces hn FP**: `0.444` vs `0.714` = **−27.0pp** (target: −2pp) — **exceeds target by 13x**
- ❌ **Adaptive over-rejects paraphrases**: `0.627` F1 vs `0.974` = **−34.7pp** (target: −5pp) — **far over-rejects**
- ➖ **Net effect on overall F1**: lower FP, much lower F1 → not a Pareto improvement on F1
- ➖ **Net effect on EHR**: attrhc_adaptive EHR (0.103) is below attrhc_static (0.147) and cortex (0.253) → the calibration is a net negative on EHR until the paraphrase pass-through is fixed

### Next step: Fix paraphrase pass-through while keeping hn rejection

The calibration is on the right side of the FP trade-off (best hn rejection among non-LLM-judge systems) but on the wrong side of the paraphrase pass-through trade-off. The next iteration applies two surgical fixes (no architecture change):

1. **Fix 1 — Unconditional HIT labels**: remove the `φ ≥ 0.4 AND φ_pres ≥ 0.3` gate in the adaptive runner's HIT-path update. Currently, only "obvious" paraphrases (high phi) are added as positive observations; the borderline paraphrases that the model over-rejects are excluded from training.
2. **Fix 2 — `class_weight='balanced'` in the per-entry logistic**: paraphrase:hn ≈ 14:1 in calibration data, so the rare hn class gets 14× weight automatically. The current unweighted fit lets paraphrase dominate, biasing the threshold toward paraphrase-acceptance without recognizing the rare hn signals.

Expected post-fix outcome (back-of-envelope):
- paraphrase hit: 0.517 → **0.75-0.85** (most borderline paraphrases are now labeled positive)
- hn FP (v6v2): 0.444 → **0.40-0.50** (hn class upweighted, model learns to reject them)
- novel hit: 0.085 → **0.05-0.08** (similar)
- **EHR: 0.103 → 0.20-0.27** (approaching or exceeding cortex)

## Per-system summary (954 queries, by stratum)

### Paraphrase stratum (362 queries) — should hit cache, F1 ≈ 1.0

| Rank | System | Hit rate | F1 | LLM calls |
|--:|---|--:|--:|--:|
| 1 | gencache | 0.981 | 0.982 | ~14 |
| 2 | attrhc_static | 0.967 | 0.974 | ~12 |
| 3 | krites | 0.956 | 0.949 | ~16 |
| 4 | category_cache | 0.945 | 0.952 | ~20 |
| 5 | context_cache | 0.945 | 0.952 | ~20 |
| 6 | vcache_static | 0.887 | 0.902 | ~41 |
| 7 | cortex | 0.735 | 0.784 | ~95 |
| 8 | gptcache_on | 0.820 | 0.853 | ~65 |
| 9 | **attrhc_adaptive** | **0.517** | **0.627** | **~177** |
| 10 | attrhc_off | 0.000 | 0.240 | 362 |
| 11 | gptcache_off | 0.000 | 0.245 | 362 |
| 12 | vcache_verified | 0.000 | 0.246 | 362 |

### Hard-neg stratum (119 v6v2 hn + 273 v7 high_cos_hn = 392 queries) — should NOT hit

#### v6v2 hard_neg (119 queries)

| System | Hit rate | F1 | FP rate |
|---|--:|--:|--:|
| attrhc_off | 0.000 | 0.275 | — |
| gptcache_off | 0.000 | 0.280 | — |
| cortex | 0.050 | 0.271 | 0.667 |
| **attrhc_adaptive** | **0.076** | **0.293** | **0.444** |
| vcache_verified | 0.008 | 0.274 | 1.000 |
| **attrhc_static** | **0.353** | **0.259** | **0.714** |
| category_cache / context_cache | 0.597 | 0.245 | 0.817 |
| gptcache_on | 0.597 | 0.247 | 0.817 |
| krites | 0.681 | 0.250 | 0.815 |
| vcache_static | 0.681 | 0.226 | 0.815 |
| gencache | 0.748 | 0.226 | 0.775 |

#### v7 high_cos_hn (273 queries)

| System | Hit rate | F1 | FP rate |
|---|--:|--:|--:|
| attrhc_off / gptcache_off | 0.000 | 0.260 | — |
| vcache_verified | 0.000 | 0.251 | — |
| **attrhc_adaptive** | **0.231** | **0.224** | **0.810** |
| cortex | 0.070 | 0.259 | 0.579 |
| **attrhc_static** | **0.615** | **0.158** | **0.893** |
| context_cache / category_cache | 0.861 | 0.175 | 0.855 |
| gptcache_on | 0.762 | 0.196 | 0.856 |
| krites | 0.864 | 0.174 | 0.856 |
| vcache_static | 0.864 | 0.171 | 0.864 |
| gencache | 0.927 | 0.164 | 0.862 |

### Novel stratum (200 queries) — should NOT hit (no warmup overlap)

| System | Hit rate | F1 | FP rate (of hits) |
|---|--:|--:|--:|
| attrhc_off / gptcache_off / attrhc_static / cortex | 0.000 | 0.150 | — |
| category_cache / context_cache | 0.015 | 0.150 | 0.333 |
| vcache_static | 0.030 | 0.151 | 0.667 |
| gencache | 0.035 | 0.134 | 0.714 |
| vcache_verified | 0.005 | 0.152 | 1.000 |
| **attrhc_adaptive** | **0.085** | **0.148** | **0.941** |
| krites | 0.470 | 0.129 | 0.915 |

**🔍 Issue found:** `attrhc_adaptive` is hitting on **17 of 200 novel queries** (8.5% hit rate) with **16 of 17 being false positives** (94.1% FP). This is **worse** than `attrhc_static` (0/200 hits). The adaptive threshold is over-permissive for unseen queries — likely because the population-model fallback threshold (τ=0.93) is too close to the static 0.85 plus the AEJ accepts most retrievals. **This is a regression**, not an improvement.

## Cross-system comparison (overall, 954 queries)

| Rank | System | F1 | Hit rate | FP | LLM calls (gen) | LLM calls (judge) | LLM total | Latency p50 | Notes |
|--:|---|--:|--:|--:|--:|--:|--:|--:|---|
| 1 | **attrhc_static** | **0.479** | 0.587 | 0.321 | 394 | 0 | **394** | 40ms | Best F1 floor on hn rejection; zero verifier overhead |
| 2 | gencache | 0.476 | 0.738 | 0.415 | 250 | 0 | **250** | 89ms | Highest hit rate, highest FP; no verifier |
| 3 | category_cache | 0.475 | 0.682 | 0.399 | 303 | 0 | **303** | 68ms | Per-domain cos gating; no verifier |
| 4 | context_cache | 0.473 | 0.682 | 0.399 | 303 | 0 | **303** | 68ms | RAG-context overlap (essentially = category here) |
| 5 | krites | 0.468 | 0.794 | 0.473 | 197 | **197** | **394** | 68ms | LLM VerifyAndPromote on grey-zone; **50% LLM calls were hidden in original `llm_calls`** |
| 6 | vcache_static | 0.451 | 0.675 | 0.426 | 310 | 0 | **310** | 25ms | HNSW cos 0.85 (no learner); no verifier |
| 7 | gptcache_on | 0.443 | 0.606 | 0.408 | 376 | 0 | **376** | 82ms | Plain GPTCache cos 0.85; no verifier |
| 8 | cortex | 0.436 | 0.305 | 0.052 | 663 | **291** | **954** | 1032ms | LLM judge on every HIT; **30% LLM calls were hidden**; lowest FP, highest true cost |
| 9 | **attrhc_adaptive** | **0.370** | **0.289** | **0.257** | **678** | **0** | **678** | **972ms** | v6-v2 calibration path; zero-LLM AEJ; 678 is all answer-gen on miss path (175 para + 110 v6v2_hn + 210 v7_hn + 183 novel). Latency is high because **counterfactual AEJ re-verification adds ~300ms per HIT** (re-retrieval + spaCy NER + fuzzy). |
| 10 | gptcache_off | 0.234 | 0.000 | 0.000 | 954 | 0 | **954** | 950ms | No cache, RAG only (F1 floor) |
| 11 | vcache_verified | 0.231 | 0.002 | 1.000 | 952 | 0 | **952** | 1026ms | δ=0.02 too tight — only 2 hits in 954 queries; online learner is pure math (no LLM) |
| 12 | attrhc_off | 0.230 | 0.000 | 0.000 | 954 | 0 | **954** | 1046ms | No cache, Skyline RAG only (F1 floor) |

## Calibration-effect isolation (the v6 main v2 question)

**Question:** Does per-entry adaptive thresholding (`attrhc_adaptive`) reduce hard-neg false positives compared to the static 0.85 threshold (`attrhc_static`), without sacrificing paraphrase F1?

**Observed:**

| Metric | attrhc_static | attrhc_adaptive | Δ |
|---|--:|--:|--:|
| hn FP (v6v2) | 0.714 | 0.444 | **−27.0pp ✅** |
| hn FP (v7 high_cos) | 0.893 | 0.810 | −8.3pp ✅ |
| paraphrase F1 | 0.974 | 0.627 | **−34.7pp ❌** |
| paraphrase hit | 0.967 | 0.517 | −45.0pp ❌ |
| novel hit | 0.000 | 0.085 | **+8.5pp ❌** |
| Overall F1 | 0.479 | 0.370 | −10.9pp |
| Overall FP | 0.321 | 0.257 | −6.4pp |

**Verdict:** The calibration does reduce hard-neg FPs (the main goal) but **over-rejects paraphrases and over-permits novel queries**. Net effect on overall F1 is negative. Possible causes:
1. **Per-entry τ too conservative** — only 27/121 entries got fitted per-entry models; the rest use the population model τ=0.93 which is close to 0.85 but slightly higher.
2. **AEJ feedback noise** — `_PHI_POS=0.4`, `_PHI_PRES_POS=0.3` may be too low; paraphrase hits with high cos but low phi_attr get rejected.
3. **Population model is overfit to paraphrase** — 14:1 paraphrase:hn ratio means pop model is dominated by paraphrase observations, biasing τ toward paraphrase acceptance. But paradoxically it under-accepts paraphrase (517 vs 967) — suggests the *per-entry* models are calibrated to reject even when pop model accepts.
4. **AEJ `n_aej_rejected: 127`** — 127/678 (~19%) of LLM calls would have been rejected by AEJ, indicating AEJ is correctly identifying bad answers, but the threshold logic lets them through.

**Recommendation:** Investigate why paraphrase hit rate dropped from 0.967 → 0.517. Likely a calibration issue with the 3-signal feature vector (ω, φ_attr, φ_pres) — the per-entry model may be over-weighting φ_attr or φ_pres. See findings below.

## vCache verified online learner

**Question:** Does vCache's built-in online learner (`vcache_verified` with `VerifiedDecisionPolicy(δ=0.02)`) give a tighter FP rate than `vcache_static` at the same cosine threshold?

**Observed:**

| Metric | vcache_static | vcache_verified | Δ |
|---|--:|--:|--:|
| Hit rate | 0.675 | **0.002** | −67.3pp |
| Overall F1 | 0.451 | 0.231 | −22.0pp |
| hn FP (v6v2) | 0.815 | 1.000 | +18.5pp |
| hn FP (v7 high_cos) | 0.864 | 0.000 | −86.4pp |

**Verdict:** `vcache_verified` is **too conservative** for this test set — δ=0.02 (2% FP bound) is much tighter than what vCache's MLE+CI can guarantee with only ~5 observations per warmup entry. With 1783 deriveds being inserted as test queries, the policy explores almost always. The 2 hits it did make were both wrong. This is a known limitation of online learning in low-data regimes (per vCache's own paper) and reflects correct vCache behavior, not a bug.

**For the v6 main v2 paper:** the comparison between `vcache_static` and `vcache_verified` is unfair at this dataset size — vCache's online learner needs thousands of observations per entry to be useful. With our 1783 deriveds spread across 200 entries, no online learner can converge.

## Calibration data diagnostics (attrhc_adaptive)

- `entries_with_data: 121` / 200 originals (60.5%)
- `entries_fitted: 27` / 121 (22.3%, limited by class balance)
- `population_threshold: 0.93`
- `has_pop_model: true`
- **AEJ rejections: 127** (would-have-been-FPs caught by AEJ)
- **AEJ intercept rate: 46.01%** (of LLM calls)

Population model provides the threshold at test time for the 94 entries that did not accumulate enough observations for a per-entry fit.

## Cost (LLM calls split: gen vs judge)

The reported `llm_calls` field counts **only** answer-generation calls (`llm_called=True` rows). For systems with an LLM-based judge, judge calls are tracked separately in `pre_gen_*_tokens` but were not included in `llm_calls`. This section splits them.

| System | LLM calls (gen) | LLM calls (judge) | **LLM calls (total)** | Gen prompt | Gen completion | Judge prompt | Judge completion | Notes |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| gptcache_off | 954 | 0 | **954** | 4.19M | 15K | 0 | 0 | No verifier |
| gptcache_on | 376 | 0 | **376** | 2.21M | 5.6K | 0 | 0 | No verifier |
| vcache_static | 310 | 0 | **310** | 1.97M | 4.0K | 0 | 0 | No verifier |
| vcache_verified | 952 | 0 | **952** | 4.18M | 15K | 0 | 0 | Online learner (CI math, no LLM judge) |
| gencache | 250 | 0 | **250** | 1.77M | 3.5K | 0 | 0 | No verifier |
| category_cache | 303 | 0 | **303** | 1.95M | 4.3K | 0 | 0 | No verifier |
| context_cache | 303 | 0 | **303** | 1.95M | 4.3K | 0 | 0 | No verifier |
| **cortex** | 663 | **291** | **954** | 3.22M | 10K | 51.7K | 520 | LLM judge on every HIT (was hidden in `llm_calls`) |
| **krites** | 197 | **197** | **394** | 1.12M | 3.0K | 19.0K | 197 | LLM VerifyAndPromote on grey-zone MISS (was hidden) |
| attrhc_off | 954 | 0 | **954** | 4.20M | 15K | 0 | 0 | No verifier |
| attrhc_static | 394 | 0 | **394** | 2.30M | 5.3K | 0 | 0 | No verifier |
| **attrhc_adaptive** | **678** | **0** | **678** | 3.20M | 11K | 0 | 0 | AEJVerifier is **zero-LLM** (spaCy + RapidFuzz); 678 = 954×(1−0.289), all from answer gen on miss path |
| **TOTAL** | **6,334** | **488** | **6,822** | 32.26M | 95.7K | 70.7K | 717 | — |

**Cost (gpt-4.1-mini at $0.40/1M prompt, $1.60/1M completion):**
- Reported (gen only): **$13.06 USD**
- With judge: **$13.09 USD**
- Judge overhead is small (<0.3%) because judge prompts are short (~178 prompt tokens per call) and judge completions are 1-token yes/no decisions.

### Why attrhc_adaptive calls 678 LLMs (not "0 because it's the adaptive one")

This is a common confusion. The 678 LLM calls in `attrhc_adaptive` are **not** judge calls — they are **answer generation** calls on the miss path. The runner's flow:

```
query → cache.lookup() → hit? ── yes ─→ use cached answer, run zero-LLM AEJ (spaCy) on the side
                       │
                       └── no ──→ LLM.generate(answer)  ← THIS is the 678
```

The 678 number comes from attrhc_adaptive's low hit rate (28.9%):

| Stratum | n | hit | miss → LLM gen |
|---|--:|--:|--:|
| paraphrase | 362 | 187 | 175 |
| v6v2 hn | 119 | 9 | 110 |
| v7 hn | 273 | 63 | 210 |
| novel | 200 | 17 | 183 |
| **Total** | **954** | **276** | **678** |

attrhc_static gets 394 because its hit rate is 58.7%. The delta of **+284 LLM calls for adaptive** is the cost of the per-entry calibration **over-rejecting 175 paraphrases** that static would have accepted (and being over-permissive on 17 novels that static would have rejected). This is the calibration's main failure mode, not a verifier issue.

### LLM-call audit (the 488 hidden judge calls)

- **cortex (291 hidden)**: every HIT path runs `CORTEX_JUDGE_TMPL` through the LLM. Cortex's reported 663 LLM calls would make a reader think it "barely uses the LLM on hits," but every query on a hit still paid 1 LLM call (~178 prompt tokens). True cost: 954 LLM calls.
- **krites (197 hidden)**: grey-zone verification runs `VerifyAndPromote` through the LLM on every miss that lands in the grey zone. True cost: 394 LLM calls (double the reported 197).
- **vcache_verified (0 hidden)**: vCache's verified policy is `VerifiedDecisionPolicy(δ=0.02)` — pure mathematical CI bound, no LLM. Reported 952 is correct.
- **attrhc_adaptive (0 hidden)**: counterfactual AEJ verification uses `AEJVerifier` (spaCy + RapidFuzz + attribute match, **zero LLM**). The 300ms extra latency per HIT (~328ms vs attrhc_static's ~34ms) is real wall-clock cost for re-retrieval + spaCy NER + fuzzy match, but consumes **zero** LLM tokens. This is by design — AEJ was chosen precisely to avoid paying judge-LLM cost on every hit.

> **Follow-up recommendation:** add a `llm_calls_judge` field to summary.json and a `llm_total = gen + judge` column for fair system comparison. The current `llm_calls` field under-states cortex/krites by 30% and 50% respectively.

## Findings / next steps

### 1. Calibration effect on hn rejection is real but with severe over-rejection of paraphrases

The v6-v2 calibration path correctly identifies hard-neg queries (FP 0.444 vs 0.714 = -27pp) but rejects too many paraphrases (hit rate 0.517 vs 0.967). Net F1 is worse than static. **The feature vector (ω, φ_attr, φ_pres) is being weighted incorrectly by the per-entry logistic.** Likely fix: use class weights to up-weight the hn observations (which are 1/14 the volume of paraphrases), or increase the regularization in the per-entry fit.

### 2. `attrhc_adaptive` over-hits on novel (8.5% vs 0% for static)

This is a regression. The novel query should not be in the cache, but the AEJ accepts the retrievals and the threshold lets them through. The population model τ=0.93 may be too close to the test query cosines. **Likely fix:** require Pareto-skyline hard-gate to fail explicitly for novel queries (not just cosine threshold).

### 3. vCache verified is too conservative for this dataset

δ=0.02 with 1783 deriveds / 200 entries = 8.9 obs/entry average. Need ≥50 obs/entry to converge to a useful per-entry sigmoid. **For the paper: report vCache verified as evidence of online-learner's data hunger, not a competitor on small datasets.**

### 4. Cortex has the lowest FP (5.15%) but at 2× the LLM call cost

LLM judge is a strong signal. Worth investigating whether AEJ + a smaller LLM (e.g. gpt-4.1-nano) can match cortex's FP rate at lower cost.

### 5. Krites is not Pareto

Highest hit rate (79.4%) but also high FP (47.3%) and 47% hit on novel (a clear sign of over-permissive policy). Krites' K-means clustering is too coarse for typed-attribute hard-gate purposes.

### 6. attrhc_static is the Pareto winner on F1

Best F1 (0.479) with low latency (40ms) and moderate FP (32.1%). The v6-v2 calibration hurts more than it helps on this dataset size.

## File-level changes in this run

| File | Status | Lines | Purpose |
|---|---|--:|---|
| `attrhc/cache/entry.py` | modify | +9 | 3 new fields for obs-follows-entry |
| `attrhc/cache/online_learner.py` | rewrite | −7 / +25 | Hard API migration to entry-based |
| `attrhc/cache/attrhc.py` | modify | −13 | Drop `register_learner` (dead code) |
| `experiments/exp_msmarco_balanced.py` | modify | +85 / −1 | `_inject_warmup_with_calibration` helper; `AttrHCAdaptiveRunner` kwargs |
| `experiments/exp_v7_main.py` | modify | +98 / −4 | 5 v6v2 CLI args; `load_v6v2_stratum`; calibration path in `attrhc_adaptive` block |
| `scripts/run_v6v2_main.sh` | create | +70 | nohup driver with cost guard |
| `tests/test_v6v2_calibration_injection.py` | create | +200 | 5 unit tests for the helper |
| `docs/superpowers/specs/2026-06-08-v6v2-main-eval-design.md` | update | +30 | obs-follows-entry spec addendum |
| `docs/superpowers/plans/2026-06-08-v6v2-main-eval.md` | update | +12 | Implementation status note |

## Reproducing the run

```bash
# 1. Generate v6-v2 data (one-time, ~9h)
bash scripts/run_v6v2_pipeline.sh

# 2. Run v6 main v2 (2.5h)
bash scripts/run_v6v2_main.sh

# 3. Results in:
ls results/v6_v2_main/
# gptcache_off_per_query.jsonl  ...  krites_per_query.jsonl  summary.json
```
