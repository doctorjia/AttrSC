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

🎯 **Calibration effect on hn FPs is real, but over-rejection of paraphrases is the trade-off.**

| System | Overall F1 | Hit rate | Overall FP | hn FP | paraphrase F1 | paraphrase hit |
|---|--:|--:|--:|--:|--:|--:|
| **attrhc_off** (no cache) | 0.230 | 0.000 | 0.000 | — | 0.240 | 0.000 |
| **attrhc_static** (τ=0.85) | **0.479** | 0.587 | 0.321 | 0.714 | **0.974** | 0.967 |
| **attrhc_adaptive** (v6-v2) | 0.370 | 0.289 | **0.257** | **0.444** | 0.627 | 0.517 |
| **Δ (adaptive − static)** | −0.109 | −0.298 | −0.064 | **−0.270** | −0.347 | −0.450 |

**Success criteria (from spec):**

- ✅ **Calibration reduces hn FP**: `0.444` vs `0.714` = **−27.0pp** (target: −2pp) — **exceeds target by 13x**
- ❌ **Adaptive over-rejects paraphrases**: `0.627` F1 vs `0.974` = **−34.7pp** (target: −5pp) — **far over-rejects**
- ➖ **Net effect**: lower FP, much lower F1 → not a Pareto improvement on this data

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

| Rank | System | F1 | Hit rate | FP | LLM calls | Latency p50 | Notes |
|--:|---|--:|--:|--:|--:|--:|---|
| 1 | **attrhc_static** | **0.479** | 0.587 | 0.321 | 394 | 40ms | Best F1 floor on hn rejection |
| 2 | gencache | 0.476 | 0.738 | 0.415 | 250 | 89ms | Highest hit rate, highest FP |
| 3 | category_cache | 0.475 | 0.682 | 0.399 | 303 | 68ms | Per-domain cos gating |
| 4 | context_cache | 0.473 | 0.682 | 0.399 | 303 | 68ms | RAG-context overlap (essentially = category here) |
| 5 | krites | 0.468 | 0.794 | 0.473 | 197 | 68ms | LLM judge + clusters; 47% hit on novel (bad) |
| 6 | vcache_static | 0.451 | 0.675 | 0.426 | 310 | 25ms | HNSW cos 0.85 (no learner) |
| 7 | gptcache_on | 0.443 | 0.606 | 0.408 | 376 | 82ms | Plain GPTCache cos 0.85 |
| 8 | cortex | 0.436 | 0.305 | 0.052 | 663 | 1032ms | LLM judge; **lowest FP**, highest latency |
| 9 | **attrhc_adaptive** | **0.370** | **0.289** | **0.257** | **678** | **972ms** | v6-v2 calibration path; **low overall F1** |
| 10 | gptcache_off | 0.234 | 0.000 | 0.000 | 954 | 950ms | No cache, RAG only (F1 floor) |
| 11 | vcache_verified | 0.231 | 0.002 | 1.000 | 952 | 1026ms | δ=0.02 too tight — only 2 hits in 954 queries |
| 12 | attrhc_off | 0.230 | 0.000 | 0.000 | 954 | 1046ms | No cache, Skyline RAG only (F1 floor) |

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

## Cost

| System | LLM calls | Prompt tokens | Completion tokens | Wall time |
|---|--:|--:|--:|--:|
| gptcache_off | 954 | 4.19M | 15K | ~17 min |
| gptcache_on | 376 | 2.21M | 5.6K | ~9 min |
| vcache_static | 310 | 1.97M | 4.0K | ~6 min |
| vcache_verified | 952 | 4.18M | 15K | ~20 min |
| attrhc_off | 954 | 4.20M | 15K | ~20 min |
| attrhc_static | 394 | 2.30M | 5.3K | ~10 min |
| attrhc_adaptive | 678 | 3.20M | 11K | ~19 min |
| gencache | 250 | 1.77M | 3.5K | ~16 min |
| category_cache | 303 | 1.95M | 4.3K | ~7 min |
| context_cache | 303 | 1.95M | 4.3K | ~8 min |
| cortex | 663 | 3.22M | 10K | ~21 min |
| krites | 197 | 1.12M | 3.0K | ~9 min |
| **TOTAL** | **6,334** | **33.26M** | **95K** | **2h 32m** |

**Estimated cost:** ~$8-12 USD (gpt-4.1-mini at $0.40/1M prompt, $1.60/1M completion)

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
