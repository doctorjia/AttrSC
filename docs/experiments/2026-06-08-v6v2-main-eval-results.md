# v6 main v2 — Calibration-aware Evaluation Results

**Date:** 2026-06-09
**Status:** Pending (run PID 1122338 in progress)
**Owner:** sc branch
**Related:**
- [Data Gen Results](2026-06-08-v6v2-data-gen-results.md)
- [Spec](2026-06-08-v6v2-main-eval-design.md)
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
| Calibration (attrhc_adaptive) | 1983-entry warmup with 121/200 originals getting obs; 27 per-entry models fit; pop model τ=0.93 |

## Headline result

*(to fill in after run completes — `attrhc_adaptive` FP on hn vs `attrhc_static` FP on hn)*

## Per-stratum results

### 1. Paraphrase stratum (362 queries)

*(per-system: hit_rate, F1, EM, latency, llm_called, total tokens)*

### 2. Hard-negative stratum (119 v6v2 + 273 v7 = 392 queries)

*(per-system: FP rate, F1, EM — the key calibration-effect measurement)*

### 3. Novel stratum (200 queries)

*(per-system: hit_rate, F1, EM — all should be near 0 hit rate, but F1 is the full-RAG floor)*

## Cross-system comparison

| Rank | System | F1 (paraphrase) | FP (hn) | F1 (novel) | LLM calls (paraphrase) | Notes |
|--:|---|--:|--:|--:|--:|---|
| | | | | | | |
| | | | | | | |

## Calibration-effect isolation (the v6 main v2 question)

**Question:** Does per-entry adaptive thresholding (`attrhc_adaptive`) reduce hard-neg false positives compared to the static 0.85 threshold (`attrhc_static`), without sacrificing paraphrase F1?

**Success criteria (from spec):**
- ✅/❌ `attrhc_adaptive` FP on hn ≤ `attrhc_static` FP on hn − 0.02 (≥ 2pp improvement)
- ✅/❌ `attrhc_adaptive` F1 on paraphrase ≥ `attrhc_static` F1 on paraphrase − 0.05
- ✅/❌ `attrhc_adaptive` ranks top 3 on paraphrase F1, top 5 on hn F1

**Observed:**

## vCache verified calibration (online learner)

**Question:** Does vCache's built-in online learner (`vcache_verified` with `VerifiedDecisionPolicy(δ=0.02)`) give a tighter FP rate than `vcache_static` at the same cosine threshold?

**Observed:**

## Calibration data diagnostics (attrhc_adaptive)

- `entries_with_data: 121` / 200 originals (60.5%)
- `entries_fitted: 27` / 121 (22.3%, limited by class balance)
- `population_threshold: 0.93`
- `has_pop_model: true`
- Population model provides the threshold at test time for the 94 entries
  that did not accumulate enough observations for a per-entry fit.

## Cost

*(LLM tokens + USD cost from per-config summaries)*

## Findings / next steps

*(analysis after run completes)*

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
