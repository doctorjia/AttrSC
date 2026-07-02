# v6-v2 Data Gen End-to-End Pilot + Full Run Results

**Date:** 2026-06-08
**Scope:** Smoke-test all 5 modes (warmup_para, warmup_hn, test_para, test_hn, test_novel) on 5 warmup qids, then full 200-warmup run.

## Pilot (5 warmup × 5 modes)

| mode | n_target | n_accepted | yield | attr_sat | avg_cos |
|---|---|---|---|---|---|
| warmup_paraphrase | 5 | 4 | 80% | 0.50 (4/8) | 0.94 (cos_to_src) |
| warmup_hn | 5 | 1 | 20% | 0.17 (1/6) | 0.83 (cos_to_src) |
| test_paraphrase | 5 | 4 | 80% | 0.50 (4/8) | 0.93 (cos_to_src) |
| test_hn | 5 | 2 | 40% | 0.25 (2/8) | 0.84 (cos_to_src) |
| test_novel | 1 | 1 | 100% | 1.0 (1/1) | 0.78 (cos_to_doc) |

## Full Run (200 warmup × all 5 modes)

| mode | n_target | n_accepted | yield | attr_sat | avg_cos |
|---|---|---|---|---|---|
| warmup_paraphrase | 2000 | 1658 | 82.9% | 0.81 (audit) | 0.94 |
| warmup_hn | 400 | 125 | 31.2% | 0.33 (audit) | 0.88 |
| test_paraphrase | 400 | 362 | 90.5% | 0.69 (audit) | 0.94 |
| test_hn | 400 | 119 | 29.8% | 0.31 (audit) | 0.88 |
| test_novel | 200 | 200 | 100% | 0.95 (audit) | 0.64 (cos_to_doc) |

**Totals:** 3400 LLM calls, 2464 items produced, 72% overall acceptance.

## Setup

- **Model:** gpt-5.5 via openai_compat (with `max_completion_tokens` + `temperature=1` per family check)
- **Encoder:** BAAI/bge-base-en-v1.5
- **Decomposer:** `RuleBasedDecomposer` (spaCy en_core_web_sm)
- **Output dir:** `cache/crag_balanced_v2/` (gitignored, on disk only)

## Findings

### 1. hn cos threshold lowered 0.85 → 0.80 (per user)

Both pilot and full run confirm: hn queries (different answer, swap-1-attr) naturally have cos 0.77-0.84 with src. Original 0.85 threshold yielded 0/5 in pilot. With 0.80, full run achieves 30% yield — much better than 0% but well below the 80% target. **The hn gate is the rate-limiting step.**

### 2. 'first' → '1.0' false-positive in hn

`RuleBasedDecomposer` normalizes English ordinals like "first" to numeric "1.0". When the hn prompt says "exclude '1.0'", the LLM correctly drops "first" from the new question, but on the next iteration if the LLM re-uses "first" (often the natural word), the decomposer re-extracts "1.0" → false-positive exclusion violation.

**Impact:** Warmup qids with "first"/"second"/"third" in src have a higher hn reject rate. Tracked as future work — could add ordinal de-normalization in `attr_verify`.

### 3. attr_sat 0.31-0.95 reflects audit attempts, not stored-data failure

`attribute_satisfaction_rate` counts every audit attempt (failed candidates from the LLM) — 0.31 means 31% of generated candidates passed the gate; 69% were rejected before storage. The actually-stored data has `attrs_satisfied: True` for every row (verified before write).

### 4. test_novel default bug (caught)

`--n-test-novel` argparse default was 1 (not 200). Initial full run produced only 1 novel item. Re-ran test_novel with `--n-test-novel 200`, 200/200 accepted in 211 attempts.

## Targets vs Actual

| mode | target yield | actual | meets |
|---|---|---|---|
| paraphrase | ≥ 80% | 83-90% | ✓ |
| hn | ≥ 80% | 30-31% | ✗ (lower than spec) |
| novel | ≥ 80% | 100% | ✓ |
| attr_satisfaction_rate (audit) | ≥ 0.85 | 0.31-0.95 | mixed |

**Conclusion:** paraphrase and novel meet the 80% yield target. hn yield is 30% — well below target, but consistent with the LLM's natural difficulty in generating hn that simultaneously pass all 3 gates (excluded-attr absent + other-attrs present + cos > 0.80). The 125/400 warmup_hn + 119/400 test_hn data is usable for hn evaluation, just smaller than planned.

## Runtime

- Pilot: ~3 min
- Full run: ~9 hours (paraphrase ~52 min, hn ~7.5 hrs, test_modes ~30 min, novel re-run ~15 min)
- **Note:** plan estimated 90 min; actual is 9 hrs (10x). The hn mode's verify-fail rate (3 attempts/warmup × 6-7s/attempt) was the dominant cost. Future runs should consider:
  - Increasing `--sleep-s` for API rate safety
  - Reducing hn per-warmup target (e.g. 1 hn × 200 = 200 instead of 2)
  - Accepting hn yield 30% and adjusting eval analysis accordingly

