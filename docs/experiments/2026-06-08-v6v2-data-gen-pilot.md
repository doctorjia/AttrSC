# v6-v2 Data Gen End-to-End Pilot

**Date:** 2026-06-08
**Scope:** Smoke-test all 5 modes (warmup_para, warmup_hn, test_para, test_hn, test_novel) on 5 warmup qids before committing to the 200-warmup full run.

## Setup

- **Model:** gpt-5.5 via openai_compat (with `max_completion_tokens` + `temperature=1` per family check)
- **Encoder:** BAAI/bge-base-en-v1.5
- **Decomposer:** `RuleBasedDecomposer` (spaCy en_core_web_sm)
- **Output dir:** `/tmp/v6v2_pilot` (gitignored, ephemeral)

## Results

| mode | n_target | n_accepted | yield | attr_sat | avg_cos |
|---|---|---|---|---|---|
| warmup_paraphrase | 5 | 4 | 80% | 0.50 (4/8) | 0.94 (cos_to_src) |
| warmup_hn | 5 | 1 | 20% | 0.17 (1/6) | 0.83 (cos_to_src) |
| test_paraphrase | 5 | 4 | 80% | 0.50 (4/8) | 0.93 (cos_to_src) |
| test_hn | 5 | 2 | 40% | 0.25 (2/8) | 0.84 (cos_to_src) |
| test_novel | 1 | 1 | 100% | 1.0 (1/1) | 0.78 (cos_to_doc) |

**Audit pass rates:**
- paraphrase: 4/8 (50% — LLM generates 1 valid candidate per call, 2/5 warmup had a candidate fail attr-verify)
- hn: 3/14 (21% — most failures: cos < 0.80 OR 'first'→'1.0' false-positive exclusion)
- novel: 1/1 (100% — single example)

## Findings

### 1. hn cos threshold lowered 0.85 → 0.80 (per user)

Pilot data shows hn queries (different answer, swap-1-attr) naturally have cos 0.77-0.84 with src. Original 0.85 threshold yielded 0/5. With 0.80, yield is 1-2/5. **User chose 0.80 as the production threshold**; the data is documented as such.

### 2. 'first' → '1.0' false-positive in hn

`RuleBasedDecomposer` normalizes English ordinals like "first" to numeric "1.0". When the hn prompt says "exclude '1.0'", the LLM correctly drops "first" from the new question, but on the next iteration if the LLM re-uses "first" (often the natural word), the decomposer re-extracts "1.0" → false-positive exclusion violation.

**Impact:** A few warmup qids with "first"/"second"/"third" in src lose ~1 hn attempt. Acceptable for v1.

**Mitigation (YAGNI for now):** could add a de-normalization step in `attr_verify.verify_excluded` that strips the "1.0" → "first" mapping for ordinals. Tracked as future work.

### 3. attr_sat 0.5 for paraphrase is misleading

attr_sat counts every audit attempt (failed candidates) — 4/8 means 4 candidates passed attr-verify, 4 failed. Since n_accepted is 4, the actually-stored data all has `attrs_satisfied: True`. The 4 failures were alternative candidates the LLM offered that the script rejected.

**For the full run, the true attr_sat of the stored data is 100%** — every accepted candidate passes verify. The audit shows rejection rate, not storage failure rate.

## Conclusion

End-to-end wiring is correct. All 5 modes produce items, summary.json and audit files have expected schema. Yields are workable for 200-warmup full run (≈ 1.5-2× the per-mode yield of the pilot due to more LLM attempts per qid and more diverse qid coverage).

**Decision:** proceed to Task 10 full 200-warmup run via `Bash(run_in_background=True)` per v2 spec.
