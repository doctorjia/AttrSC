# LmArena Domain × Bad-Bench Severity Breakdown

**Source data**
- Canonical prompts: `data/vCache_SemBenchmarkLmArena/train.parquet` (3,500 classes × 1–24 paraphrases = 63,796 prompts).
- Canonical classification: one representative prompt per `ID_Set` (the one with the minimum `id`, consistent with `analysis/vcache_assumption_audit`).
- Bad-bench flag: `docs/bad_bench_data.xlsx` sheet `Bad_Bench_Data` (2,481 rows).

**Domain assignment**
- Local classifier: `qwen3.5:9b` via local Ollama (`http://localhost:6388`), 21 closed domains, batched 10 prompts per call, temperature 0.
- Each canonical prompt's domain is propagated to every paraphrase in the same `ID_Set`.
- All 3,500 canonical prompts were classified; all 2,481 bad-bench prompt IDs (range 730–83,967) were matched back to a domain (zero unmapped).

## Table — paraphrases per domain × bad-bench severity

| domain | paraphrases total | 高 (high) | 中 (medium) | 低 (low) | bad total | bad rate (%) |
|---|---:|---:|---:|---:|---:|---:|
| arts_entertainment | 10,688 | 379 | 89 | 0 | 468 | 4.38 |
| business_finance_economics | 4,686 | 351 | 51 | 0 | 402 | 8.58 |
| computer_science | 13,604 | 211 | 154 | 0 | 365 | 2.68 |
| open | 3,110 | 214 | 6 | 0 | 220 | 7.07 |
| daily_life | 2,527 | 152 | 20 | 0 | 172 | 6.81 |
| mathematics | 7,242 | 31 | 132 | 0 | 163 | 2.25 |
| education_pedagogy | 1,743 | 118 | 43 | 0 | 161 | 9.24 |
| medicine_health | 2,269 | 116 | 38 | 0 | 154 | 6.79 |
| general_knowledge_trivia | 6,235 | 61 | 82 | 0 | 143 | 2.29 |
| literature_language_linguistics | 1,869 | 38 | 17 | 0 | 55 | 2.94 |
| law_government_politics | 1,680 | 40 | 0 | 0 | 40 | 2.38 |
| philosophy_religion | 1,103 | 10 | 24 | 0 | 34 | 3.08 |
| food_cooking | 748 | 3 | 23 | 0 | 26 | 3.48 |
| engineering | 1,710 | 24 | 0 | 0 | 24 | 1.40 |
| history | 823 | 8 | 12 | 0 | 20 | 2.43 |
| psychology | 921 | 15 | 0 | 0 | 15 | 1.63 |
| sports | 437 | 0 | 14 | 0 | 14 | 3.20 |
| biology | 312 | 4 | 0 | 0 | 4 | 1.28 |
| physics | 1,174 | 1 | 0 | 0 | 1 | 0.09 |
| chemistry | 231 | 0 | 0 | 0 | 0 | 0.00 |
| geography_culture | 684 | 0 | 0 | 0 | 0 | 0.00 |
| **TOTAL** | **63,796** | **1,776** | **705** | **0** | **2,481** | **3.89** |

Note: the "low" column above comes from `Bad_Bench_Data` (zero rows by construction). The xlsx also carries a separate sheet `低严重度_L1_L9` with 10,104 low-severity rows (L1–L9 categories). If those should be folded in, the "low" column becomes the count from that sheet (see appendix below).

## Appendix — Low-severity sheet (`低严重度_L1_L9`) by domain

The low-severity sheet contains 10,104 rows; its prompt-ID range and canonical-prompt mapping are the same as the main bad-bench sheet. Approximate per-domain counts (joined on `prompt ID`):

| domain | L1–L9 total |
|---|---:|
| computer_science | 2,398 |
| arts_entertainment | 1,641 |
| mathematics | 1,168 |
| general_knowledge_trivia | 1,010 |
| business_finance_economics | 585 |
| literature_language_linguistics | 410 |
| daily_life | 335 |
| education_pedagogy | 326 |
| engineering | 302 |
| open | 298 |
| medicine_health | 274 |
| law_government_politics | 249 |
| food_cooking | 211 |
| physics | 186 |
| geography_culture | 169 |
| philosophy_religion | 155 |
| psychology | 122 |
| history | 102 |
| sports | 78 |
| chemistry | 57 |
| biology | 28 |
| **TOTAL** | **10,104** |

## Artifacts

- `/tmp/lm_domains.csv` — 3,500 rows: `id, ID_Set, domain` (canonical only).
- `/tmp/lm_all_prompts_with_domain.csv` — 63,796 rows: every paraphrase with its propagated domain.
- `/tmp/lm_domain_badbench_breakdown.csv` — the main table above.
- `/tmp/classify_domains_batch.py` — reproducible classifier script (qwen3.5:9b, batched 10/call, async concurrency 8).