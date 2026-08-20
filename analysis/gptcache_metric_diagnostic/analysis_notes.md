# GPTCache metric diagnostic notes

## Report spine

- Question: why does pure semantic similarity appear to have perfect hit accuracy?
- Answer: it does not in the threshold-0.85 run; precision among hits is 99.325%, correct-hit rate is 88.3%, and false-hit rate is 0.6%.
- Population: 2,000 test prompts from 250 sampled classes, one warm prompt and eight tests per class.
- Main drivers of the high conditional precision: generated sibling paraphrases, a restricted 250-class candidate pool, a high threshold with abstention, and class-label rather than answer-text correctness.
- Data-quality caveat: all 12 false hits are between two nearly duplicate river-crossing classes.
- Cross-class audit: 29 of 498,000 cross-class comparisons reach cosine 0.85; they affect 21 queries and involve only classes 586, 1241, and 1987.

## Technical-report structure mapping

- Title: `title`.
- Technical summary: `technical_summary` and `headline_metrics`.
- Key findings with visual evidence: `outcome_finding`, `outcome_chart`, `threshold_finding`, `threshold_chart`, `error_concentration`, and `confusion_table`.
- Scope, data, and definitions: `scope_definitions`, `benchmark_reason`, and `cross_class_testing`.
- Methodology: `methodology`.
- Limitations and robustness: `limitations` plus threshold replay.
- Recommended next steps: `next_steps`.
- Further questions: `further_questions`.

## Chart map

| Segment | Question | Family / type | Fields | Supported claim | Palette policy | Delivery |
|---|---|---|---|---|---|---|
| Request outcomes | What happened to all 2,000 requests? | Comparison / horizontal bar | `outcome`, `share`; tooltip retains `count` | 88.3% correct hits, 0.6% false hits, and 11.1% misses use the same denominator | Single series, direct labels, renderer defaults | Native report chart |
| Threshold sensitivity | How does correct-hit coverage change as threshold rises? | Trend / line | `threshold`, `correct_hit_rate`; tooltips retain hit precision and false-hit counts | Conditional 100% precision is achievable only after coverage collapses | Single series, endpoint labels, renderer defaults | Native report chart |

## Data and analytical QA

- Paper v5 main text describes SemCacheLMArena as a random 60,000-query LM-Arena subset, but Appendix H.2 specifies 3,500 sampled original prompts plus 1–23 GPT-4.1-nano variants per class; the appendix is the construction-level description.
- Local `train.parquet` contains 63,796 rows and 3,500 `ID_Set` classes, with class sizes 1–24 (median 20); 102 classes contain a single row. Thus 60,000 is not the exact row count of the local released artifact.
- The fixed-cache experiment uses 250 classes, 250 warm prompts, and 2,000 held-out test prompts. It is a custom slice and split, not the paper's full online pass over all benchmark samples.
- Recomputed top-1 cosine matching directly from `shared/vectors.npy` and `shared/rows.jsonl`.
- Reproduced 1,766 correct hits, 12 false hits, and 222 misses exactly.
- Unthresholded top-1 class accuracy is 1,985 / 2,000 (99.25%).
- The 12 false hits consist only of class 586 -> 1987 (7) and class 1987 -> 586 (5).
- All 29 cross-class pairs at cosine >= 0.85 belong to five directed class pairs: 586 -> 1987 (8), 1987 -> 586 (8), 586 -> 1241 (7), 1241 -> 1987 (5), and 1987 -> 1241 (1).
- Twenty-one test queries have at least one cross-class candidate at cosine >= 0.85; the same-class warm entry wins for 9 and a cross-class entry wins for 12.
- All 250 cached warm answers are unique, so reverse lookup from returned answer text to class ID did not inflate the score in this run.
- Correct-hit cosine range at threshold 0.85: 0.8503 to 1.0000, median 0.9425.
- False-hit cosine range: 0.9127 to 0.9644, median 0.9382.
- The overlap in score distributions shows that thresholding alone cannot separate this duplicate-label pair.

## Omission and caveat notes

- No independent answer-text judge was run; the report therefore does not claim answer correctness.
- No all-3,500-class replay was run because the existing saved embeddings cover only the selected 250-class slice.
- The report uses a table for the two confusion directions because two points are too sparse for an honest chart.

## Artifact QA

- Canonical artifact validation and portable HTML packaging passed.
- Verification status is `structural_only` because no compatible Chromium executable is installed; payload equality, runtime roots, chart fallbacks, and semantic report structure passed, while browser interaction and viewport QA were not run.
- `cross_class_audit.ipynb` is valid notebook JSON and all code cells execute successfully in order through a stdlib runner. Executed outputs could not be persisted because this environment has Jupyter kernels but lacks `nbconvert`, `nbformat`, and `nbclient`.
