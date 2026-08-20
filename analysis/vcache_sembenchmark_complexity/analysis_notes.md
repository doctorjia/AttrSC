# SemBenchmarkLMArena complexity analysis notes

## Report spine

- Question: how many benchmark queries are complex/decomposable?
- Primary answer: 30,310 of 63,796 prompt rows (47.5%); 1,708 of 3,500 semantic classes (48.8%).
- Denominators: all Parquet prompt rows and all `ID_Set` semantic classes.
- Primary method: local qwen3.5:9b semantic adjudication of the minimum-id canonical prompt per class, temperature zero, validated JSON, propagated to class variants.
- Sensitivity: explicit structural rules estimate 31,308 rows (49.1%); broad rules including multiple typed entities/conditions estimate 41,674 rows (65.3%).
- Caveat: labels are model-assisted analytical judgments, not human gold annotations.

## Technical-report structure mapping

- Title: report title block.
- Technical summary: `technical_summary`.
- Key findings with visual evidence: `category_finding`, `category_chart`, and `category_table`.
- Scope, data, and definitions: `scope_definitions`.
- Methodology: `methodology`.
- Limitations and robustness: `sensitivity_finding`, `method_chart`, and `limitations`.
- Recommended next steps: `next_steps`.
- Further questions: `further_questions`.

## Chart map

| Segment | Question | Family / type | Fields | Supported claim | Palette policy | Delivery |
|---|---|---|---|---|---|---|
| Category composition | How are all query rows distributed across exclusive complexity categories? | Comparison / horizontal bar | `category`, `query_share`; tooltips retain `queries`, `classes`, `mean_confidence` | Multi-step requirements and multiple conditions drive most complex rows | Single-root preferred; renderer defaults, direct labels | Native report chart in `report.html` |
| Method sensitivity | How does complex-query share change under alternative definitions? | Comparison / horizontal bar | `method`, `complex_query_share`; tooltips retain counts | Semantic and explicit structural estimates converge in aggregate; broad typed-condition rules are higher | Single-root preferred; renderer defaults, direct labels | Native report chart in `report.html` |

## Data-quality and analytical QA

- Parquet metadata and projected read both return 63,796 rows.
- `id` is unique and complete; `prompt` has no nulls.
- `ID_Set` contains 3,500 classes; class sizes range from 1 to 24 with median 20.
- Raw prompt text is not unique (56,438 distinct strings; 56,067 after whitespace normalization), so text uniqueness is not used as a denominator.
- The repository loader stub documents fields such as `text`, `task`, and `output_format`, but the Parquet schema uses `prompt` and lacks those fields. The Parquet schema is authoritative for this analysis.
- Semantic adjudication contains exactly one validated result for every `ID_Set` from 1 to 3,500.
- Manual sample inspection covered every semantic category and both semantic/rule disagreement directions. Observed ambiguity centers on implicit code-generation subtasks, multi-step reasoning versus one atomic calculation, and whether format/creative constraints are independently substantive.
- 149 classes / 2,449 prompt rows have semantic confidence below 0.8.
- Semantic and explicit structural methods agree on 64.2% of prompt-row weight; similar aggregate totals do not imply row-level interchangeability.

## Artifact QA

- `complexity_analysis.ipynb` executed successfully through all three code cells using the local Python kernel.
- Portable report validation and packaging passed.
- Portable report verification status is `structural_only` because no compatible Chromium executable was installed. Exact payload equality, runtime roots, and semantic fallback roots passed; browser interaction, overflow, and viewport QA did not run.
