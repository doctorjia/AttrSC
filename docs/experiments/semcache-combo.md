# SemBenchmarkCombo: AttrSC, Krites and Cortex

This experiment uses the local `data/vCache_SemBenchmarkCombo/train.parquet`
snapshot and the supported no-RAG AttrSC implementation. It does not depend on
the historical packages under `deprecated/`.

## Protocol

- Replay every row once, from an empty cache, in a shared NumPy PCG64 shuffled
  order for each seed. Every method receives the same order. There is no
  capacity limit or eviction.
- Use the supplied 1,024-dimensional `emb_gte` query vectors, normalized in
  float32. This is a bundled-GTE experiment; it does not use the project's
  Qwen query embedding model.
- AttrSC uses `RuleBasedDecomposer` with `en_core_web_sm`, the `typed` hard
  gate, compatible missing attributes, and cosine threshold 0.85.
- Krites uses static/dynamic threshold 0.85, grey-zone lower bound 0.82, and
  a static prefix of 512 requests. Only misses in that prefix enter the static
  cache. Subsequent misses enter the dynamic cache. Verification and any
  additional promotion happen after the current MISS; they cannot turn that
  response into a HIT. Promotions retain the original answer's provenance.
  The repository wrapper appends a promoted entry after the backend entry,
  rather than replacing it. Both have the same query vector, so insertion-order
  ties favor the earlier backend entry in this no-eviction experiment. This
  limitation of the local reimplementation is retained, not silently repaired.
- Cortex uses its wrapper's default cosine threshold 0.9 and verifies every
  candidate above the threshold before serving it.
- Both verification methods call the installed local `qwen3.5:9b`, with
  temperature 0, thinking disabled, a 16-token output limit, and a 32,768-token
  context. Only exact YES/NO verdicts are accepted. An unresolved verdict
  rejects reuse or skips promotion. The model digest is in `protocol.json`.
- A MISS replays `response_llama_3_8b` only after the policy has committed its
  decision. There is no new generation on misses, no retrieval, and no access
  to current reference answers or class labels during lookup or verification.

These are fixed configurations, not configurations calibrated to equal risk.
Their thresholds differ according to the existing wrappers. This experiment
cannot establish which method saves the most tokens at a common quality target.

## Dataset audit and scoring

Use parquet row indices as stable request IDs: the original `id` column is not
unique. Keep repeated prompts and all sources, including the 3,500 singleton
LM Arena classes. The local snapshot contains Amazon sentiment, CommonsenseQA,
and LM Arena, but no e-commerce samples; the README's claimed composition does
not exactly describe this file.

Report two different references:

1. **Class agreement:** a HIT's original answer source has the same
   `(dataset_name, ID_Set)` as the current row. This is a benchmark label proxy,
   not an independent judgment of the actual returned answer.
2. **Replay-answer agreement:** the served answer, after trimming surrounding
   whitespace and case folding, equals the source replay answer. In particular,
   report this on the 24,000 short classification requests. On long-form LM
   Arena answers, exact text agreement is not a semantic validity test.

The distinction matters: 26 classes in this snapshot contain different replay
answers. The classification source outputs are themselves LLM outputs, not
independently verified truth. `classification_replay_agreement` includes MISS
responses, which agree by construction; hit precision uses HIT responses only.

## Implementation and validation

`benchmarks/semcache_combo.py` wraps the existing Cortex and Krites
implementations. It accelerates their nearest-neighbor scan using a cosine
matrix scan, preserving insertion-order ties by rescoring near-ties with the
native scalar operation. AttrSC first excludes vectors farther than its fixed
threshold (with a numerical margin), then invokes the native hard gate and
native selection. A one-query memo also reuses the unchanged spaCy document
between decomposition and insertion. This preserves serving decisions with fixed thresholds and
no eviction or online learning. Below-threshold exposure counters are not
updated or reported.

The regression suite checks native decision parity, hard-gate fallback to a
lower-similarity survivor, tied embeddings, Krites static/dynamic precedence,
promotion provenance, duplicate IDs, conflicting labels, and judge accounting.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q tests/test_semcache_combo.py \
  tests/test_no_legacy_imports.py tests/test_krites_wrapper.py
```

The initial invocation with ambient pytest plugin autoload exited with code
139. The targeted suite passed with plugin autoload disabled. The configured
asynchronous tests are not part of this targeted suite.

## Execution and artifacts

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u -m benchmarks.semcache_combo \
  --output results/semcache_combo_20261107/full \
  --seeds 42 43 44

python scripts/summarize_semcache_combo.py results/semcache_combo_20261107

/root/miniforge3/envs/mvr-cache/bin/python scripts/plot_semcache_combo.py \
  results/semcache_combo_20261107
```

A campaign may instead run those seeds as independent processes, each writing
under `full/seed_<seed>/`. The summarizer accepts both directory layouts. The
2026-11-07 campaign uses three such processes, single-threaded BLAS in each;
its exact launcher, child commands, hardware snapshot, and exit statuses are
saved beside the outputs.

A separate `--limit 1000` pilot validates the live service before full replay;
pilot results must not be substituted for full results. Each output contains
the dataset hash, audit, source-code hashes, package versions, model digest,
actual order, per-request events, judge prompts and token receipts, per-source
metrics, and machine-readable comparison files. The summarizer independently
checks causal provenance, complete/identical permutations, source slices,
promotion counts, judge calls, token reconciliation, and frozen source hashes.
It writes per-seed and mean/standard-deviation CSV files, source breakdowns,
label-versus-answer diagnostics, and `validation.json`. A completed directory is
reused only when its protocol matches exactly. On restart, completed judge
receipts are replayed while cache state is deterministically reconstructed.
Interrupted calls with unknown usage block resumption rather than disappearing
from the accounting.

Timing is accelerated replay time on shared hardware, excludes the precomputed
embedding stage, and is not comparable end-to-end deployment latency. Judge
tokens are measured. Generation tokens, total token savings, and monetary
savings are not measured by this replay.

## Full results, 2026-11-07

All nine runs completed with exit code 0. Each run replayed all 27,500 rows;
the total was 247,500 requests across three methods and seeds 42, 43, and 44.
The frozen parquet SHA-256 is
`7e3238fbd512156b` (prefix; the complete hash is in each protocol).
The 16 targeted regression checks passed, and the first 1,000 AttrSC decisions
and answer origins exactly matched the separate pilot after document memoization
was enabled. Independent trace validation passed for complete permutations,
identical method orders, answers revealed by prior MISS events, promotion
timing, source slices, per-request call/token receipts, and frozen source hashes.

Values below are mean +/- one sample standard deviation over the three orders;
percentage deviations are in percentage points.

| Method | Hit rate (%) | Class agreement among HITs (%) | Classification answer agreement among HITs (%) | Online judge calls/order |
| --- | ---: | ---: | ---: | ---: |
| AttrSC | 11.06 +/- 0.02 | 77.05 +/- 0.26 | 72.20 +/- 0.43 | 0 |
| Krites | 13.96 +/- 0.03 | 78.16 +/- 0.16 | 72.16 +/- 0.16 | 601.0 +/- 29.31 |
| Cortex | 1.69 +/- 0.05 | 62.69 +/- 0.76 | 83.78 +/- 2.07 | 801.0 +/- 14.18 |

Under these fixed settings, Krites reused more answers than AttrSC with similar
classification replay-answer agreement, while AttrSC made no online judge
calls. Cortex reused fewer answers and had higher classification replay-answer
agreement. These are observations about this snapshot and these configurations,
not an equal-risk comparison or independent correctness assessment.

The low overall Cortex class-agreement value needs source context. Every LM
Arena class is a singleton, so every LM Arena HIT is a class mismatch by
definition. LM Arena accounts for about 32.5% of Cortex HITs, versus about 9.3%
for AttrSC and 8.0% for Krites. On Amazon, class agreement is 94.60% for Cortex,
91.18% for AttrSC, and 89.75% for Krites; on CommonsenseQA it is 84.69%, 67.66%,
and 67.19%, respectively. Thus the overall class figure cannot be interpreted
as evidence that Cortex returns less correct answers. Classification exact
agreement also remains a source-answer proxy, since source outputs are not
independently verified truth.

The six verification-enabled runs made 4,206 actual Qwen calls, consuming
1,775,234 input tokens and 8,412 output tokens in total. All calls have complete
receipts and there were zero unresolved verdicts. The maximum measured input
was 6,029 tokens against the configured 32,768-token context; the final model
digest matched the initial digest. Generation was replayed, so these counts
measure online verification only.

Artifacts are under `results/semcache_combo_20261107/`: `aggregate.csv`,
`per_seed.csv`, `by_source_aggregate.csv`, `label_answer_disagreements.csv`,
`validation.json`, the complete event and call ledgers, and vector PDF/SVG
comparison figures with a PNG preview. `frozen_src/`, `runtime_packages.json`,
`hardware.json`, the launcher and child commands preserve reproduction context.
