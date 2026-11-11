# vCache with LLM feedback, seed 42

This experiment runs the full 42,580-query AnswerReuse-Arena population from an empty
cache, once, in the existing seed-42 PCG64 order. It uses the synchronous
`VCacheOnline` adapter with delta 0.02, two synthetic anchors, and four real
observations before exploitation (six total). There is no fixed-cosine fallback,
eviction, historical warmup, or RAG. It is a new feedback protocol, not an
unchanged streaming-v2 reference result.

On a MISS with a candidate, local `qwen3.5:9b` judges whether the cached answer
can answer the current query relative to the acquired canonical answer. Its
verdict updates the candidate's Bayesian observations. Positive feedback does not
insert a new entry; negative feedback does. A no-candidate MISS inserts without
an observation. An unverified HIT receives no online feedback. The MISS response
is the dataset's canonical answer replay, not a live generator response.

The judge uses temperature zero, thinking disabled, a 131,072-token context,
128 output tokens, and an explicit verdict/reason-code schema. The large context
covers unusually long prompts in this dataset. Input length is checked against
the local tokenizer before a call; evidence is never silently truncated by this
judge client. Invalid/truncated/uncertain output gets at most two attempts. There
is no conversion of errors to negative labels or fallback to answer cosine.
Every attempt and its available native token usage is durably journalled.

Private answer cosine remains the during-stream evaluation proxy, and never
replaces LLM feedback. Once the stream finishes, the supervisor performs fresh
LLM calls for all actual HITs. That audit never changes cache decisions or state.
It uses the same model/rubric, so it is not independent human ground truth.
Offline audit costs are reported separately from online method costs. Token
savings use a counterfactual canonical-generation estimate, not measured live
MISS generation. No theoretical error guarantee is claimed for noisy LLM labels.

Query embeddings and private answer scoring use `qwen3-embedding:8b`, with the
existing stable runtime (microbatch 32, numerical retry 16, context 32,768,
embedding truncation enabled as in streaming-v2). An exact-text SQLite memo is
filled only as texts are requested. It stores current-runtime float32 vectors;
no old vector substitution, offline label preload or cross-trial learned-state
reuse occurs. Logical policy embedding demands and physical service usage are
separate. Embedding memo acceleration changes runtime and must be disclosed when
comparing latency with the original uncached implementation.

## Running

From the repository root using the existing `/root/miniforge3/bin/python`:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_vcache_llm_judge.py prepare \
  --directory results/vcache_llm_judge_seed42_20261028_formal
python scripts/run_vcache_llm_judge.py launch \
  --directory results/vcache_llm_judge_seed42_20261028_formal
```

`launch` detaches a supervisor. It starts one worker and retries a failed worker
at most twice, resuming the latest committed checkpoint. Configuration, source,
model digests, native implementation and relevant package versions are pinned.
A mismatch refuses to resume. SIGTERM to the supervisor requests a graceful
checkpoint at the next completed event and does not trigger a retry.

For a validation prefix use `run --stop-after N`; it stops at a committed boundary
and can be resumed by calling `run` again. Use a separate directory for validation
so formal caches and observations start fresh. Default checkpoints occur every
500 queries; graceful stops checkpoint immediately after the current event.
Judge attempts lost after the last checkpoint are repeated and still billed.
Incomplete usage receipts remain explicitly unknown, never free.

## Artifacts

- `config.json`: frozen settings, data/order bindings, models and implementation.
- `launcher.json`, `supervisor.json`: detached process and lifecycle state.
- `status.json`: heartbeat, committed progress, current phase and judge usage.
- `events.jsonl`: decisions, candidate provenance/similarity, prior observations,
  eligibility, tau, judge verdict, private score, admissions and cost records.
- `judge.jsonl`: every online attempt and physical token receipt.
- `embeddings.sqlite3`, `embedding-usage.jsonl`: vector memo and physical usage.
- `checkpoints/`: atomic JSON/raw-numeric checkpoints; no pickle.
- `result.json`, `curves.json`: final stream result and 1,000-query curves.
- `hit-audit.jsonl`, `hit-audit-summary.json`: post-run LLM assessment of HITs.
- `run.log`: worker/supervisor output.

A final stream result requires all 42,580 committed requests; a final LLM hit
report additionally requires every HIT to have an audit record. Partial failures
are explicitly labelled. In a failed attempt the evaluator summary may include
a request scored before feedback failed; `committed_requests` and
`checkpoint_cursor` identify the actual completed-update boundary.
