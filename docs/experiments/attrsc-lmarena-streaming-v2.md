# AnswerReuse-Arena Streaming v2 — protocol, seven adapters and formal runner (P1–P5)

P1 implements a frozen protocol, full-query inventory, three shared query orders,
source provenance checks, and a verifier. P2 implements the shared online engine,
feedback boundary, scorer interfaces, cost ledger and bounded audit output.
P3 adds the six non-MVR method adapters; P4 adds feedback-only MVR online training,
atomic model/index replacement, and failed-update cost accounting. No training
or benchmark scoring is performed by the P1 preparation command. The frozen P1
bundle retains its original phase metadata; P2 identifies its own engine version
and binds results to the P1 protocol and manifest hashes.

P5 adds the isolated-process scheduler, durable boundary checkpoints, frozen-grid
tuning, three-seed aggregation, and the full-population formal campaign. The
campaign directory is `results/attrsc_lmarena_streaming_v2/p5_formal/`.

**Execution status, 2026-10-28 01:15 HKT:** paused at the user's request.
The supervisor and all seven workers have exited. Five of the 21 default runs
are complete; seven interrupted trials passed full checkpoint loading, file
checksums, binding, event-boundary and accounting checks. MVR finished its current
update before stopping at query 26,917, with model/index version 105.
Healthy trials retain 378,713 committed queries (42.35% of the default campaign).
GenCache seed 42 separately retains an 18,000-query checkpoint but has two
unknown-cost LLM calls; it remains failed and cannot be ranked as a formal result.
Its failed attempt and uncommitted event tail are preserved for investigation.
The five completed results and their logs remain unchanged. Source, environments,
model identities and the data bundle are archived with the pause receipt.
Exact per-trial positions and the checked continuation commands are in
[`PAUSED.md`](../../results/attrsc_lmarena_streaming_v2/p5_formal/PAUSED.md).
The saved continuation helper preserves the GenCache seed-42 failure while
preparing the other default jobs; its read-only preflight passed. Both tuning
and default execution remain paused under a persistent user-requested hold.
The earlier continuation receipt remains in
[`RESUMED.md`](../../results/attrsc_lmarena_streaming_v2/p5_formal/RESUMED.md).

## Reproduce P1

From the repository root, with NumPy and PyArrow installed:

```bash
python scripts/prepare_attrsc_lmarena_streaming.py prepare
python scripts/prepare_attrsc_lmarena_streaming.py verify
pytest -q tests/test_prepare_attrsc_lmarena_streaming.py
```

Defaults:

- Protocol: `configs/attrsc_lmarena_streaming_v2.json`.
- Sources: `data/AnswerReuse-Arena/{dataset_manifest.json,train.parquet,semantic_pairs.parquet}`.
- Bundle: `results/attrsc_lmarena_streaming_v2/shared/`.

Preparation refuses an existing output directory. Verify it in place, or use
`prepare --output-dir PATH` for a fresh bundle. `--source-dir` and `--protocol`
allow explicit alternate inputs; changing the population requires an explicitly
different protocol, rather than silently filtering requests.

## Population and labels

| Item | Count / rule |
| --- | --- |
| Full query population | 42,580 exact-unique prompts; every query is retained |
| Queries absent from the semantic pair graph | 11,597; retained in all orders |
| Unique unordered semantic pairs | 256,993 |
| Equivalent / non-equivalent pairs | 61,417 / 195,576 |
| Source pair selection | Query cosine strictly greater than 0.8 |
| Answer equivalence | Answer cosine at least 0.8, Qwen3-embedding:8b, 4096 dimensions |
| Orders | Three independent PCG64 permutations, seeds 42, 43, 44 |

The canonical answer column is named `response_gpt-4.1-nano`, but contains the
original Arena canonical answers. The name does not establish a generating model.
The pair graph is sparse: a missing edge is **unknown**, not a negative label.
P2 must evaluate arbitrary candidate/returned-answer equivalence on demand under
the same answer-cosine rule, including requests absent from the graph. These scores
measure agreement with canonical answers, not independent factual correctness.

P1 verifies source hashes against the existing dataset manifest; exact-unique,
nonempty prompts and answers; ID and source-row mappings; finite pair similarities;
pair uniqueness and labels; all population counts and graph degrees. It does not
regenerate embeddings or re-evaluate the original similarity scores.

## Shared streaming contract

Each method/configuration/seed starts with empty caches, observations and replay,
and freshly initialized task-specific model parameters. Frozen generic pretrained
encoders and LLMs are allowed. External historical QA and task-trained checkpoints
are forbidden. A run consumes each query once and scores from position zero.

The logical order is **decide → score → authorized feedback → update**. Only a
MISS or an explicitly charged verification releases feedback to the method.
Evaluator gold on an unverified HIT remains private. Verification needed to make
the current decision is charged; learning is committed after scoring and affects
subsequent requests. A later correction never converts a recorded MISS into a HIT.
Repeated optimization over acquired replay is allowed and charged; replaying the
test stream as a free warm-up is forbidden.

All seven methods share the same three physical order files. The main experiment
has unlimited entry capacity (`null`), with **no eviction**. Adapters must translate
unlimited capacity explicitly because numeric zero has inconsistent meanings.
Entry count, answer/vector/index/replay/model bytes, peak RAM and VRAM are reported.
A finite-capacity eviction comparison needs a separate protocol.

The manifest and inventory are administrative artifacts. They are not inputs that
may be handed wholesale to an online policy. The P2 runner must expose only the
current query and permitted feedback, retaining answers, graph edges, future query
order and full-dataset statistics behind the evaluator boundary.

## Frozen reference variants and online adapters

“Reference defaults under the streaming protocol” is the default result label;
it does not claim all methods run unmodified upstream code.

| Method | Reference parameters / adaptation |
| --- | --- |
| AttrSC | Existing typed hard gate with fixed cosine 0.85; not the closed-form tau path |
| GPTCache | Existing local SemanticCache, cosine 0.85 |
| Cortex | Existing wrapper, cosine 0.85 |
| Krites | Cosine 0.85, grey-zone width 0.03; static entries from actual MISS answers in the first 512 scored requests, then freeze; later dynamic cache |
| GenCache | Prompt similarity 0.8, output similarity 0.75, minimum 4 examples, validation 0.5, up to 3 reflections; charge all construction calls |
| vCache | Delta 0.02; 2 synthetic anchors + 4 real observations; no fixed-cosine fallback; native conditional insertion |
| MVR-Cache-online | Same observation gate; frozen BGE-base-en-v1.5, 768 dimensions, max 8 segments, candidate k=10, mix_fullcos; fresh task actor/calibrator |

The observation prerequisite applies to an entry's exploitation gate, not to
initial insertion or six exact repetitions of a query. Distinct queries selecting
that candidate can supply real feedback. The search axis is explicitly
`min_real_observations`; the native total gate is `2 + min_real_observations`.
Setting it to zero removes the real-observation prerequisite while retaining other
native statistical checks; it does not force a HIT.

MVR online training uses the frozen defaults:
first update at 64 acquired pairs; then every 256 new pairs; seeded reservoir of at
most 10,000 distinct acquired pairs; persistent 80/20 train/stopping-monitor split
entirely within observed history; native REINFORCE + BCE, batch 8, accumulation 2,
learning rate 1e-4 and FP32. The monitor pair key is UTF-8 `min_id:max_id` with no
whitespace; SHA256's first eight bytes interpreted big-endian modulo five equal to
zero assigns the pair to the monitor. Never use future gold or unequal IDs as
negative training examples.

An update stops on a three-epoch monitor plateau (improvement below 1e-4), 20 epochs,
or 2,000 optimizer steps. Report the actual stop reason; a cap is not convergence.
Insufficient monitor/training data skips fitting with `insufficient_data`.
New models require rebuilding cached segments and the index, rescoring already
acquired observations without increasing feedback counts, invalidating fitted
gates, and publishing consistent model/index versions. All work is charged.

## Reference results, hindsight tuning, and accounting

The configuration preregisters 12 settings per method, including its reference:
12 cosine thresholds for AttrSC/GPTCache/Cortex; 4 thresholds × 3 grey-zone widths
for Krites; 3 prompt thresholds × 4 example counts for GenCache; real observations
`{0,1,2,4,8,16}` × delta `{0.01,0.02}` for vCache and MVR. These grids are fixed
before running v2; no results have been used by this preparation step.

Each setting runs all three seeds from fresh state. Select one configuration per
method across the seed set, using mean per-seed wrong-hit fraction ≤2% as the
constraint and mean net correct-hit token savings as the objective. Zero hits has
selection error zero, but the report shows the rate as undefined with hits=0.
Break ties by mean GPU seconds, then canonical parameter JSON; if no setting is
feasible, report that fact. Publish defaults, all trials and costs alongside the
winner. The label **best in hindsight, not an unbiased test estimate** is mandatory.

Count cold-start misses, wrong hits and wrong answers from the first request.
Canonical MISS responses are replayed, so their counterfactual generation tokens
are estimates. Construction and verification calls/tokens/time and training/index
work are measured separately. Net correct-hit token savings subtracts all actual
extra construction/verification LLM tokens from estimated baseline tokens avoided
by correct hits. GPU work remains a separate cost dimension. Report shared
preprocessing and the total tuning cost separately from selected-run costs.

## Artifacts and storage limits

| File | Purpose |
| --- | --- |
| `protocol.json` | Frozen snapshot of the checked-in configuration |
| `query_inventory.parquet` | IDs, source-row positions/IDs, binary prompt hashes; no copied prompts or answers |
| `query_ids.npy` | Sorted full population, int64 |
| `order_seed_{42,43,44}.npy` | Full int64 permutations; each ID exactly once |
| `manifest.json` | Source paths/hashes, artifact hashes, counts, shared method bindings, library versions and storage audit |
| `verification.json` | Preparation-time receipt bound to the manifest hash; excludes its own size |

The verifier independently checks current source files, the full inventory,
artifact hashes, permutations against the frozen algorithm/seeds, and identical
method order bindings. Source paths are absolute references; this is not a
self-contained archive. Moving sources requires preparing a new bundle. Existing
result directories are never overwritten or deleted.

P1 reserves at least 5 GiB free and caps the bundle at 16 MiB. It checks space
before creating output directories and again before publication, stages on the
same filesystem, verifies, and atomically renames the completed directory.
Failures remove only that invocation's temporary directory. The space check is a
point-in-time guard, not a reservation against concurrent jobs. There are no model
downloads, vector exports, source Parquet copies, or full-text event logs in P1.
P2 and later phases must enforce their own larger-run storage budgets.

## P2 API and execution boundary

Implementation lives entirely in `benchmarks/lmarena_stream/`, outside `attrsc/`:

| Module | Responsibility |
| --- | --- |
| `contracts.py` | Frozen, slotted policy messages and measured cost reports |
| `engine.py` | One-pass state machine and evaluator-private results |
| `scoring.py` | Answer cosine scoring, explicit token estimator and paid-verifier contract |
| `accounting.py` | Cold-start-inclusive quality, cost, latency and memory metrics |
| `runner.py` | Verified P1 source loading and fixed-order/scorer binding |
| `output.py` | Exclusive JSONL creation with storage limits |

A fresh factory supplies an `OnlinePolicy` for each run. Its only initialization
input is the seed. `decide(CurrentQuery)` sees just position, current query ID and
prompt, and returns `PolicyStep(Decision(...))` or `PolicyStep(Verify(candidate))`.
A candidate contains the actual answer text and an entry identifier. An optional
origin query ID must refer to already acquired QA; an ID is never an answer lookup
handle. Earlier unverified HITs do not count as acquired QA.

For a normal decision, the engine fixes the response, privately scores it and
commits its metrics, then calls `update(Update(...))`. MISS responses use canonical
replay. A MISS exposes that answer and, if a candidate was nominated, one answer
equivalence observation. An unverified HIT exposes **no feedback**, even if wrong.
Update messages contain no evaluator correctness, score, token estimate or aggregate
metric fields. Admissions and learning performed by `update` cannot change the
already committed event.

Paid inline verification has one explicit round: `Verify(candidate)` → evaluator
service → charge usage → `resolve_verification(query, verdict)` → final HIT/MISS
for the same candidate → score → feedback → update. The early verdict is only a
boolean with the candidate and current position. Canonical text is released only
in the post-score feedback. Repeated checks and switching candidates during this
round are rejected. The verifier's potentially imperfect verdict is preserved in
its feedback rather than silently replaced with evaluator gold. The independent
scorer still detects a resulting wrong HIT.

No verifier is enabled by default. A verifier must return `VerificationOutcome`
with actual call and LLM-token usage; a free answer-cosine lookup does not qualify
as paid verification. P2 deliberately supplies no fabricated production verifier.
Synthetic verifier fixtures are for tests only. Future adapters that simulate
answer acquisition rather than making actual calls must add explicitly labelled
estimated-verification accounting; they cannot report replayed usage as actual
tokens or silently use private gold for free.

An engine is single-use and never prefetches the next example before the current
update and audit sink finish. The bundle runner checks the full population, order
hash, run/order seed agreement, and pinned scorer model/dimensions/threshold. It
keeps source tables and order arrays exclusively in evaluator-owned objects.
Changing future records must not affect the policy's earlier transcript or learned
state. Adapters must not share evaluator embedding caches or other mutable private
dependencies.

This boundary protects the normal adapter API, **not arbitrary hostile Python**.
Adapters are trusted code: they must not open benchmark files independently,
inspect interpreter frames, retain another run's state, or learn inside `decide`.
The engine rejects declared training/reindex costs before the update phase and
reported prefilled caches/replay at initialization. Enforcing arbitrary code against
filesystem access or hidden mutation would require a separate process sandbox.

## P2 scoring and cost semantics

`CosineAnswerScorer` normalizes finite, nonzero answer vectors and accepts cosine
≥0.8. It scores the actual returned answer, including novel program outputs; no
query-ID equality or pair-graph absence is used as a label. Identical nonempty
answers return similarity one without loading an encoder. Missing vectors, invalid
dimensions, NaNs and zero norms fail the run rather than become negative examples.
Production encoding is injected and must match the pinned Qwen model; P2 downloads
no models and copies no vector stores.

`GenerationEstimator` requires explicit input and output token counters and
records model/tokenizer provenance. The input counter must apply the generation
chat template. Baseline and MISS-generation tokens are **counterfactual estimates**;
live generation calls remain zero in canonical replay. Actual construction and
verification tokens are reported separately and subtracted from correct-HIT
avoided tokens. Incorrect HITs receive zero savings credit. GPU seconds are never
converted into token estimates.

Adapters report measured initialization, embedding, construction, training and
reindex work as immutable `Cost` tuples. They must synchronize asynchronous GPU
work before reporting its duration. Optimizer steps and stop reasons are separate:
`step_cap` and `epoch_cap` never imply convergence. Engine wall timers separately
measure initialization, serving, private scoring, feedback processing and updates.
Serving latency excludes evaluator scoring and training; online latency adds
feedback and synchronous update time. Component work seconds are not added again
to wall latency. Both p50 and p95 are reported. Unmeasured memory values are null;
reported snapshots are aggregated by maximum, including process-wide peak RSS and
device VRAM when available.

Metrics include all requests from zero, real candidate observations separately from
synthetic anchors, and cumulative checkpoints every 1,000 completed updates plus
the final partial block. Optional event records enable arbitrary window analysis.
A failure returns `EvaluationFailure.summary` with status `failed`; in particular,
an update failure retains the already committed request score and stops before the
next request. Costs of work that threw before reporting usage may be incomplete;
failed runs are not rankable and must never be treated as zero-cost successes.

## P2 validation and storage

```bash
pytest -q tests/test_lmarena_stream_engine.py tests/test_prepare_attrsc_lmarena_streaming.py
python scripts/check_attrsc_lmarena_streaming_engine.py
```

The structural check uses an all-MISS control across all 42,580 requests in each of
the three P1 orders. It invokes no encoder, LLM or training job, writes no event
files, and prints only completion counts and P1 provenance. Its dummy zero token
estimator is excluded from the output; this is integration evidence, not method
performance or a token-cost measurement.

Leakage tests change future prompts, answers and stream length and require an
identical earlier public transcript. They also change the gold answer of an
unverified HIT: the evaluator score changes while the policy transcript remains
identical. Other tests cover lazy iteration, immutable messages, unauthorized
candidate origins, verification charging/gating, score-before-update, failures,
full-source order mapping, wrong-hit savings, training costs and disk limits.

By default the engine keeps only aggregates, latency arrays and small cumulative
checkpoints; full event retention is opt-in. `BoundedJsonlSink` writes hashes and
metrics rather than raw prompts/answers, caps each file at 64 MiB by default,
reserves 5 GiB of free disk, checks before every write and refuses overwrite.
Partial logs survive a failure for diagnosis; a log alone is not a complete run.
Resume and model checkpoint persistence remain P5 work.

## P3 six-method adapters

`benchmarks/lmarena_stream/adapters.make_policy(method, parameters, encoder=..., llm=...)`
creates a fresh method from the frozen reference parameters or an expanded tuning
configuration. The factory supplies no dataset object, historical QA, future query
list, evaluator encoder, or oracle. Every adapter enforces alternating `decide`
and matching `update` calls and rejects reused initialization/stale feedback.

| Adapter | Reused implementation | Post-score update |
| --- | --- | --- |
| AttrSC | `attrsc.cache.attrsc.AttrSC.lookup_two_tier`, typed hard gate + fixed cosine; `build_cache_entry` | MISS answer is inserted with the current query's decomposition/embedding |
| GPTCache | `baseline.cache.semantic.SemanticCache` | MISS inserts the acquired QA |
| Cortex | `baseline.cortex.CortexWrapper`, cosine filter + original LLM judge | MISS inserts; a judge-approved HIT receives no gold feedback |
| Krites | `baseline.krites.KritesWrapper` | Actual MISS answers in positions 0..511 enter static; later misses enter dynamic; grey-zone judge/promotion runs after scoring |
| GenCache | `baseline.gencache.GenCacheWrapper` and native program executor | Acquired MISS exemplars update clusters; guard/program synthesis and validation run after scoring |
| vCache | Installed upstream `Cache`, HNSW, metadata and `_Algorithm` parameter/tau functions | Exactly the nominated candidate gets one acquired observation; incorrect candidate adds a new QA; correct candidate adds no new QA |

Unlimited capacity maps to `float('inf')` for the four implementations that would
evict at zero, GenCache's native `capacity=0`, and native `NoEvictionPolicy` for
vCache. The vCache HNSW index starts with 128 slots and doubles its allocation when
needed, preserving the upstream search parameters and avoiding a 100,000-vector
initial allocation. No v2 adapter imports or modifies `deprecated/`.

AttrSC retains the existing lookup bookkeeping (touch/exposure counters); neither
these counters nor its typed gate consume evaluator labels. For answer-only return
APIs in GPTCache/Cortex/Krites, audit candidate provenance identifies an acquired
QA carrying that returned answer; duplicate answers can share this provenance.
GenCache HITs carry the actual executed program output, not the cluster exemplar
answer or its ID. New program outputs go through the evaluator's answer encoder.

Krites preserves the wrapper's append-style promotion: after the prefix, a grey
MISS first inserts its canonical response; a successful judge then appends the
promoted cached response as another dynamic entry. Both admissions are counted.
The current request remains a MISS and the static prefix never grows afterward.
An online upsert variant would be a separate adaptation, not silently substituted.

## P3 vCache observation and fitting changes

The adapter never invokes `VCacheWrapper`'s old fixed-cosine cold-start fallback or
the native asynchronous `process_request` worker path. The native two anchors
`(0,0)` and `(1,1)` are retained. The default exploitation prerequisite is
`min_real_observations=4`, so the total count is six. Different current queries can
provide candidate observations; exact repeats are unnecessary. IDs are provenance
only; native metadata uses `id_set=-1`, and observation labels come exclusively
from the P2 feedback for the selected candidate.

At MISS update, append one native rounded-similarity/label observation, fit the
affected entry synchronously if its real count meets the configured gate, and
insert a fresh entry only for an empty cache or incorrect candidate. Newly inserted
entries have only their two anchors. A HIT receives no new observation, re-fit or
insertion. The persistent fit is therefore ready before the next request.

Lookup evaluates the native tau/exploration rule using stored fit parameters and
an adapter-local `random.Random(seed)`. It does not fit or mutate model metadata;
the native helper's temporary `t_prime` assignment uses a copy. Native regression
failures keep the entry in EXPLORE. Costs include fit calls, wall time, L-BFGS
iterations (reported in `training_steps`), and `fit_complete`, `step_cap` or
`numerical_failure` stop reasons. `fit_complete` describes a returned numerical
fit, not an external accuracy/convergence claim.

The gate accepts real counts `{0,1,2,4,8,16}` without observation padding or a hidden
six-observation check. The installed upstream perfect-separation variance table
begins at total count six; its generic absent-key fallback otherwise uses count
48. For newly enabled total counts 2..5, v2 explicitly extends the table with its
count-six value. The default count-six-and-above path retains the native values.
Low-count settings are adaptations and carry no claimed upstream statistical
guarantee. Diagnostics record this rule and the installed native source path/hash.

## P3 metering and validation

`MeteredEncoder` only memoizes texts actually supplied to that method, with a
4,096-item bound. Cache hits in this working memo incur no repeated model request.
Each adapter has a separate memo and the evaluator uses its own encoder instance.
Reports include embedding request counts/time and memo vector bytes; unmeasured
native index/model/GPU allocations remain null rather than invented byte counts.

Cortex's in-decision judge and Krites' post-MISS judge are charged to the new
`judge` cost category. These services see current query and acquired cached QA,
not evaluator gold; their calls do **not** authorize additional gold feedback.
`verification_calls` totals nongold judge and explicit gold-access verifier calls;
`semantic_judge_calls` and `gold_access_verification_calls` keep them distinguishable.
All judge tokens count against net savings.

GenCache meters all guard/program/validation calls, including rejected programs
and validation retries. Missing token usage or backend errors fail the run even
when the native synthesis loop catches the exception. A missing judge/codegen
backend is rejected rather than silently disabling that stage. The codegen model
must match its configuration when the backend declares a model identifier, and
the configured maximum output token count is forwarded on generation calls.

```bash
pytest -q tests/test_lmarena_stream_adapters.py tests/test_lmarena_stream_engine.py \
  tests/test_prepare_attrsc_lmarena_streaming.py tests/test_vcache_wrapper.py \
  tests/test_krites_wrapper.py tests/test_gencache_program_cache.py
python scripts/smoke_attrsc_lmarena_streaming.py --max-events 16 \
  --out-dir results/attrsc_lmarena_streaming_v2/p3_smoke_seed42_n16
```

The smoke uses all six frozen defaults on the same seed-42 prefix, actual local
Qwen3 embedding/LLM services, canonical replay, and an existing local Qwen3.5
tokenizer. Counterfactual output tokens cover the complete canonical answer;
they are not truncated to the separate code-generation output limit. No models,
vectors or full datasets are downloaded/copied. Logs cap at 2 MiB per method and
16 MiB overall, retain the 5 GiB reserve, and refuse overwrite. The final summary
audits identical `(position, query_id, prompt hash)` sequences for all methods.
Live remote GPU-seconds are unavailable from these services and explicitly marked
unmeasured; local vCache fitting runs on CPU. These prefix results are not a full
benchmark comparison or tuning outcome.

Deterministic service fixtures exercise HIT/MISS, judge rejection, grey promotion,
program construction and wrong outputs, native observation gates, positive/negative
admissions, default Bayesian parity, index growth, and feedback timing. Future QA
changes must leave every adapter's earlier update transcript unchanged.

The completed `p3_smoke_seed42_n16/summary.json` records 96 requests across six
methods, all MISS on this short prefix. vCache received 15 real candidate
observations, admitted 15 entries, and completed one fit with 28 L-BFGS iterations.
The other five methods admitted 16 entries each. This prefix triggered no live
judge/codegen requests; those branches are covered with deterministic service
fixtures. The live smoke therefore validates actual embedding integration and
sequential feedback/fitting, not live LLM program-generation quality. Its seven
output files total 116,169 bytes.

## P4 MVR-Cache online adapter

`make_policy("mvr_cache_online", parameters, training=training_config)` constructs
`MVRCacheOnline`. It uses the same `OnlineEngine` and immutable public messages as
the P3 methods. `ALL_METHODS` lists all seven; `METHODS` retains the six P3 methods
for that smoke runner. The MVR adapter has no dataset/scorer handle, accesses no
source QA or sparse-pair graph, and never invokes an upstream pair generator or
checkpoint-loading splitter constructor. Candidate labels come only from the
matching post-score MISS feedback. An unverified HIT cannot add a label, train,
or insert a canonical answer. This adapter does not request paid verification.

Run native MVR in a fresh process with the existing pinned environment:

```bash
/root/miniforge3/envs/mvr-cache/bin/python scripts/smoke_attrsc_lmarena_streaming_mvr.py \
  --max-events 72 --seed 42 \
  --out-dir results/attrsc_lmarena_streaming_v2/p4_smoke_seed42_n72_validated
```

MVR and plain vCache use incompatible packages both named `vcache`. Initialization
rejects a process that has already imported the plain vCache package; neither
version silently substitutes for the other. The dedicated environment supplies
PyTorch 2.8.0+cu126 and the custom parent-aware HNSW implementation. Generic local
BGE weights are reused; no downloads, external QA or task-trained weights are
allowed. `--device cpu` is an explicit supported alternative. Native source paths
and hashes, local encoder path, device, and Torch version are in the diagnostics.

The actor is newly seeded for each run. The calibrator starts from the native
unfitted initialization (`t=0.5`, `gamma=10`); the protocol's “random actor and
calibrator” means fresh task state and no fitted checkpoint, not randomizing those
native scalar defaults. BGE is frozen in FP32. The adapter reuses the native
separate pointer policy, effective token boundaries excluding CLS/SEP, symmetric
MaxSim, full-query cosine mixing, and parent-aware multivector candidate search
(`candidate_k=10` per vector). Cache representations include segment and full-query
vectors. Training and cached inference share the same score; a native integration
test checks their numerical agreement. In particular the cached inference path
explicitly applies the configured full-cosine mix, which the upstream cached-tensor
branch omits. The two-anchor Bayesian gate remains an entry-specific native fit;
the global BCE calibrator trains the actor's reward, not a replacement HIT gate.

## P4 acquired replay and optimization

Each distinct unordered acquired pair is eligible for the seeded 10,000-pair
reservoir. Its boolean label is supplied by feedback; neither different IDs nor
an absent graph edge implies a negative. Duplicate labels do not add observations;
contradictory labels fail. The stable SHA256 partition assigns retained acquired
pairs to training or the stopping monitor. A positive observation is trainable
even when native admission rules do not insert that query as a new cache entry.
Synthetic anchors never become actor-training examples.

Training constructs TensorDict batches directly from those pair records. It uses
the native `cal_only` REINFORCE objective plus calibrator BCE. The online baseline
is a self-critical greedy rollout on the **same acquired training batch**, avoiding
upstream baseline dataset generation. With sampled BCE `L`, greedy BCE `L_g`, and
sampled action log probability `logp`, the loss is
`mean((L.detach() - L_g.detach()) * logp + L)`. Monitor pairs are used only under
`no_grad` for stopping, never in this optimizer loss. Gradients accumulate with
sample-count weighting, including a short final batch/group, and are clipped at
norm 1. Adam state continues across successful updates. Published weights are
the final finite iterate, not a hindsight selection from the whole test sequence.

An update begins at 64 acquired distinct pairs and subsequently after each 256
new pairs. The monitor uses greedy BCE; three epochs without a 1e-4 improvement
trigger `plateau`. Epoch/step caps, missing train/monitor partitions, and nonfinite
loss/gradients have separate stop reasons. A numerical failure discards the staged
model, keeps the current published version, and retains completed optimizer/time
costs. No cap or numerical termination is reported as convergence. Every training
audit includes only pair IDs, acquisition position bounds, losses, steps, epochs,
weight-change indicators and publication versions; no raw QA text is logged.

## P4 model changes, accounting and memory

Optimization works on a staged actor/calibrator/optimizer copy sharing the frozen
encoder. Before publication, the adapter:

1. Recomputes every cached query's segmentation and representation with the new actor.
2. Builds a fresh multivector HNSW index. It starts at 128 vector slots and grows
   without evicting entries; construction/query parameters retain native defaults,
   with one insertion thread for deterministic ordering.
3. Rescores every existing acquired observation against its original candidate
   with the new representation. Boolean labels and observation counts are unchanged.
4. Invalidates all entry fits, refits eligible Bayesian gates, and publishes one
   snapshot containing the matching model, representations, index and gates.

The next request checks model/index version equality. A rebuild exception leaves
the previously published model/index usable together and marks the run failed;
the just-scored request and completed training work remain in its failed summary.
`UpdateFailure` carries a partial measured report to engine version
`streaming-v2-p4.1`, preventing failed training/reindex work from disappearing.
Such partial results cannot be ranked or silently resumed.

Native neural updates and entry-gate fits both appear under `training` cost.
Consequently aggregate `training_steps` sums Adam steps and L-BFGS iterations;
`diagnostics.training_updates[*].optimizer_steps` and `gate_fit_iterations` expose
the two components separately. `reindex` includes ordinary index insertions and
full rebuild/observation rescoring; gate refits are charged separately to training.
There is no duplicated embedding charge inside training or a full rebuild.
Initialization and all online latency remain measured, including cold-start work.
CUDA events measure elapsed local device-stream spans, which include host gaps;
these are not kernel-only utilization. Initialization GPU time and the private
remote answer encoder's GPU time are not measured. Canonical MISS generation
continues to use the shared counterfactual token estimate.

Token embeddings are memoized only for texts already encountered, with an LRU
bound of 128 texts (at most 512 tokens each). The trainable reservoir is distinct
from the retained observation ledger needed to recalibrate cached entries; the
latter stores previously acquired query text/labels even if a pair leaves the
training reservoir. Both are accounted as logical replay payload. Main cache
capacity remains unlimited with no eviction. Model bytes include the frozen
encoder, actor, calibrator and optimizer tensors; index bytes use HNSW serialized
size, while measured RSS/VRAM peaks cover allocator and staging overhead. These
component payload estimates are not claims of exact Python heap allocation.
No token memmaps, fitted checkpoints or dataset copies are written in P4.

## P4 validation and smoke

```bash
pytest -q tests/test_lmarena_stream_mvr.py tests/test_lmarena_stream_adapters.py \
  tests/test_lmarena_stream_engine.py tests/test_prepare_attrsc_lmarena_streaming.py \
  tests/test_prepare_attrsc_lmarena_cache_evaluation.py tests/test_cache_token_accounting.py \
  tests/test_vcache_wrapper.py tests/test_krites_wrapper.py \
  tests/test_gencache_program_cache.py tests/test_no_legacy_imports.py

MVR_NATIVE_TESTS=1 /root/miniforge3/envs/mvr-cache/bin/python -m pytest -q \
  tests/test_lmarena_stream_mvr_native.py
```

The causal tests cover future-suffix changes, lazy input, scoring before training,
unverified HIT gold isolation, positive feedback without admission, replay
deduplication/reservoir/monitor isolation, all observation thresholds, repeated
model publications, exact observation-count preservation, gate refitting, stale
versions, numerical failure, atomic rollback, and failed-work accounting. Native
tests exercise actual BGE/pointer-policy REINFORCE+BCE optimization, frozen encoder
and old-model preservation, optimizer continuation, train/inference score parity,
stop reasons, growing HNSW, and GPU cost preservation on exceptions.

The smoke consumes the first 72 queries of the unchanged seed-42 P1 sequence with
frozen defaults. Its first 16 query IDs/prompt hashes match the P3 six-method smoke
(`3f6283ca7ead61a15f2babcce5edef2ff97d01b746c685debec6345a223b4d90`).
The initial run `p4_smoke_seed42_n72` recorded 72 MISS, 71 real observations and
71 cache entries. At position 64 (the 65th request), the first 64 acquired pairs
split into 53 train / 11 monitor pairs. Twenty epochs executed 80 Adam steps;
both actor and calibrator changed. Training stopped at `epoch_cap`, not convergence.
The staged update reencoded 64 cache entries and rescored 64 observations, then
published model/index version 1 before request 66. The remaining requests used
that version. This is integration/cold-start evidence, not a performance ranking.

The runner has a 4 MiB event-log cap, 4 MiB summary cap, 8 MiB overall budget and
5 GiB free-disk reserve; existing outputs are never overwritten. Optional
`--training-max-epochs` / `--training-max-steps` changes are explicitly recorded as
smoke overrides. The default run uses neither. Final validation after adding
failed-work accounting is recorded separately in
`p4_smoke_seed42_n72_validated/summary.json`.

Final verification passed **169 regression tests plus 5 opt-in native tests**.
The validated smoke reproduced the initial run's pair split, losses, steps and
publication audit exactly. An independent log audit reconstructed all 64 approved
pairs from earlier/current MISS events and checked that their union equals the
disjoint training/monitor sets with the declared hash split. It also verified the
P3 prefix hash. Validated training cost was 16.919 s (80 Adam steps plus 745 native
gate L-BFGS iterations); insertion/rebuild/rescoring cost was 1.132 s. Peak process
RSS was 2,387,582,976 bytes and peak local Torch VRAM 1,020,531,200 bytes. Both smoke
directories together contain 226,115 bytes, with 127.52 GiB free after completion.

## P5 formal campaign and scheduling

The frozen grid expands to **252 complete runs**: seven methods, 12 configurations
including the default, and seeds 42/43/44. Each run consumes all 42,580 queries,
for 10,730,160 evaluated requests overall. Defaults are reused as grid members,
not executed as an extra training pass. Trial IDs contain method/configuration/seed;
every trial starts empty or resumes only its own matching checkpoint.

```bash
python scripts/run_attrsc_lmarena_streaming.py prepare \
  --directory results/attrsc_lmarena_streaming_v2/p5_formal
python scripts/run_attrsc_lmarena_streaming.py launch \
  --directory results/attrsc_lmarena_streaming_v2/p5_formal
python scripts/run_attrsc_lmarena_streaming.py status \
  --directory results/attrsc_lmarena_streaming_v2/p5_formal
```

`prepare` refuses existing output and checks the P1 bundle, local tokenizer,
MVR runtime and local Ollama model digests. `launch` detaches the supervisor;
`run` is the foreground/resume equivalent. A process lock prevents duplicate
supervisors, and each trial has its own worker lock. Default jobs are prioritized.
At most seven workers run, one per method, with numerical-library thread counts
limited to one. MVR uses its dedicated Python environment; the other six use the
project environment. Processes are fresh between configurations/seeds. The
supervisor continues through queued jobs and bounds automatic failure retries.

This is a shared-server campaign: wall-clock latency includes competition for
CPU and local Ollama services. It is **not** an isolated latency comparison.
Method-local training, token usage, and component work remain separately reported.
Only a method's supplied current/historical text reaches its encoder. Private
answer scoring has a separate bounded RAM memo (8,192 vectors); it never exports
future labels or vectors to methods and writes no shared embedding corpus.

The campaign binds every trial/checkpoint to the protocol/data manifest hashes,
method parameters, seed, engine version, implementation fingerprint and Ollama
model digests. Starting a worker after an implementation/model change is rejected.
The P1 protocol snapshot itself is unchanged. Engine version is now
`streaming-v2-p5.1`.

## P5 checkpoint and recovery contract

Only a completed `decide → score → feedback → update → event-write` boundary can
be checkpointed. Default interval is 250 requests. A checkpoint contains:

- Evaluator cursor, acquired/seen ID sets, cumulative ledger and latency samples.
- Method cache entries, insertion order, provenance, fitted gate parameters and RNG.
- GenCache clusters, generated programs, construction counters and failure state.
- MVR actor/calibrator, Adam state, replay reservoir/RNG, token memo, observation
  history, training audit and matching model/index versions.

Frozen BGE weights, tokenizer objects, service clients and evaluator datasets are
not copied into checkpoints. Serialization uses an allowlisted JSON structure plus
raw numeric arrays/tensors, with checksums and explicit dimensions; there is no
pickle or executable object deserialization. Policy state is restored separately
from private evaluator state. Metadata binds the exact run; corruption or a wrong
configuration/seed fails instead of silently loading another checkpoint.

HNSW's native file serialization omits random-generator continuation. Recovery
therefore reconstructs its index from the saved original vectors, in the original
insertion order, and then resumes insertion. It neither reencodes QA nor trains
the actor for restoration. MVR learned weights and Adam moments are restored
directly. Native tests compare resumed future candidates, further training and
final learned tensors with an uninterrupted run.

Each snapshot is staged, flushed, checksummed and atomically published through a
current-generation pointer. The previous committed generation is retained. The
global checkpoint writer lock prevents simultaneous large snapshots. A partial
stage is not loadable; abandoned stages are removed by its exclusive trial writer.
The event log is truncated to the checkpoint's committed byte boundary when
resuming, avoiding duplicate scoring. Completed work in an uncommitted tail and
in failed-update summaries is retained as recovery cost, not extra logical queries.

SIGTERM/SIGINT asks a worker to stop at its next completed request boundary and
save a checkpoint. A supervisor stop propagates this request to its workers.
Relaunch resumes unfinished work. Already completed trials are immutable and
their large checkpoint generations are released after final artifacts are written.

Physical LLM usage has a separate fsynced start/receipt journal, including calls
whose surrounding update later fails. Reconciliation subtracts every measured
extra token from net savings across attempts without charging the same receipt
twice. If a request has no usage receipt, or a hard process interruption leaves
in-flight work unmeasured, recovery still restores the logical state, but
`accounting_complete=false` excludes that result from final selection. Unknown
costs are not reported as zero. A fresh, fully accounted rerun is required before
such a configuration can participate in the final winner selection.

## P5 reports and storage

| Artifact | Contents |
| --- | --- |
| `campaign.json` | Frozen 252-job schedule, bindings, runtimes, services and resource limits |
| `queue.json`, `scheduler.log` | Supervisor/job status and bounded progress log |
| `report.md`, `report.json` | Separate defaults and hindsight selection, all configurations/seeds, mean/std, Pareto and total search costs |
| `runs/<method>/<config>/seed_<seed>/status.json` | Live request cursor and last checkpoint cursor |
| `.../events.jsonl` | Committed query audit; category costs aggregated without losing counts or steps |
| `.../billing.jsonl` | Durable physical LLM usage receipts, without prompt/answer text |
| `.../result.json`, `.../curves.json` | Final/partial aggregate, diagnostics, cumulative and 1,000-query window curves |
| `.../checkpoints/` | Current and previous unfinished-run snapshots |

Default results require three complete seeds. Hindsight selection additionally
waits for **every preregistered configuration** to finish with complete accounting;
partial grids never produce a final winner. It applies the frozen mean per-seed
wrong-hit fraction ≤2% constraint, maximizes mean net correct-hit token savings,
then breaks ties by mean GPU seconds and canonical parameter JSON. Zero-hit rates
remain null in reports and are zero only in the selection formula. An entirely
infeasible grid is reported as infeasible. Standard deviations use the sample
standard deviation over three seeds. The selected result is explicitly labelled
`best_in_hindsight_not_unbiased_test`.

All-trial physical costs are reported separately from selected/default run costs.
Source/service setup, private scoring embeddings, checkpoint overhead and total
attempt time also have separate cumulative fields. Cold-start curves retain the
first request; a later model update never changes an earlier score. Recovery
overhead appears in aggregate physical costs rather than being attributed to a
second logical copy of the same request.

The formal campaign has a **64 GiB output budget and 15 GiB disk reserve**. The
supervisor checks space periodically, stops starting jobs near the limit, and asks
active workers to checkpoint before entering a storage hold. Each event log is
capped at 128 MiB, billing at 64 MiB, and each snapshot at 4 GiB. Worker/scheduler
logs rotate at 2 MiB. Only two committed snapshot generations are retained;
completed runs release their checkpoints. Large MVR gate-refit reports serialize
per-category costs and stop-reason counts rather than thousands of repeated
objects per event. No source dataset/model copy or token memmap is created.

## P5 validation and launch evidence

Regression validation covers all six non-neural methods' checkpoint round trips,
corrupt/mismatched checkpoints, write failure atomicity, torn event tails, the
252-job expansion, three-seed/grid completeness, feasibility and tie-breaking,
physical billing reconciliation, and large refit-log bounds. The existing P1–P4
checks also pass. There are **183 regression tests plus 6 opt-in native MVR tests**;
the additional native test resumes after a learned update and verifies exact
actor tensors, optimizer continuation, replay and subsequent candidates/updates.

A real-service recovery check ran all seven methods for six seed-42 queries,
checkpointed, restarted each process, then continued to eight queries. Every log
contains positions 0..7 exactly once, resumes from cursor six and has complete
accounting. Evidence is in `p5_recovery_check/recovery_verification.json`. These
short interrupted trials are not formal results or training data for formal runs.

The full `p5_formal` campaign was launched with supervisor PID **2104772**. Its
first seven workers run the seven default configurations at seed 42, with the
remaining jobs queued automatically. Default and hindsight scores remain pending
until their required full runs complete; the supervisor refreshes reports as work
finishes. `p5_formal_prelaunch` is an unstarted configuration snapshot superseded
before dispatch, and is not an experiment result.

## 2026-10-22 numerical and progress repair

The first campaign's shared Ollama 0.17.6 / V100 Qwen3 embedding runner returned
HTTP 500 `unsupported value: NaN`. A 1,744-token failed prompt reproduced the
failure with microbatch sizes 64 and 128 and poisoned subsequent short requests;
size 32 produced finite 4,096-dimensional vectors for both. The formal path now
uses `/api/embed`, `num_batch=32`, `num_ctx=32768`, the same model digest and
automatic truncation as before. A numerical failure gets one explicitly recorded
retry at size 16; nonfinite, zero or malformed vectors fail the run. No vector is
fabricated and no query is skipped. A campaign lock serializes service options.
`embedding-usage.jsonl` records successful and failed physical calls by policy/
private-scoring role, elapsed time and observed/unknown input-token usage.

Finite vectors are not bitwise identical across these quantized inference kernels.
The checkpoint comparison records their actual cosine/delta in
`repairs/2026-10-22/embedding_checkpoint_compatibility.json`. Existing finite cache
vectors and scored prefixes are preserved, and the resumed run explicitly records
the implementation revision rather than claiming an unchanged execution history.
Model digests, method parameters, stream, feedback and scoring rules are unchanged.

MVR completed its long update and stopped cleanly at cursor 836, model/index
version 4. Its old 128-text frozen-feature memo repeatedly recomputed BGE during
20-epoch fits; the 832-pair update consumed roughly 24 minutes of training. The
online memo now has a **2 GiB byte limit and 20,000-item ceiling**, contains only
already queried/acquired prompts, and reuses deterministic frozen features across
epochs. It stores at most 128 recent texts in a checkpoint; learned actor, Adam,
calibrator, replay and observation state are retained in full. Training parameters,
optimizer stopping rules and publication order are unchanged. Five-second worker
heartbeats show optimizer steps/epochs and reindexed-entry counts independently
of completed-query events. This distinguishes a long update from a dead process.

`control.json` keeps tuning paused while default configurations continue. A shared
numerical failure creates a persistent service hold before more jobs are started.
Reports combine live queue/status data with final/failed attempt records, showing
failed seeds and errors explicitly, and never reuse a stale failed result as the
status of a live retry. Every previous result is archived under the trial's
`attempts/`; original bindings and cumulative physical costs are retained.

Compatible code repair is explicit, restricted to stopped workers and recorded as
an implementation revision. The original checkpoint binding is not rewritten:

```bash
python scripts/run_attrsc_lmarena_streaming.py pause-tuning --directory results/attrsc_lmarena_streaming_v2/p5_formal
python scripts/run_attrsc_lmarena_streaming.py activate-repair --directory results/attrsc_lmarena_streaming_v2/p5_formal --reason 'Verified compatible repair and its numerical differences'
python scripts/run_attrsc_lmarena_streaming.py resume-defaults --directory results/attrsc_lmarena_streaming_v2/p5_formal
python scripts/run_attrsc_lmarena_streaming.py launch --directory results/attrsc_lmarena_streaming_v2/p5_formal
```

Resuming defaults increases their retry allowance without resetting attempt counts
or deleting failed tuning artifacts. All 21 default runs are eligible; every
non-default configuration remains held. Repair probes/tests are separate from
formal scores and do not supply training data. Controlled continuation validation
uses the actual trial checkpoints and preserves its completed work/costs; it
checks unchanged committed event prefixes, unique query positions, complete
accounting and nondecreasing accumulated cost counters. Evidence and the saved
pre-repair sources/manifests are under `repairs/2026-10-22/`.

The repair-focused suite passed **155 regression tests and 7 native MVR tests**.
All 28 known-failure prompt/answer probes were finite. Real checkpoint
continuations passed for all seven default methods, with **1,104 successful and
zero failed embedding requests**, unchanged committed event-prefix hashes,
complete accounting and nondecreasing prior cost counters. The six non-MVR
methods each continued 64 queries; MVR continued 836→1140, published model/index
version 5, and fitted 1,088 acquired pairs for 20 epochs / 1,100 Adam steps.
That update used 229.7 s of training (including gate fits) and 19.6 s of reindex
work, versus the prior smaller 832-pair update's 1,436.1 s and 82.5 s. These are
different update sizes/load contexts, not a controlled speedup benchmark.

Default-only continuous dispatch resumed with supervisor PID **2112145**. Its 21
default trials retain all previous attempts and checkpoints; non-default trials
remain held. The post-repair short windows imply roughly 42–91 h per full
non-MVR sequence. Allowing for MVR's growing replay and repeated full-cache
reencoding, use **14–21 days as a provisional planning range for all default
three-seed runs**, with substantial extrapolation uncertainty. The paused tuning
grid has no scheduled finish date. Machine-readable measurements and assumptions
are in `repairs/2026-10-22/eta.json`; validation evidence is in
`default_resume_validation.json` and `verification_summary.json` in that directory.
