# MVR-Cache baseline

Official source: <https://github.com/PKU-SDS-lab/MVR-Cache>.
Paper: <https://proceedings.mlr.press/v306/noshad26a.html>.

The baseline uses the original learned prompt splitter, multi-vector HNSW
retrieval, MaxSim scoring, and verified online policy. Source is checked out
at `baseline/MVR-Cache/`, pinned to commit
`8cfaa0b86c4cb6a650cb207caa053fc1932bda7b` in
`baseline/mvr_cache/upstream.json`. The nested Git checkout is ignored by
AttrSC; restore it on another machine with:

```bash
python scripts/eval_mvr_cache.py --fetch
```

## Environment and model assets

Use the dedicated `mvr-cache` Conda environment because upstream ships a
modified `hnswlib` and a `vcache` package that may conflict with the existing
vCache baseline. Recreate it from the AttrSC repository root:

```bash
bash scripts/setup_mvr_cache_environment.sh
conda activate mvr-cache
```

`MVR_ENV_PREFIX` can override the installation prefix. Direct dependency pins
are in `baseline/mvr_cache/requirements.in`; the complete installed runtime is
recorded in `requirements.lock.txt`. The launcher loads Python source directly,
so it does not require installing the upstream Poetry package.

Setup detects an existing `BAAI/bge-base-en-v1.5` Hugging Face cache and records
its snapshot as `BGE_MODEL_PATH` in this environment's activation variables.
Set `MVR_BGE_MODEL_PATH=/absolute/path/to/model` when running setup to override
discovery. `PYTHONNOUSERSITE=1` is also scoped to this environment.

The runtime keeps upstream's PyTorch 2.8.0, TorchRL 0.10.0, TensorDict 0.10.0,
RL4CO 0.6.0, and Lightning 2.5.5 versions. It selects the CUDA 12.6 PyTorch
build for the local V100 GPU. CUDA 12.6 wheels support Volta, as documented in
the [PyTorch support matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md).

The setup script applies the version-controlled
`baseline/mvr_cache/patches/lazy-vllm.patch`. This defers the optional vLLM
import until a vLLM inference engine is actually used. Offline benchmarking
uses the upstream `BenchmarkInferenceEngine`; segmentation, retrieval,
scoring, and the verified policy are unchanged. The source revision and this
patch together identify the runtime. The environment intentionally excludes
vLLM and does not claim support for running that optional generation engine.

The dedicated HNSW backend is compiled from the pinned checkout and installed
only in this environment. Its package version is still `hnswlib==0.8.0`, so
the version string alone does not establish compatibility. Verify the actual
parent-ID APIs and retrieval behavior:

```bash
python scripts/check_mvr_cache_environment.py \
  --bge-model-path /absolute/path/to/bge-base-en-v1.5/snapshot \
  --device cuda:0
```

This checks package consistency, real multi-vector retrieval with parent-ID
deduplication, CUDA matrix multiplication, BGE encoding of a local
`AnswerReuse-Arena` prompt, RL component construction, and the upstream evaluator's
`--help` entry point. It loads local BGE files in offline mode and writes
`results/mvr_cache/environment-check.json`. It neither fabricates a splitter
checkpoint nor runs a scored benchmark.

**The release excludes trained checkpoints.** Obtain a compatible splitter
checkpoint or train one using `baseline/MVR-Cache/rl-training-algorithm/README.md`.
The default encoder is `BAAI/bge-base-en-v1.5`; set `BGE_MODEL_PATH` to use a
local copy. The existing full-query Qwen embedding files do not contain the
segment vectors required by this implementation.

## Evaluation

```bash
python scripts/eval_mvr_cache.py \
  --dataset data/vCache_SemBenchmarkLmArena/train.parquet \
  --splitter-checkpoint /absolute/path/to/splitter.ckpt \
  --splitter-device cuda:0 \
  --delta 0.02 \
  --max-samples 500 \
  --output-json results/mvr_cache/lmarena.json
```

Use `--dry-run` to inspect the command without loading dependencies or models;
the checkpoint need not exist for a dry run. `--help` documents launcher options;
other options are forwarded to the upstream evaluator. Defaults follow its
MVR-Cache README example: `multivector_top_k`, `k=10`, mixed full-query cosine,
full-query embedding included, zero overlap, ID-set correctness, and 0.1 s
sleep for asynchronous policy updates. Additional upstream options can override
these defaults.

Local CSV/parquet data must contain `prompt` and a label column (`ID_Set`,
`id_set`, or `label_id`) for ID-set evaluation. For response comparison, pass
`--similarity-evaluator string --llm-col <response_column>`.

This entry point preserves the upstream streaming online experiment and BGE
encoder. It is separate from `scripts/eval_lmarena_five_baselines.py`, which
uses a shared full-query Qwen encoder and a different cache warmup/test protocol.
Results require a matched data split, encoder, and update protocol before a
direct comparison. Exclude the artificial synchronization sleep from latency
comparisons. No benchmark scores are supplied or claimed by this integration.

The baseline runs outside `attrsc/` and leaves its no-RAG boundary intact.
Upstream license files are preserved in the checkout.

## AnswerReuse-Arena adapter

The current splitter checkpoint is **not cleared for a strictly unseen-question
evaluation on the complete target population**. The 2026-10-19 post-training
audit confirmed residual task overlap despite zero raw/normalized/punctuation-
insensitive exact matches in the prepared source splits. A selected review of
82 candidate pairs found overlap with 45 official Track-B target queries from
actual training and two from checkpoint-selection validation (46 distinct target
queries combined). These are confirmed lower bounds, not a full contamination
rate. Matching source `ID_Set` groups alone does not recover true question
families. The assessment, candidate tables, reviewed texts and executed notebook
are in `results/mvr_cache/fairness-audit-20261019/`. A strict comparison requires
an audited common target subset for every method, or source-family decontamination
and retraining. The original full target run, if performed, must disclose the
overlap and must not be described as a contamination-free question holdout.

`scripts/eval_mvr_cache_attrsc_lmarena.py` implements the native online MVR-Cache
policy with the project's pairwise answer oracle. This dataset has 42,580 unique query IDs and 256,993
semantic pairs, of which 61,417 are equivalent. `ID_Set` identifies individual
queries here, rather than equivalence classes. The default ID-set equality
oracle would mark every distinct-query reuse as incorrect.

The adapter uses Qwen answer cosine >= 0.8 for both final scoring and native
EXPLORE feedback. A missing pair-table edge is resolved from the normalized
answer vectors, rather than assigned a negative label. EXPLOIT never receives
online oracle feedback. Native observation updates and conditional insertion
complete synchronously before the next request; feedback failures propagate.
Candidate-scoring failures on a nonempty cache abort the run instead of
silently becoming misses. `tests/test_mvr_cache_pairwise.py` exercises these
behaviors with the real policy, custom HNSW and cache metadata.

The runner consumes the existing Track-B shared artifacts: 30,983 semantic-pair
endpoint queries, seeds 42/43/44, an empty cache per seed, no within-round reset,
and native online updates. Operational misses use the same available-positive
pair graph as the existing Track-B evaluator. Actual returned-answer scoring
and feedback use answer cosine even outside that graph. BGE remains the native
retrieval/segmentation encoder and is identified separately from the shared
Qwen vectors. The oracle is offline benchmark feedback, not a live LLM judge.

After formal checkpoint selection:

```bash
conda activate mvr-cache
python scripts/eval_mvr_cache_attrsc_lmarena.py \
  --checkpoint results/mvr_cache/training/formal/splitter.ckpt \
  --seeds 42 43 44 \
  --out results/mvr_cache/attrsc_lmarena
```

Use a fresh output directory. `--max-events 32 --seeds 42` is an interface
smoke run, not a full benchmark. The generic launcher also routes
`--dataset data/AnswerReuse-Arena/train.parquet` to this adapter; it does not send
these unique query IDs to the upstream equality-based evaluator.

Changing `--similarity-evaluator string` in the original evaluator is insufficient:
normalized string equality is different from this rule, and upstream scoring
still prioritizes ID equality when IDs are present.

## Source-only splitter training

The approved run uses local `vCache_SemBenchmarkLmArena` for training and leaves
`AnswerReuse-Arena` labels and benchmark results outside model selection.
`scripts/prepare_mvr_cache_training.py` excludes source groups with normalized
or punctuation-insensitive target-text overlap, removes conflicting prompt
labels, splits complete source groups 80/10/10, then subsamples 10,000/1,000/1,000
prompts. The resulting source splits also pass cross-split normalized and
punctuation-insensitive duplicate checks. This lexical audit does not guarantee
absence of semantic paraphrases. The frozen manifest, excluded groups and hashes
are in `data/mvr_cache_training/manifest.json`.

Training retains the upstream REINFORCE/calibrator BCE objective and rollout
baseline. BGE is frozen; the policy uses hidden size 768, `separate` mode,
punctuation-only splitting, eight boundaries, length cap 512, batch size 8,
gradient accumulation 2, learning rate 1e-4, and seed 2026. Half of the sample
indices inject the nearest BGE cross-group negative; the remaining indices use
native anchor-neighbor sampling. This avoids positive-only paraphrase batches.
The five-epoch embedding warmup and subsequent learned MaxSim neighbor updates
are retained. The separate policy allows segment tensors to be cached once per
prompt during neighbor rebuilding; an audit matched all 128 native neighbor
choices on the pilot source universe.

Project-side plumbing fixes training reset discarding supplied pairs, stabilizes
per-index validation sampling, computes rollout rewards on the actual batch,
and avoids putting datasets or memmaps in Lightning hyperparameters. Frozen
FP32 BGE token features are stored in read-only disk memmaps. Policy training
uses FP32 after the mixed-precision pilot exposed initial scaled-gradient
overflow. Validation occurs every five epochs, with upstream early stopping
(patience five validations, min_delta 0.01) and best `val/reward` selection.
The cap is 200 epochs and at most 24 hours of total single-GPU reservation time;
setup, cache creation, retries and GPU validation are charged conservatively.

The compact `attrsc-mvr-splitter-v1` checkpoint includes learned policy tensors,
exact policy configuration, frozen BGE hash and provenance. Its loader requires
every learned key and shape and checks finite values. Inference reuses the
training separate policy and excludes trailing SEP from pooling, matching the
training reward. These artifacts require `TrainedMaxSimSplitter`; the generic
launcher rejects sending them to the original loader on unrelated datasets.
Pilot checkpoints are restricted to explicit smoke runs on the target.

Pilot evidence is saved in `results/mvr_cache/training/pilot/gate.json`: 512
training pairs, 64 validation pairs, finite nonzero gradients, changed policy
weights, identical greedy boundaries after reload, and a maximum training vs
inference score difference of approximately 6e-8 across eight source pairs.
The real source-only cache smoke exercised 32 queries, 23 EXPLORE feedbacks
and eight EXPLOIT hits. These are interface checks, not target-quality results.

Run the stages in order (existing artifacts are never implicitly overwritten):

```bash
python scripts/prepare_mvr_cache_training.py
python scripts/train_mvr_cache_splitter.py --pilot
python -m pytest tests/test_mvr_cache_pairwise.py \
  --junitxml=results/mvr_cache/training/pairwise-tests.xml
python scripts/audit_mvr_cache_checkpoint.py \
  --pilot-run results/mvr_cache/training/pilot \
  --test-report results/mvr_cache/training/pairwise-tests.xml
python scripts/check_mvr_cache_nn_cache.py
python scripts/train_mvr_cache_splitter.py
```

The formal runner also requires a passing cached-neighbor audit; its reusable
check is `scripts/check_mvr_cache_nn_cache.py`. The installed run uses the
successful `pilot-3` artifact and preserves earlier failed trials. Historical
budget entries are reconciled in `results/mvr_cache/training/budget.json`;
conservative charges include startup and failed attempts, and are never reset
on resume.

`scripts/supervise_mvr_cache_training.py` monitors the active reservation,
enforces the hard time and host-memory caps, and after training runs a source
holdout diagnostic and a 32-event target interface smoke. It writes
`results/mvr_cache/training/formal/status.json`. The runner exports the selected
checkpoint as `results/mvr_cache/training/formal/splitter.ckpt`; successful
completion includes a strict reload/score gate in `formal/gate.json`. Progress
is in `formal/progress.json`, with CSV metrics under `formal/metrics/`.
Full target evaluation is a separate run and is never used to select weights.

The original formal process and its monitor were both terminated when the
Codex execution instance shut down during thread resume on 2026-10-19.
Evidence is in `results/mvr_cache/training/formal/interruption-cause.json`.
Launch continuation through an actual `nohup` executable in a new OS session,
with standard input from `/dev/null` and output redirected to persistent logs:

```bash
/root/miniforge3/envs/mvr-cache/bin/python scripts/launch_mvr_cache_nohup.py \
  --run results/mvr_cache/training/formal-resume-1 \
  --resume results/mvr_cache/training/formal/checkpoints/epoch=4-step=3125.ckpt
```

The launcher returns immediately. Its detached worker owns the training child,
waits for its exit, records the actual exit code, and keeps the monitor alive
through holdout and interface checks. A lock prevents concurrent nohup workers
from spending the same budget. The current run is recorded in
`results/mvr_cache/training/active-run.json`; companion `.nohup.log`,
`.training.log`, `.launch.json` and `.worker.json` files live beside the run
directory. The run directory contains `status.json` (10-second heartbeat),
`progress.json`, `resume-audit.json`, `training-exit.json` and final validation
artifacts. This launch path performs no Codex automation or session hosting.

Resume restores every learned actor, baseline and calibrator tensor, Adam state,
global step, early stopping and previous best checkpoint selection. Only the
verified local frozen encoder is filled from the environment. New recovery
checkpoints are saved atomically after every epoch, including native baseline
updates, RNG state and data/model identities. The old checkpoint did not save
RNG or rollout statistics: statistics are recomputed for the restored baseline,
warmup is reconstructed from the saved epoch, and stochastic draws are reseeded.
Continuation from this old checkpoint is therefore not a bitwise replay of an
uninterrupted run. `resume-audit.json` records this limitation.

## Common decontaminated Track-B subset v1

`data/AnswerReuse-Arena_decontaminated_v1` freezes a common target population for
the current checkpoint. It retains 30,285 of the original 30,983 Track-B queries
and excludes 698 queries. Exclusions combine recognized exposed core-question
families and uncertainty quarantine; they are not 698 adjudicated duplicates.
The 46 previously confirmed overlapping target IDs are all excluded.

The source exposure covers 10,000 train and 1,000 checkpoint-selection validation
prompts, and all 27,258 original source members in their 1,432 source groups.
`baseline/mvr_cache/question_families.py` defines content keys with relevant
entities/quantities preserved; its active family registry records actual source
exposure from both splits. An exhaustive target-to-source-family MiniLM screen
and independent full-text MPNet screen remove the previous top-five target
retrieval coverage gap. MPNet covers long inputs through overlapping windows.
Every unresolved candidate at cosine >= 0.70 is quarantined rather than labeled
equivalent; rare full-text eight-word shingle matches are also quarantined.
Candidate thresholds and the ID mask are frozen before reading target pair
labels or running model evaluation. Family lineage is reconstructed from content;
it is not a claim of proven original LM Arena seed-row provenance or immunity to
all possible paraphrases or encoder pretraining overlap.

The shared arrays are in
`results/attrsc_lmarena_track_b_decontaminated_v1/shared`. Original IDs are kept.
Each seed order is the corresponding original permutation with excluded IDs
removed. The induced pair graph has 225,269 pairs (40,507 equivalent and 184,762
non-equivalent). The 77 surviving queries that lose all graph neighbors remain
in the population; the population is not selected again using pair outcomes.
Original Qwen query/answer vectors and token counts are copied by original ID.

Reproduce preparation into fresh directories:

```bash
python scripts/screen_mvr_cache_question_families.py \
  --out results/mvr_cache/decontamination-v1-screening
python scripts/build_attrsc_lmarena_decontaminated.py
```

Launch the fixed-checkpoint MVR experiment in a detached nohup session:

```bash
/root/miniforge3/envs/mvr-cache/bin/python scripts/launch_mvr_cache_eval_nohup.py \
  --shared-dir results/attrsc_lmarena_track_b_decontaminated_v1/shared \
  --out results/attrsc_lmarena_track_b_decontaminated_v1/mvr_cache
```

The worker first runs a 128-event preflight and then all three complete rounds
(seeds 42/43/44, delta 0.02, fresh cache per seed, no within-round reset), for
90,855 formal events. It preserves the checkpoint and subset hashes, records
child exits, enforces the remaining cumulative single-GPU budget, writes a
5-second heartbeat and automatically checks full trace order and absence of
EXPLOIT feedback before aggregating results. The GPU budget ledger records an
active reservation provisionally; while it runs, use the worker status's
`cumulative_charged_seconds` for elapsed usage rather than interpreting the
provisional maximum reservation as actual time.

Live status and log are the sibling files `mvr_cache.status.json` and
`mvr_cache.log`; final results are `mvr_cache/manifest.json` and
`mvr_cache/aggregate.json`. `results/mvr_cache/active-evaluation.json` points to
the active job. Other baselines can reuse the same shared arrays with their
existing Track-B runners, using the original canonical query file for ID lookup.
They must rerun on these exact selected IDs and orders: historical full-set
scores are not valid comparisons against this subset.

## Completed-run diagnosis (2026-10-20)

The frozen v1 run completed all 90,855 events with mean hit rate 1.00490%
and mean hit precision 47.62226%. CPU-only evidence is in
`results/mvr_cache/diagnosis-20261020/`; the measured run, checkpoint, masks,
and online parameters were left unchanged.

`scripts/diagnose_mvr_cache_run.py` reconstructs every candidate label from
the shared answer vectors and every conditional insertion/feedback update.
75,817 events (83.448% of all requests) have fewer than six observations for
the chosen cache entry. Native metadata starts with the two synthetic
observations `(0,0)` and `(1,1)`, so four real EXPLORE labels are required to
leave this forced-MISS state. Only 15,035 events are eligible for the native
probabilistic decision; 913 of those are hits (6.0725%). Final caches contain
23,867/23,920/23,925 entries, with about 1.25 real feedback observations per
entry on average. This is a local feedback sparsity issue, despite almost
every request receiving feedback globally.

`scripts/audit_mvr_cache_decision_replay.py` replays the unchanged native
`select_action`, logistic fit, rounded observations and Python RNG for all
three seeds. All 90,852 nonempty-cache decisions match exactly. Only the
normal-quantile calculation is vectorized, with 100 native scalar-parity
checks per seed. Native raw tau can be negative; the uniform-draw comparison
then means exploit probability one, not an invalid negative probability.
Expected hit precision on the fixed observed states is 47.6317%, consistent
with the measured result. Delta 0.02 governs the native exploration policy;
it is not an enforced 98% conditional accuracy filter on returned hits.
The added differential test compares the adapter with native callbacks after
the native queue drains, including labels, observation rounding, insertions
and hits. All three pairwise tests pass. Synchronous feedback is deliberately
different from racing the original benchmark's asynchronous updates against
its fixed 2ms sleep.

There is a real scoring-path inconsistency inherited from the pinned upstream
runtime. With cached segment tensors, `_select_nn_by_maxsim_with_query` calls
`_maxsim_from_tensors` directly, ignoring `mix_fullcos=True`. The uncached path
and training reward use `0.5*(MaxSim01+fullcos01)`. The earlier strict
checkpoint gate verifies policy reload, greedy boundaries and the manually
assembled mixed formula; it does **not** execute this cached production
branch. Thus its passing score check does not certify end-to-end runtime
score consistency. `scripts/audit_mvr_cache_score_path.py` reproduces the
actual branch on 20 outcome/score-stratified seed-42 pairs on CPU: native
scores match the recorded GPU scores within 4.18e-7, toggling the mix flag
has no effect, and the maximum mixed/runtime gap is 0.002036 (mean absolute
gap 0.000260). This sample demonstrates the defect but does not establish
the performance of a corrected run or prove it is the dominant cause.

Hit rate and precision use the same event definitions as upstream, replacing
source-group equality with the target's answer-cosine oracle. Graph-based
operational FN/TN in the main summary intentionally follow the common Track-B
protocol, not upstream `_score_step`, which tests the actual selected candidate.
The already-recorded `actual_candidate_confusion` agrees with reconstruction:
native-style mean recall is 2.33029% and FPR 0.66217%, versus the published
graph-based 1.74489% and 0.72508%. Hit rate and precision do not change.
Neither a missing positive graph edge nor a unique query ID is a negative
feedback label in this adapter.

The fixed candidate scores have AUROC 0.84319 and average precision 0.51905
against the target answer-cosine labels; only about 20.5% of selected candidates
are positive. The native English BGE tokenizer maps different prompts to the
same truncated/normalized input for 38 of 478 false-hit events across seeds.
These collisions include unrelated non-English prompts and long shared-prefix
inputs. Conversely, a Portuguese paraphrase in the inspected false-hit examples
falls below the answer-cosine cutoff despite matching prompt intent: the oracle
is a dataset proxy, not a human judgment of every reused answer. Neither these
examples nor the near-perfect, differently sampled source holdout AUROC establish
target deployment accuracy. Removing 2.25% of Track-B queries also removes
34.05% of the original graph's positive edges; no identical-config full-target
MVR run exists to isolate the causal effect of decontamination itself.

Any corrected mixed-score implementation needs a separate identity, an
integration-level score gate, and a fresh online run on the same frozen subset.
Do not overwrite the native-behavior result or tune thresholds on this test set.
