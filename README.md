<p align="center">
  <img src="docs/assets/attrsc_logo_ai.png" alt="AttrSC: attribute-aware answer reuse" width="540">
</p>

# Evaluating Semantic Caches by Answer Reusability and Net Token Savings

This repository is the code release for **Evaluating Semantic Caches by Answer Reusability and Net Token Savings** and the release page for the **AnswerReuse-Arena** benchmark. It contains AttrSC, the experiment runners, and the analysis code supporting the paper, including the SemCacheCombo analysis.

**AttrSC** is an attribute-aware semantic answer cache. It checks explicit query constraints before semantic matching, reuses a compatible cached answer on a HIT, and calls the supplied language model on a MISS. The supported library is a self-contained cache without retrieval-augmented generation.

**Release status:** preparation for the ICDE 2027 submission; the target release branch is `public-release`. The [AnswerReuse-Arena benchmark, frozen preparation inputs, and vector supplements](https://huggingface.co/datasets/DoctorJia/AnswerReuse-Arena) are published on Hugging Face. Final manuscript-specific run, annotation, and audit bundles remain pending publication. The offline example below is runnable without these assets; complete reproduction of the paper's numerical results requires the corresponding frozen artifacts.

## Repository Layout

```text
AttrSC/
├── attrsc/                         # Supported cache library
│   ├── pipeline.py                 # Decompose, look up, reuse or generate
│   ├── cache/                      # Typed gates, semantic admission, eviction
│   ├── decompose/                  # Rule-based and LLM-backed decomposition
│   ├── encoders/                   # Text and typed-attribute encoders
│   ├── llm/                        # Backend interfaces and offline stubs
│   └── persistence/                # JSON and SQLite stores
├── benchmarks/
│   ├── lmarena_paper/              # Frozen data, replay, judging, selection
│   ├── lmarena_stream/             # Shared adapters and runtime utilities
│   └── semcache_combo.py           # Supplementary three-method replay
├── baseline/                       # Current baseline wrappers and integration
├── configs/                        # Evaluation protocols and runtime grids
├── scripts/                        # Dataset construction and experiment CLIs
├── analysis/                       # Paper analysis, figures, and source audits
│   ├── lmarena_query_answer_similarity_20261111/
│   ├── lmarena_threshold_rationale_20261111/
│   └── semcache_combo_cross_source_similarity_20261107/
├── data/                           # Downloaded datasets; large files stay local
├── results/                        # Local run artifacts; excluded from Git
├── tests/                          # Library and experiment regression checks
├── docs/
│   ├── assets/                     # Project logo
│   └── experiments/                # Protocol and baseline documentation
├── pyproject.toml
└── LICENSE
```

`baseline/` and `benchmarks/lmarena_stream/` contain dependencies of the current runners. Historical RAG code under `deprecated/`, historical Track-B experiments, and superseded ablation results are outside the public-release scope. The attribute-gate and feedback ablations discussed in the current paper remain in scope.

## Environment

### Install the library and experiment dependencies

Use Linux with Python 3.11 for the experiment runners. The library supports Python 3.10 or newer. Run the following commands from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,embeddings,vector_store,plot]'
python -m pip install httpx pandas scikit-learn openpyxl datasets huggingface_hub
python -m spacy download en_core_web_sm
```

For the offline library example alone, `python -m pip install -e '.[dev]'` is sufficient. The library can fall back to regex extraction when the local spaCy model is absent. The paper runner requires `en_core_web_sm` and refuses this fallback. These installation commands set up the interfaces below; exact experimental environments must additionally match the package versions recorded with their frozen runs.

### Configure model services

The replay and judging configurations use Ollama services. Install [Ollama](https://docs.ollama.com/quickstart), start its server, and obtain the models required by the chosen experiment:

```bash
ollama serve
# In another terminal:
ollama pull qwen3-embedding:8b
ollama pull qwen3.5:9b
ollama pull llama3.1:8b
```

| Role | Model | Paper runner default endpoint |
| --- | --- | --- |
| Shared query embeddings and applicable online embedding calls | `qwen3-embedding:8b` | `http://127.0.0.1:6389` |
| Online verification/program construction and primary offline judge | `qwen3.5:9b` | `http://127.0.0.1:6388` |
| Secondary offline judge | `llama3.1:8b` | Supplied through `judge --url` |

A standard single Ollama service can be addressed at `http://127.0.0.1:11434` using `run --generation-url`, `run --embedding-url`, and `judge --url`. The commands below use that address. Model tags alone do not establish identical weights: the frozen [data protocol](configs/attrsc_lmarena_paper_v1.json) and [runtime configuration](configs/attrsc_lmarena_paper_runtime_v1.json) record the required digests. Token accounting also requires the local `Qwen/Qwen3.5-9B` tokenizer snapshot at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.

### Additional baseline environments

The main installation does not install every upstream baseline. Reference vCache is integrated against [vcache-project/vCache](https://github.com/vcache-project/vCache/tree/03126e11b4c511aa2c738d536ca03473ef8bdaf6) at commit `03126e11b4c511aa2c738d536ca03473ef8bdaf6`. Resolve its own dependencies before registering a vCache experiment; its NumPy/SciPy constraints differ from the broader version ranges allowed by this project's installation command.

MVR-Cache uses a separate Conda environment because its upstream package also imports as `vcache` and includes a custom HNSW extension. Its pinned source and dependency lock are in [baseline/mvr_cache](baseline/mvr_cache/). With Conda, a compiler, and a compatible CUDA driver installed:

```bash
bash scripts/setup_mvr_cache_environment.sh
conda activate mvr-cache
python scripts/check_mvr_cache_environment.py \
  --bge-model-path /absolute/path/to/bge-base-en-v1.5/snapshot \
  --device cuda:0 --output results/mvr-environment-check.json
```

Replace the model path with the downloaded BGE snapshot. The paper's `mvr_cache_online` adapter starts with fresh task state and learns from permitted online feedback; a historical source-trained splitter checkpoint is not a prerequisite for that adapter. Finish environment setup before registration and acceptance checks. Return to the main environment for the other examples.

## AnswerReuse-Arena and Hugging Face Source

### Dataset and distribution

AnswerReuse-Arena studies whether semantically similar requests can actually reuse an answer. Its source is [Arena Human Preference 140K](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k). The cleaned source contains 151,346 question-answer rows. The frozen benchmark contains **42,580 distinct prompts** and **256,993 semantic pairs**.

Pairs are selected by query cosine similarity **greater than 0.8**, without filtering on answer similarity. Exact prompt duplicates use the lowest source row as the canonical answer. The pair-level `is_equivalent` field is an **answer-embedding proxy** (`answer_sim >= 0.8`), not a human judgment of answer validity. The paper evaluation separately assesses the answer actually served in its conversational context.

**[AnswerReuse-Arena on Hugging Face](https://huggingface.co/datasets/DoctorJia/AnswerReuse-Arena) is available:** 48 release files totaling approximately **6.17 GB**. Pin dataset revision [`6b5c608e32691152525653576fc1059f3ef2c002`](https://huggingface.co/datasets/DoctorJia/AnswerReuse-Arena/tree/6b5c608e32691152525653576fc1059f3ef2c002) for this release. The layout separates the default evaluation assets from the optional construction supplement:

| Hugging Face directory | Contents | Expected local location |
| --- | --- | --- |
| `benchmark/` | Query table, semantic pairs, schema, provenance, hashes | `data/AnswerReuse-Arena/` |
| `paper/` | Eligible requests, context, source groups, splits, replay answers, token baseline, orders | `results/attrsc_lmarena_paper_v1/data/` |
| `evaluation_embeddings/` | Frozen 42,580 × 4,096 query vectors, text mapping, manifest | `results/attrsc_lmarena_six_caches/shared/` |
| `construction/` | Full query/answer vectors, canonical row mapping, cleaned QA source, mining and Figure 1 inputs, compatibility schema | Paths recorded in `restore_map.json` |

The first three components total approximately **934 MB**. The construction supplement is approximately **5.23 GB**, including two normalized float32 NumPy matrices totaling **4.96 GB** and approximately **248 MB** of cleaned QA data. It is needed to audit dataset construction and reproduce the full-source similarity analysis; ordinary benchmark replay uses the smaller evaluation vectors. The original approximately 12.1 GB Qdrant working database is not included; the portable NumPy matrices provide the released computation inputs. Raw original Arena conversations, tokenizer files, and the SemCache datasets remain pinned upstream downloads described in the dataset repository's `source_downloads.md` and `upstream_sources.json`.

The [dataset card](https://huggingface.co/datasets/DoctorJia/AnswerReuse-Arena/blob/6b5c608e32691152525653576fc1059f3ef2c002/README.md) provides `datasets.load_dataset` examples for the `queries` and `semantic_pairs` configurations, selective downloads, and hash-checked restoration commands. Use the released `restore.py` and `restore_map.json` to restore selected components into this checkout. The helper preserves different existing files and does not rewrite frozen manifests or registrations.

The prepared evaluation includes **42,572 eligible requests**: 8,542 calibration and 34,030 test requests. Eight requests are excluded because their required conversation context is unavailable. Splits use source groups rather than individual requests; zero-neighbor queries are retained.

### Schema

`benchmark/train.parquet`:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | int64 | Canonical benchmark query identifier |
| `prompt` | string | Query text |
| `ID_Set` | int64 | Unique identifier per exact prompt; not an answer-equivalence class |
| `dataset_name` | string | Dataset identifier retained from the frozen snapshot |
| `response_gpt-4.1-nano` | string | Retained source answer; the historical column name does not establish the generating model |
| `source_row_id` | int64 | Canonical row in the cleaned source |
| `source_occurrence_count` | int32 | Number of source occurrences represented |
| `semantic_neighbor_count` | int64 | Neighbors after exact-prompt deduplication |
| `equivalent_neighbor_count` | int64 | Neighbors satisfying the answer-similarity proxy |
| `non_equivalent_neighbor_count` | int64 | Neighbors failing that proxy |
| `max_query_sim` | float32 | Maximum query similarity recorded for the query |

`benchmark/semantic_pairs.parquet`:

| Field | Type | Meaning |
| --- | --- | --- |
| `pair_id` | int64 | Pair identifier |
| `query_id_1`, `query_id_2` | int64 | Endpoints in the query table |
| `source_row_id_1`, `source_row_id_2` | int64 | Canonical source rows |
| `query_sim`, `answer_sim` | float32 | Query and answer cosine similarities |
| `is_equivalent` | bool | Whether `answer_sim >= 0.8` |

After obtaining the dataset, inspect it directly with PyArrow:

```python
import pyarrow.parquet as pq
queries = pq.read_table("data/AnswerReuse-Arena/train.parquet")
pairs = pq.read_table("data/AnswerReuse-Arena/semantic_pairs.parquet")
print(queries.schema, queries.num_rows)
print(pairs.schema, pairs.num_rows)
```

### SemCacheCombo and pinned upstream sources

The SemCacheCombo component is included in this release. The frozen [SemBenchmarkCombo](https://huggingface.co/datasets/vCache/SemBenchmarkCombo) snapshot contains 27,500 requests: 24,000 classification requests and 3,500 LM Arena requests, with bundled 1,024-dimensional GTE query embeddings. The paper's cross-source analysis additionally reads [SemBenchmarkClassification](https://huggingface.co/datasets/vCache/SemBenchmarkClassification) for source membership and [SemBenchmarkLmArena](https://huggingface.co/datasets/vCache/SemBenchmarkLmArena) for the full-Arena comparison.

Download the three frozen inputs for that analysis:

```bash
hf download vCache/SemBenchmarkCombo train.parquet --repo-type dataset \
  --revision bc7e0ac3fe20e5ce0b0da9207d212f4d243bdf2a \
  --local-dir data/vCache_SemBenchmarkCombo
hf download vCache/SemBenchmarkClassification train.parquet --repo-type dataset \
  --revision 373719c21898ba0914b1934e88e0486de2420c02 \
  --local-dir data/vCache_SemBenchmarkClassification
hf download vCache/SemBenchmarkLmArena train.parquet --repo-type dataset \
  --revision c6f36229bef6a5f7936e5b9d982bd5766ef2f862 \
  --local-dir data/vCache_SemBenchmarkLmArena
```

File hashes, source composition, and the Combo schema are recorded in the [SemCacheCombo release manifest](analysis/public_release_inventory_20261111/semcache_combo_release_manifest.json). The large Parquet files are downloaded from Hugging Face and remain outside GitHub.

## AttrSC Workflow

### Library usage

```mermaid
flowchart LR
    Q[Query] --> D[Extract typed constraints and encode query]
    D --> G[Reject conflicting cached attributes]
    G --> S[Apply semantic admission rule]
    S -->|HIT| H[Return cached answer]
    S -->|MISS| L[Call supplied LLM with raw query]
    L --> I[Insert answer and persist cache]
```

The typed gate checks entity, category, time, numeric, and geographic constraints. Explicit conflicts reject reuse. Missing attributes are treated as unknown and compatible by default; the cache also supports a strict missing-attribute policy. `JSONStore` and `SQLiteStore` persist the library cache without pickle.

Run this offline example from an empty temporary cache:

```bash
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from attrsc.pipeline import AttrSCPipeline
from attrsc.persistence import JSONStore
from attrsc.llm.base import HashEchoLLM

with TemporaryDirectory(prefix="attrsc-demo-") as directory:
    pipeline = AttrSCPipeline(
        llm=HashEchoLLM(),
        cache_store=JSONStore(Path(directory) / "cache.json"),
    )
    first = pipeline.run("What is the capital of France?")
    second = pipeline.run("What is the capital of France?")
    assert not first.cache_hit and second.cache_hit
    assert first.answer == second.answer
    print("First request: MISS; repeated request: HIT")
PY
```

`HashEchoLLM` and the default hash encoder are deterministic test stubs. For real use, supply an LLM backend implementing `generate(prompt)` and a semantic encoder through `encoder=`. The library forwards the raw query on a MISS, without retrieved documents or injected decomposition text. The paper replay adapter uses frozen query vectors and its registered configuration; its AttrSC admission rule is a typed hard gate followed by a calibrated fixed cosine threshold. The library's optional adaptive-threshold machinery is not the paper adapter's rule.

### Prepare and register a paper experiment

The [preparation script](scripts/prepare_attrsc_lmarena_paper.py) requires the benchmark, cleaned QA table, all seven original Arena source shards, frozen evaluation embeddings, and the pinned tokenizer files. The benchmark, evaluation vectors, and cleaned QA table (`construction/source_qa/`) are available in the dataset release. Obtain the raw shards and tokenizer using the pinned [upstream download instructions](https://huggingface.co/datasets/DoctorJia/AnswerReuse-Arena/blob/6b5c608e32691152525653576fc1059f3ef2c002/source_downloads.md). Restore the raw source under `data/lmarena_arena_human_preference_140k/data/` and the cleaned table under `data/lmarena_arena_human_preference_140k_qa/` before running the commands below.

Set the tokenizer path to an actual local snapshot and choose a new output directory:

```bash
export ATTRSC_BUNDLE=results/reproduction/data
export ATTRSC_RUN_ROOT=results/reproduction/runs
export ATTRSC_TOKENIZER_DIR=/absolute/path/to/qwen3.5-9b/tokenizer/snapshot
export ATTRSC_EMBEDDING_DIR=results/attrsc_lmarena_six_caches/shared

python scripts/prepare_attrsc_lmarena_paper.py prepare \
  --output "$ATTRSC_BUNDLE" --config configs/attrsc_lmarena_paper_v1.json \
  --tokenizer-dir "$ATTRSC_TOKENIZER_DIR" \
  --embedding-dir "$ATTRSC_EMBEDDING_DIR"
python scripts/prepare_attrsc_lmarena_paper.py verify --output "$ATTRSC_BUNDLE"
python scripts/run_attrsc_lmarena_paper.py --bundle "$ATTRSC_BUNDLE" register \
  --config configs/attrsc_lmarena_paper_runtime_v1.json \
  --output "$ATTRSC_RUN_ROOT/registration.json"
```

The current verifier checks both hashes and the absolute asset paths stored in its manifest. Relocating an existing frozen bundle may therefore require restoring its recorded paths, or rebuilding a local bundle and registration with a new identity. Do not edit recorded paths or hashes to make an old identity appear unchanged. Preparation and immutable output stages require fresh destinations.

List the actual registered configuration IDs:

```bash
python - "$ATTRSC_RUN_ROOT/registration.json" <<'PY'
import json, sys
with open(sys.argv[1]) as handle:
    registration = json.load(handle)
for config_id, parameters in registration["configurations"]["attrsc"].items():
    print(config_id, parameters)
PY
```

Set `ATTRSC_CONFIG_ID` to one of those IDs. A short calibration pilot checks execution and service configuration:

```bash
export ATTRSC_CONFIG_ID=replace_with_a_registered_config_id
python scripts/run_attrsc_lmarena_paper.py --bundle "$ATTRSC_BUNDLE" run \
  --registration "$ATTRSC_RUN_ROOT/registration.json" --method attrsc \
  --config-id "$ATTRSC_CONFIG_ID" --split calibration --seed 142 \
  --purpose pilot --stop-after 100 --output "$ATTRSC_RUN_ROOT/pilot-attrsc" \
  --generation-url http://127.0.0.1:11434 \
  --embedding-url http://127.0.0.1:11434
```

A pilot is an execution check and is not eligible for formal analysis or operating-point selection.

### Required formal reproduction sequence

Formal runs require method-specific acceptance evidence matching the registration, implementation, runtime environment, and checks for serving semantics, billing, and recovery. MVR-Cache additionally requires CUDA, training, and reindex checks. The runner validates the referenced evidence files; these checks must be completed before supplying `--acceptance`. A new installation or a passing library smoke test alone does not constitute that evidence.

All commands in this sequence use `python scripts/run_attrsc_lmarena_paper.py --bundle "$ATTRSC_BUNDLE"` followed by the indicated subcommand. The global `--bundle` option precedes the subcommand.

| Stage | Subcommand and required inputs | Output and interpretation |
| --- | --- | --- |
| Calibration | `run --purpose formal --acceptance … --registration … --method … --config-id … --split calibration --seed … --output …` | Run every registered configuration for seeds **142, 143, 144**, with fresh cache state and distinct outputs. |
| Export judging tasks | `export-tasks --runs … --output …` | A directory containing `tasks.jsonl`, with event-to-task provenance. Pool the three orders for one method/configuration. |
| Judge served and reference answers | `judge --tasks …/tasks.jsonl --judge primary_judge --url … --tokenizer-dir … --output …` | Offline judgments and usage records; run the registered secondary-judgment procedure where required. |
| Independent audit and analysis | `analyze --registration … --runs … --judgments …/judgments.jsonl --audit … --output …` | Pooled estimates, uncertainty, unresolved bounds, and accounting. Audit records are separate from model judgments. |
| Freeze operating points | `select --registration … --analyses … --output …` | Select using complete calibration analyses only, including audit and billing evidence. Missing candidate coverage is `INCOMPLETE`. |
| Test | `run --purpose formal --acceptance … --registration … --method … --split test --seed … --points … --epsilon … --output …` | Evaluate the frozen point with fresh state for seeds **42, 43, 44**; do not tune or reselect on test results. |
| Score and report test results | Repeat task export, judging, audit, and analysis; then `export-table --registration … --points … --analyses … --output …` | Main table, representation-specific table, method variants, and linked analysis records. |

The current development grid contains eight method entries, twelve configurations per method, capacity 1,000, and risk targets `0.01`, `0.02`, and `0.05`. It also specifies source-group bootstrap uncertainty and a quality-difference constraint. This grid includes development variants beyond the manuscript's seven-cache comparison; the final paper release must identify the exact matching configuration and evidence set. Check [the protocol](configs/attrsc_lmarena_paper_v1.json) and each run's registration rather than assuming every available variant contributes to a paper table.

On a replay MISS, the evaluator reveals the archived canonical answer **after** the cache decision. The no-cache token baseline is a tokenizer-based counterfactual workload estimate, not a fresh generation receipt. Online verification, program construction, and applicable embedding calls are recorded separately. The original paper-v1 protocol requires independent human audit; later AI-audit protocols have different identifiers and must not be presented as human annotations.

### Dataset construction and Figure 1

The [dataset builder](scripts/build_attrsc_lmarena_dataset.py) accepts the full normalized arrays through `--query-vectors` and `--answer-vectors`, together with the cleaned source, import/mining manifests, and a reference-schema Parquet file. Use a new output directory and check `--help` for these input paths. The selected-query evaluation vectors alone cannot reconstruct the source-wide mining step.

The Figure 1 analysis is implemented in [compute_lower_band.py](analysis/lmarena_query_answer_similarity_20261111/compute_lower_band.py), [summarize.py](analysis/lmarena_query_answer_similarity_20261111/summarize.py), and [plot_threshold_rationale.py](analysis/lmarena_threshold_rationale_20261111/plot_threshold_rationale.py). Restore the full vectors, canonical row mapping, and pair inputs listed in the [construction manifest](analysis/public_release_inventory_20261111/construction_manifest.json) before using these scripts. The frozen benchmark and the later Figure 1 rescan differ by one pair at the float32 threshold boundary; retain their respective manifests rather than silently substituting one pair table for the other.

The original embedding build recorded the model tag but not its weight digest. Reuse the released vector files and their hashes for exact similarity reproduction; downloading a model with the same tag and re-embedding the text does not establish numerical equivalence.

### Reproduce the SemCacheCombo component

The paper's cross-source similarity analysis uses the three pinned datasets above and requires no LLM service:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
python analysis/semcache_combo_cross_source_similarity_20261107/analyze.py
```

The script enumerates all 84,000,000 classification–Arena pairs in the Combo snapshot and produces statistics and nearest-neighbor tables, with inline source-membership and numerical checks. The included [statistics](analysis/semcache_combo_cross_source_similarity_20261107/outputs/statistics.json) and [validation report](analysis/semcache_combo_cross_source_similarity_20261107/outputs/validation.json) record the existing run; the script does not regenerate that saved validation report.

A separate supplementary replay compares AttrSC, Krites, and Cortex using fixed thresholds, bundled GTE embeddings, no eviction, archived source answers on MISS, and a live Ollama verifier:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m benchmarks.semcache_combo \
  --output results/semcache_combo_reproduction/full --seeds 42 43 44 \
  --judge-url http://127.0.0.1:11434
python scripts/summarize_semcache_combo.py results/semcache_combo_reproduction
python scripts/plot_semcache_combo.py results/semcache_combo_reproduction
```

Only the Combo Parquet file is needed for this separate replay. Its class-agreement and replay-answer-agreement measures are proxies, and the thresholds are not calibrated to a common risk target. See the [SemCacheCombo protocol](docs/experiments/semcache-combo.md) for the implementation, provenance checks, and result interpretation.

### Local regression checks

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q \
  tests/test_pipeline.py tests/test_no_legacy_imports.py \
  tests/test_semcache_combo.py tests/test_krites_wrapper.py
```

These checks exercise cache behavior and the Combo adapters. They do not replace the formal experiment, audit, or result-reproduction steps.

## Reviewer Notes

> **Suggested review scope:** Check only the internal consistency of the paper and the designated version of this repository. For conclusions that require other papers or external code to verify, mark them as **“Not externally verified.”** This scope must be confirmed by the reviewer.

This is a proposed scope, subject to the reviewer's agreement and the venue's requirements. It does not waive reproducibility requirements or exclude reporting missing evidence and internal inconsistencies. When reviewing, record the paper version, repository commit, dataset revision, and protocol identifier; the mutable `public-release` branch name alone is not an immutable artifact identifier.

To interpret this release correctly:

- **Artifact status:** source code, a runnable example, configuration files, pilots, and completed audited experiments are different kinds of evidence. Pending downloads or final result bundles should be reported as unavailable, not inferred to exist.
- **Dataset names and labels:** some frozen files retain `attrsc_LMArena`, `attrsc lm arena`, or `response_gpt-4.1-nano` for compatibility. These names do not imply a different released benchmark or establish answer authorship. Pair similarity labels and class agreement do not establish answer correctness.
- **Representation and method scope:** the paper replay, offline hash-based example, and Combo GTE replay use different representations and protocols. MVR-Cache retains its native BGE representation. Compare results within their recorded conditions, and distinguish repository adapters from claims about upstream implementations.
- **Token and timing claims:** replayed answers, estimated no-cache tokens, measured online calls, and end-to-end deployment costs are distinct. A replay runtime or hit rate alone does not establish net token savings or application latency.
- **Audit provenance:** human judgments, model judgments, and AI-agent audits must retain their actual provenance. A model judgment or a configuration requesting a human audit is not evidence that human annotation was completed.
- **Historical material:** only the code, inputs, and outputs mapped to the designated paper version support its claims. Historical Track-B and superseded ablations are excluded from this release; current paper ablations and the reinstated SemCacheCombo analysis remain relevant.

## License

The AttrSC code and original repository documentation are released under the [MIT License](LICENSE).

Third-party datasets, conversation content, model outputs, model weights, and upstream baseline implementations retain their respective licenses and usage terms. The code license does not relicense those materials; consult the linked source dataset cards and upstream repositories before redistribution. The AnswerReuse-Arena release includes [source attribution and applicable dataset terms](https://huggingface.co/datasets/DoctorJia/AnswerReuse-Arena/blob/6b5c608e32691152525653576fc1059f3ef2c002/LICENSE.md), with a `cc-by-4.0` repository tag and the stated scope for source prompts, model answers, and original contributions.

The project logo was generated with AI using the built-in image-generation tool. Its prompt and provenance are recorded in [the logo provenance file](docs/assets/attrsc_logo_ai.provenance.json).
