# AttrSC

AttrSC is a typed-attribute semantic response cache for LLM systems. It
decomposes each incoming query into typed sub-goals (entity / time / numeric /
geo / semantic / raw), looks up a two-tier cache (hard gate + closed-form cosine
threshold), and on HIT returns the cached answer verbatim; on MISS it forwards
the raw query to a caller-supplied LLM and inserts the resulting answer back
into the cache. AttrSC is a self-contained caching layer — it does **not**
perform retrieval, does **not** consult a document store or content database,
and does **not** inject retrieved context into prompts.

## Pipeline (3 steps)

```text
query
   |
   v
(1) Decompose      -> Decomposition{sub_goals, raw_query, content_tokens}
   |
   v
(2) Cache lookup   -> two-tier (Tier 1 hard gate + Tier 2 closed-form tau)
   |
   +-- state == ALL  (HIT)  -> compose_answer(entry, query) -> PipelineResult
   |
   +-- state != ALL  (MISS) -> build_prompt(query) -> LLMBackend.generate
                              -> insert fresh CacheEntry -> PipelineResult
```

## Install

```bash
pip install -e .
```

Optional deps for the real text encoder and spaCy-based decomposer:

```bash
pip install sentence-transformers
python -m spacy download en_core_web_sm
```

## Quickstart

```python
from attrsc.pipeline import AttrSCPipeline
from attrsc.persistence import JSONStore
from attrsc.llm import base

store = JSONStore('cache.json')
pipeline = AttrSCPipeline(llm=base.HashEchoLLM(), cache_store=store)
print(pipeline.run('What is the capital of France?').answer)
```

On the first run the query is a MISS — `HashEchoLLM` returns a deterministic
echo of the prompt and the resulting `CacheEntry` is persisted to
`cache.json`. On any subsequent identical (or near-identical) query the cache
returns the stored answer and `cache_hit=True`.

Swap `HashEchoLLM()` for any object implementing
`.generate(prompt) -> str` (or `.generate(prompt) -> LLMResponse` with
`.text`) — for example `attrsc.llm.base.MockLLM()` for a deterministic mock,
or a real backend built with `attrsc.llm.build_llm(...)`.

## Tier 1 attribute policy

The default `AttrSC(gate_profile="typed")` gate compares the five explicit
constraint types independently: `entity`, `category`, `time`, `numeric`, and
`geo`. `raw` and `semantic` remain Tier-2-only. Explicit value conflicts are
hard failures; a type missing on either side is unknown by default
(`missing_attribute_policy="compatible"`). Use `"strict"` when missing typed
evidence must also fail. The legacy predicate/content-token/answer-head checks
remain available through `gate_profile="extended"`.

## LM Arena evaluation

The evaluator defaults to the project's primary local experiment models:
`qwen3-embedding:8b` for lookup embeddings and `qwen3.5:9b` for miss-path
generation. The fixed-cache benchmark measures lookup only, so it records the
LLM as the primary miss-path model without generating answers for misses.

```bash
python -m attrsc.evaluation.lmarena \
  --embedding-source ollama \
  --embedding-model qwen3-embedding:8b \
  --generation-model qwen3.5:9b \
  --classes 100 --warmup-per-class 1 --test-per-class 4
```

Use `--embedding-source parquet` only for a secondary comparison against the
embeddings bundled with `data/vCache_SemBenchmarkLmArena/train.parquet`.

### Persist all LM Arena QA embeddings in Qdrant

The streaming importer below embeds every `question` and `answer` in the
cleaned 140K dataset with the local `qwen3-embedding:8b` Ollama model:

```bash
pip install -e '.[vector_store]'
python scripts/embed_lmarena_qdrant.py
```

It writes two cosine collections, `lmarena_qa_queries_qwen3_embedding_8b` and
`lmarena_qa_answers_qwen3_embedding_8b`, under
`data/lmarena_arena_human_preference_140k_qa/qdrant_qwen3_embedding_8b/`.
Both collections use the parquet row number as point ID and include the
original text plus scalar metadata as payload. The atomic import manifest
makes the command safe to resume. Pass `--qdrant-url http://localhost:6333`
to target a separately running local Qdrant server.

## CLI

A smoke entry point is shipped with the package:

```bash
python -m attrsc.cli --query "What is the capital of France?" --cache-path cache.json
```

It runs the three-step pipeline against a `JSONStore` and a `HashEchoLLM`
(default; pass `--llm mock` for the trivial mock backend) and prints
`answer:` plus `cache_hit:` to stdout.

## Layout

```text
attrsc/
├── __init__.py        # public API + __version__
├── pipeline.py        # AttrSCPipeline: 3-step orchestrator
├── answer.py          # compose_answer + PipelineResult
├── cli.py             # python -m attrsc.cli
│
├── typing/            # SubGoal, SubGoalPattern
├── decompose/         # AttrType, SubGoal, Decomposer, RuleBasedDecomposer
├── encoders/          # TextEncoder, TimeEncoder, NumericEncoder, GeoEncoder
├── evaluation/        # SemBenchmarkLmArena fixed-cache evaluator
├── llm/               # LLMBackend, LLMResponse, HashEchoLLM, MockLLM, build_llm
├── cache/             # AttrSC (insert / lookup_two_tier), CacheEntry, tau_v5,
│                      #   tier2_lookup, eviction, three_signal, aej
└── persistence/       # JSONStore (default), SQLiteStore, EntryRecord
```

The full design doc lives at
[`docs/superpowers/specs/2026-08-18-attrsc-no-rag-refactor-design.md`](docs/superpowers/specs/2026-08-18-attrsc-no-rag-refactor-design.md).

## Legacy

The historical AttrSC pipeline — the RAG / retrieval-augmented variant built
on top of `attrhc/`, `data_pipeline/`, `baselines/`, `experiments/`, the
ContentDB-based scripts, and prebuilt pickle artifacts — lives under
[`deprecated/`](deprecated/). It is preserved for historical inspection only
and is **not** part of the supported surface. The new `attrsc/` package does
not import from `deprecated/`, and the legacy packages are not installed by
`pip install -e .`.

## Tests

```bash
pytest tests/
```
