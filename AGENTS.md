# AttrSC — Agent Notes

Active package: `attrsc/`.

This document describes the supported surface of the no-RAG AttrSC pipeline
(see `docs/superpowers/specs/2026-08-18-attrsc-no-rag-refactor-design.md`).
The legacy AttrSC / AttrHC RAG code lives under `deprecated/` and is out of
scope for new work.

## Entry points

| Symbol | Where | What it does |
|---|---|---|
| `AttrSCPipeline.run(query)` | `attrsc.pipeline` | Three-step pipeline: decompose -> cache lookup -> (HIT: compose) / (MISS: LLM + insert). Returns `PipelineResult`. |
| `compose_answer(entry, query)` | `attrsc.answer` | Build the HIT-path answer from the chosen cache entry (verbatim for single-entry HITs). |
| `JSONStore` / `SQLiteStore` | `attrsc.persistence` | Persistence backends. `JSONStore` is the default; both implement `load()` / `save()`. |
| `HashEchoLLM` | `attrsc.llm.base` | Deterministic LLM stub that echoes a hash of the prompt. Use for tests and offline smoke runs. |
| `MockLLM` | `attrsc.llm.base` | Deterministic LLM stub returning canned answers. |
| `Decomposer` | `attrsc.decompose` | LLM-backed query decomposer (requires a caller-supplied LLM). |
| `RuleBasedDecomposer` | `attrsc.decompose` | Deterministic, regex + spaCy NER decomposer. Default when no decomposer is passed to `AttrSCPipeline`. |
| `AttrSC.lookup_two_tier` | `attrsc.cache.attrsc` | Two-tier cache lookup (Tier 1 hard gate + Tier 2 closed-form tau). Returns `LookupResult{state, chosen_entries, ...}`. |

Public re-exports are listed in `attrsc/__init__.py`; importing `attrsc`
always succeeds even when optional subpackages are not yet wired up (lazy
load via module-level `__getattr__`).

## Persistence

JSON (default) or SQLite — **no `pickle`**. `JSONStore` writes one file per
cache store with an atomic temp-file + `os.replace`; `SQLiteStore` uses
stdlib `sqlite3` with one `entries` table and BLOB embeddings prefixed with
a `uint32_le dim` header. Both implement the same `load()` / `save()`
interface used by `AttrSCPipeline`.

## No-retrieval guarantee

The `attrsc/` package deliberately contains no `ContentDB`, no document
store, no FAISS / HNSW index, and no retrieval-augmented prompt construction.
`CacheEntry.evidence_ids` is always empty in this pipeline (the field is kept
for backwards compatibility only). The MISS path sends only the raw query to
the caller-supplied `LLMBackend` — no retrieved documents, no injected
context, no `AttrRetriever` / `DenseRetriever` / `plan_index`. Tier 2 lookup
is brute-force cosine over `self.entries`. A `tests/test_no_legacy_imports.py`
guard enforces that `attrsc/` never imports from `attrhc.*`, `data_pipeline.*`,
or `baselines.*`.

## Legacy

The following subtrees are historical only and are not part of the supported
surface — do not add new code or imports against them:

- `deprecated/attrhc/` — legacy AttrHC cache + RAG tree
- `deprecated/data_pipeline/` — content-database build scripts
- `deprecated/baselines/` — semantic-cache baseline implementations
- `deprecated/experiments/` — experiment runners against legacy pipeline
- `deprecated/scripts/` — ContentDB-dependent scripts
- `deprecated/cache_artifacts/` — prebuilt `content_db*.pkl`, `crag_*.pkl`, etc.

`deprecated/` is reachable as `deprecated.attrhc.*` for inspection but is
NOT installed by `pip install -e .`.