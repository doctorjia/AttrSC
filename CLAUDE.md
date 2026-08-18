# CLAUDE.md — Project Guidance for AttrSC

> Operational notes for AI agents (Claude / Cursor / Copilot) working in this
> repository. Adapted from `AGENTS.md`. For the design rationale, see
> `docs/superpowers/specs/2026-08-18-attrsc-no-rag-refactor-design.md`.

## Read this first

This repo implements **AttrSC** — a typed-attribute semantic response cache for
LLM systems. It is **deliberately a no-RAG pipeline**: there is no content
database, no document store, no retrieval-augmented prompt construction.

The active top-level package is `attrsc/`. The previous AttrHC RAG
implementation (ContentDB, FAISS index, retriever classes) has been moved to
`deprecated/` and is out of scope for new work.

## Hard rules — read before any edit

1. **Do not import from `attrhc.*`, `data_pipeline.*`, or `baselines.*` in
   new code.** `tests/test_no_legacy_imports.py` enforces this at test time
   (scans `.py`, `.sh`, `.yaml`). If you find yourself wanting to import such
   a symbol, lift the underlying pure logic into `attrsc/` instead.
2. **Do not introduce `ContentDB`, `Document`, `AttrRetriever`,
   `DenseRetriever`, `AttributeIndex`, `GeoCoordLookup`, `DocEnricher`,
   `SkylineRetriever`, `TypedSubmodular`, `doc_skyline_cache`, or any
   retrieval-side class** anywhere except inside docstrings explaining why
   they were removed.
3. **Do not add new code under `deprecated/`.** Move it; don't grow the
   historical subtree.
4. **No `pickle`.** Cache persistence is `JSONStore` (default) or
   `SQLiteStore`. Do not add a pickle-based path.
5. **`evidence` / `evidence_ids` on a cache entry is always `[]`** in this
   pipeline. The field is kept for backwards compatibility only.
6. **Do not commit without explicit user authorization.** The refactor was
   extensive but uncommitted; ask before `git commit`.

## Quick-start (entry points)

```python
from attrsc import AttrSCPipeline, HashEchoLLM
from attrsc.persistence import JSONStore

store = JSONStore('cache.json')                              # or SQLiteStore('cache.db')
pipeline = AttrSCPipeline(llm=HashEchoLLM(), cache_store=store)
result = pipeline.run('What is the capital of France?')
print(result.answer, result.cache_hit)
```

CLI: `python -m attrsc.cli --query "..." --cache-path cache.json [--llm hash_echo|mock]`

## Public API reference (lifted from `attrsc/__init__.py`)

| Symbol | Path | Notes |
|---|---|---|
| `AttrSCPipeline` | `attrsc.pipeline` | Three-step orchestrator: decompose → cache → (HIT: compose) / (MISS: LLM). |
| `PipelineResult` | `attrsc.pipeline` | `.answer`, `.cache_hit`, `.decomposed_subgoals`. |
| `build_prompt` | `attrsc.pipeline` | Pure prompt builder for the MISS path. |
| `compose_answer` | `attrsc.answer` | HIT-path answer constructor (verbatim for single-entry hits). |
| `AttrSC` | `attrsc.cache` | The two-tier lookup: `lookup_two_tier(query, decomposition)`. |
| `CacheEntry` | `attrsc.cache.entry` | Cached answer + decomposed subgoals; `evidence=[]` always. |
| `Decomposer` / `RuleBasedDecomposer` | `attrsc.decompose` | LLM-backed / regex+spaCy decomposers. |
| `JSONStore` / `SQLiteStore` | `attrsc.persistence` | Persistence backends. |
| `HashEchoLLM` / `MockLLM` | `attrsc.llm.base` | Deterministic LLM stubs; use in tests. |

## Common commands

```bash
# Smoke test the full pipeline (MISS -> HIT + persistence round-trip):
cd /root/AttrSC && python -c "
import sys; sys.path.insert(0, '/root/AttrSC')
from attrsc.pipeline import AttrSCPipeline
from attrsc.persistence import JSONStore
from attrsc.llm import base
import os, shutil
d = '/tmp/attrsc_smoke'
if os.path.exists(d): shutil.rmtree(d)
os.makedirs(d)
p = AttrSCPipeline(llm=base.HashEchoLLM(), cache_store=JSONStore(d + '/c.json'))
r1 = p.run('hello'); r2 = p.run('hello')
assert r2.cache_hit, 'expected HIT on second run'
print('OK', r1.cache_hit, r2.cache_hit)
"

# Run active tests:
cd /root/AttrSC && python -m pytest tests/ -x -q

# Run only the legacy-imports guard:
cd /root/AttrSC && python -m pytest tests/test_no_legacy_imports.py -v

# CLI:
cd /root/AttrSC && python -m attrsc.cli --query "Why is the sky blue?" --cache-path /tmp/c.json
```

## Project layout

```
attrsc/                       # active Python package (no RAG)
  pipeline.py                 # AttrSCPipeline (entry)
  answer.py                   # compose_answer (HIT path)
  cli.py                      # `python -m attrsc.cli`
  decompose/                  # query decomposition
  cache/                      # two-tier lookup + eviction + AEJ
  encoders/                   # text / typed attribute encoders
  llm/                        # LLMBackend + HashEchoLLM + MockLLM
  persistence/                # JSON / SQLite cache stores
  typing/                     # SubGoalPattern (note: shadows stdlib `typing`
                              #   only when sys.path includes the package
                              #   directory; use PYTHONPATH=. or `pip install -e .`)
deprecated/                   # legacy AttrHC RAG tree — read-only, do not extend
  attrhc/  baselines/  data_pipeline/  experiments/  scripts/
  examples/  tests/  cache_artifacts/
configs/                      # default / openai_compat / anthropic_compat yaml
examples/                     # toy_attrsc_static.py / toy_attrsc_adaptive.py
scripts/                      # only scripts that don't need ContentDB
tests/                        # active tests + test_no_legacy_imports.py guard
docs/superpowers/specs/2026-08-18-attrsc-no-rag-refactor-*.md    # design + plan
```

## Known non-blocking quirks

- `attrsc/typing/` shadows stdlib `typing` when you run `python /root/AttrSC/attrsc/cli.py` directly (the script's directory gets onto `sys.path`). Use `PYTHONPATH=/root/AttrSC` or `pip install -e .` to avoid the partial-init error. Not a real-package problem once installed.
- `attrsc/persistence/schema.py` still raises `NotImplementedError` from
  `from_entry()` and `to_entry()`. `AttrSCPipeline` works around this with
  inline converters; a clean implementation belongs in a follow-up PR.
- A handful of legacy tests (`test_answer_signature.py`,
  `test_synthetic_qa.py`) are deliberately `@pytest.mark.skip`'d because
  their underlying modules (e.g. `attrhc.cache.answer_signature`,
  `attrhc.offline.synthetic_qa`) were moved to `deprecated/`.

## Out-of-scope by design

| Subsystem | Where it lives now | When to reach for it |
|---|---|---|
| `ContentDB`, `AttrRetriever`, `DenseRetriever` | `deprecated/attrhc/retrieval/` | Never for new code. Only for reproducing the historical RAG-on numbers. |
| `data_pipeline.load_crag` / `load_msmarco` | `deprecated/data_pipeline/` | Only to rebuild the historical content pickles. |
| `baselines.{hybrid_search,self_query,…}` | `deprecated/baselines/` | Only to compare against semantic-cache baselines. |
| `experiments.exp_v7_main`, `…_crag_main`, etc. | `deprecated/experiments/` | Only to rerun VLDB-era ablations verbatim. |

When picking up a task that touches any of these, confirm with the user
that they want the legacy behavior; otherwise port the logic to `attrsc/`.
