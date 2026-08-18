# AttrSC No-RAG Refactor — Design

| Field | Value |
|---|---|
| Document | `/root/AttrSC/docs/superpowers/specs/2026-08-18-attrsc-no-rag-refactor-design.md` |
| Companion plan | `/root/AttrSC/docs/superpowers/specs/2026-08-18-attrsc-no-rag-refactor-plan.json` |
| Branch | `vldb-revision` |
| Status | DESIGN — approved, pending implementation |

---

## 1. Goals and Non-goals

### 1.1 Goals (concrete)

1. Create a **single, top-level Python package `attrsc/`** at the repository
   root that implements **only** the three-step pipeline:
   1. **Decompose** the input query into typed sub-goals (entity / time /
      numeric / geo / semantic / raw).
   2. **Two-tier AttrSC cache lookup** against the populated cache using the
      decomposed sub-goals and the encoded query.
   3. **Answer shaping**:
      - on HIT, compose the answer from the chosen cache entry (verbatim or
        via a tiny `compose_answer` helper);
      - on MISS, invoke a caller-supplied LLM backend using the **raw query
        only** (no retrieval, no context injection, no documents).

2. The new `attrsc/` package must be **self-contained**:
   - it MUST NOT import from `attrhc.*`, `data_pipeline.*`, or `baselines.*`;
   - it MUST NOT introduce stub `AttrRetriever` / `DenseRetriever` /
     `ContentDB` objects — retrieval is explicitly out of scope;
   - no RAG prompt construction that depends on retrieved documents;
   - no warmup scripts that depend on a retrieval-augmented generation
     pipeline.

3. **Cache entries keep an `evidence` field for backwards compatibility, but
   it is ALWAYS `None` in this pipeline** (no documents are ever associated
   with a hit).

4. **Persistence** MUST be JSON or SQLite (no `pickle`). The default
   implementation is JSON (one file per cache store); SQLite is optional.

5. The **`LLMBackend`** contract is broad: it accepts any object that
   implements `.generate(prompt) -> str` (or any object whose
   `.generate(...)` returns an `LLMResponse` with `.text`). The package
   also provides a deterministic `HashEchoLLM` for offline tests.

6. **Decompose + cache hit logic must be pure** (no `ContentDB`). The
   corresponding source code is **lifted verbatim** from
   `attrhc/decompose/*` and `attrhc/cache/{entry.py, attrhc.py, tau_v5.py,
   tier2_lookup_v5.py, three_signal.py, aej.py, eviction.py,
   online_learner.py, warmup_calibrator.py}` with import-path rewrites
   only (no semantic changes to algorithm).

7. The legacy code (`attrhc/`, `data_pipeline/`, `baselines/`, most of
   `experiments/`, ContentDB-dependent scripts, prebuilt pickle artifacts)
   moves to `deprecated/` so that historical context is preserved without
   influencing the new package.

### 1.2 Non-goals

- **No RAG / retrieval-augmented generation**. There is no retriever in the
  new pipeline, no document store, no top-k dense index, no ContentDB
  pickle, no FAISS index, no embeddings over document corpora.
- **No `pickle` serialization** of the cache. Persistence is JSON or
  SQLite only.
- **No new two-tier algorithm**. The Tier 1 / Tier 2 logic from
  `attrhc.cache.attrhc` is preserved verbatim — only its location and
  import path change.
- **No new learner algorithm**. The closed-form `tau_v5` is the production
  threshold; `online_learner.py` and `warmup_calibrator.py` are preserved
  because they are part of the verified surface (`AGENTS.md` API surface)
  but they are NOT used by the new pipeline's hot path.
- **No compatibility shims** that let `attrhc.*` code import from
  `attrsc.*` or vice versa. The two trees are strictly separated.
- **No test rewrites** for code that lives under `deprecated/`. Existing
  tests that import from `attrhc.*`, `data_pipeline.*`, or `baselines.*`
  move with the code and keep running in their existing form (or stop
  running if their dependencies are removed — that is the user's intent
  per the brief).

---

## 2. Target package topology

### 2.1 New `attrsc/` package (the only entry point)

```text
attrsc/
├── __init__.py                 # public API re-exports + __version__
├── pipeline.py                 # AttrSCPipeline: 3-step orchestrator
├── answer.py                   # PipelineResult dataclass + compose_answer
├── cli.py                      # python -m attrsc entry point (CLI smoke)
│
├── typing/
│   ├── __init__.py
│   └── subgoal.py              # SubGoal, SubGoalPattern, Attribute schemas
│                                # (re-exports attrsc.decompose.schema types
│                                #  + SubGoalPattern for cache-key use)
│
├── decompose/
│   ├── __init__.py             # public surface: schema + Decomposer + RuleBasedDecomposer
│   ├── schema.py               # AttrType, Op, SubGoal, EntitySubGoal, TimeSubGoal,
│   │                           # NumericSubGoal, GeoSubGoal, RawSubGoal, SemanticSubGoal,
│   │                           # Decomposition   (lifted verbatim)
│   ├── decomposer.py           # LLM-based Decomposer (lifted verbatim, import rewrite)
│   ├── rule_based.py           # RuleBasedDecomposer + extract_* helpers
│   │                           # (lifted verbatim; attr_index dependency removed — None)
│   └── prompts.py              # DECOMPOSE_SYSTEM / ICL_EXAMPLES / build_user_prompt
│
├── encoders/
│   ├── __init__.py             # re-exports TextEncoder, TimeEncoder, NumericEncoder, GeoEncoder
│   ├── text_encoder.py         # TextEncoder + OpenAIEmbedding (lifted verbatim)
│   ├── time_encoder.py         # TimeEncoder (lifted verbatim)
│   ├── numeric_encoder.py      # NumericEncoder (lifted verbatim)
│   └── geo_encoder.py          # GeoEncoder (lifted verbatim)
│
├── llm/
│   ├── __init__.py             # re-exports LLMBackend, LLMResponse, build_llm,
│   │                           #          HashEchoLLM, MockLLM
│   └── base.py                 # ABC + dataclass + factory + HashEchoLLM
│                                # (lifted from attrhc.llm.base; HashEchoLLM added;
│                                #  qwen_local / openai_compat / ollama / minimax
│                                #  variants remain available but are optional deps)
│
├── cache/
│   ├── __init__.py             # re-exports the public cache surface
│   ├── attrsc.py               # AttrSC: insert / lookup_two_tier / lookup_two_tier_v5 /
│   │                           #       soft_lookup / eviction / persistence hooks
│   │                           # (lifted from attrhc.cache.attrhc; pickle support REMOVED;
│   │                           #  PlanIndex dependency removed)
│   ├── entry.py                # CacheEntry, AttributeBucket, AttrPayload
│   │                           # (lifted verbatim, evidence field kept as None)
│   ├── tau_v5.py               # compute_tau_v5 + components (lifted verbatim)
│   ├── tier2_lookup.py         # lookup_tier2_adaptive + Tier2Result + tier2_to_lookup_result
│   │                           # (lifted verbatim; only import path changes for retrieval helper,
│   │                           #  which is replaced by a pure helper inside attrsc.cache)
│   ├── tier2_lookup_v5.py      # lookup_tier2_v5 + Tier2V5Result (lifted verbatim;
│   │                           #  the legacy retrieval._key_terms import is replaced
│   │                           #  with a local pure helper that derives key terms
│   │                           #  from sub-goals directly)
│   ├── three_signal.py         # omega / phi_attr / phi_pres + static proxies
│   │                           # (lifted verbatim; skyline dependency removed)
│   ├── eviction.py             # eviction_score + evict_to_capacity (lifted verbatim)
│   ├── online_learner.py       # PerEntryOnlineLearner + FALLBACK_THRESHOLD
│   │                           # (lifted verbatim; remains for ablation surface)
│   ├── warmup_calibrator.py    # WarmupCalibrator + CalibrationQuery + CalibrationRecord
│   │                           # (lifted verbatim; retriever hook becomes a no-op
│   │                           #  so AEJ receives empty docs → neutral score)
│   └── aej.py                  # AttributeEnhancedJudge (lifted verbatim;
│                                #  no retrieval context — used only as ablation oracle)
│
└── persistence/
    ├── __init__.py             # re-exports: CacheStore, JSONStore, SQLiteStore
    ├── schema.py               # EntryRecord (JSON-friendly) + schema-version constant
    ├── json_store.py           # JSONStore: load / save / atomic write
    └── sqlite_store.py         # SQLiteStore: load / save / append / replace
                                 # (uses stdlib sqlite3; one table, BLOB for query_embedding)
```

### 2.2 What moves into `deprecated/`

```text
deprecated/
├── attrhc/                     # full attrhc/ tree moved here as a single sub-tree
│   └── (mirror of attrhc/cache, decompose, encoders, llm, metrics,
│         rag, retrieval, evaluator, utils, verifier, offline, config)
├── data_pipeline/              # moved
├── baselines/                  # moved
├── experiments/                # moved EXCEPT any new attrsc_main.py if added later
├── scripts/                    # ContentDB-dependent scripts moved
├── cache/                      # prebuilt content_db pickles moved here as
│   └── cache_artifacts/        # cache_artifacts/ (read-only historical context)
├── tests/                      # tests that target attrhc/data_pipeline/baselines
│   └── attrhc_tests/           # moved under deprecated/tests/attrhc_tests/
├── docs_archive/               # any docs that referenced attrhc by name
│                               # (the in-tree docs/AttrSC_design_v5.md stays
│                               #  in docs/; this is for shadow copies only)
└── README.md                   # pointer to the new attrsc/ entry point
```

> All moves use `git mv` to preserve history.

### 2.3 What stays at the repo root

```text
AttrSC/
├── attrsc/                     # ← NEW entry point (this design)
├── deprecated/                 # ← historical artifacts (moved here)
├── configs/                    # updated to point at attrsc.* paths
├── docs/                       # design docs; new design doc lives here
├── tests/                      # NEW attrsc-only tests live here
├── pyproject.toml              # updated package include list (only attrsc*)
├── README.md                   # rewritten to describe attrsc/ pipeline
├── LICENSE
└── uv.lock
```

---

## 3. Pipeline semantics

### 3.1 Three-step flow (per request)

```text
query: str
   │
   ▼
(1) Decompose
    attrsc.decompose.Decomposer(query) ──OR── RuleBasedDecomposer(query)
       → Decomposition{sub_goals: list[SubGoal], content_tokens: set[str], raw_query}
   │
   ▼
(2) Encode
    TextEncoder.encode([query])  → np.ndarray   (dim = model dim)
   │
   ▼
(3) Cache lookup (two-tier)
    AttrSC.lookup_two_tier_v5(decomp.sub_goals, query_emb, query=query, ...)
       → LookupResult{state, chosen_entries, residual_goals, answer?, ...}
   │
   ├── state == ALL  → answer = compose_answer(chosen_entries)
   │                   (HIT  → return as PipelineResult, cache_hit=True,
   │                    do NOT invoke LLM)
   │
   └── state != ALL  → answer = LLMBackend.generate(prompt_for(query))
                       (MISS → invoke LLM with raw query only;
                        after LLM returns, build a CacheEntry + insert)
```

### 3.2 Hit / Miss decision contract

The hit / miss decision is made by `AttrSC.lookup_two_tier_v5`, which is
the v5 closed-form τ path. The decision is **explicit**:

- **HIT (state == ALL)**: Tier 1 hard gate passes AND
  `cos(query_emb, best_entry.query_emb) >= τ(best_entry, query)` where
  τ is computed from explicit conflict (Ψ_exp), domain volatility V(e),
  explicit anchoring A_exp(q), and structural conflict Ψ_struct — see
  `attrsc/cache/tau_v5.py`. The cache returns
  `LookupResult{state=ALL, chosen_entries=[e], answer=e.answer, ...}`.
  Pipeline returns immediately. **No LLM is invoked.**

- **MISS (state == NONE)**: Tier 1 rejected all entries, OR Tier 2 cosine
  fell below τ. The pipeline invokes the LLM backend with the raw query
  alone (see §3.3). After the LLM returns, the pipeline assembles a
  fresh `CacheEntry` and inserts it.

### 3.3 Answer shaping contract (MISS path)

The prompt sent to the LLM on a MISS is built by `attrsc.answer.build_prompt(query)`
and looks like:

```text
You are answering a single user query.
Use only your own knowledge — no external retrieval is available.

Query: {query}

Answer:
```

The contract is **explicit**:

- the prompt carries the **raw query string only**;
- there is no `evidence` / context / retrieved-document block;
- there is no RAG-style "use the following context" preamble;
- the LLM response (after `.strip()`) becomes the answer.

After the LLM returns, the pipeline:

1. constructs a new `CacheEntry` by re-decomposing the query with the
   same decomposer and encoding the query + each typed attribute payload
   with the same encoders;
3. sets `entry.evidence = []` (kept for backwards compatibility; always
   empty in this pipeline);
4. calls `cache.insert(entry)` so subsequent identical / paraphrased
   queries can be served from the cache.

### 3.4 Answer shaping contract (HIT path)

`attrsc.answer.compose_answer(entries)` is intentionally tiny:

```python
def compose_answer(entries: list[CacheEntry]) -> str:
    if not entries:
        return ""
    if len(entries) == 1:
        return entries[0].answer
    return " ; ".join(e.answer for e in entries if e.answer)
```

- Single-entry HIT: return the entry's `answer` verbatim.
- Multi-entry HIT (theoretical, since `lookup_two_tier_v5` only returns
  one chosen entry): join with `; ` separator.
- Empty: empty string.

There is NO rewriting, NO LLM re-summarization, NO citation injection —
the cache hit is byte-identical to the stored answer.

### 3.5 `PipelineResult`

```python
@dataclass
class PipelineResult:
    answer: str
    cache_hit: bool
    decomposed_subgoals: list[SubGoal]
    chosen_entry_ids: list[str]     # empty on MISS
    lookup_debug: dict             # cos, tau, psi_exp, v_e, a_exp, psi_struct
    llm_prompt: str | None         # set on MISS; None on HIT
```

---

## 4. Cache schema

### 4.1 `CacheEntry` (in-memory, runtime)

```python
@dataclass
class CacheEntry:
    query: str                                  # original query text
    answer: str                                 # stored answer
    query_embedding: np.ndarray                 # unit-normalised float32
    buckets: dict[AttrType, AttributeBucket]    # typed attribute payloads
    evidence_ids: list[str]                     # ALWAYS [] in this pipeline
                                                #   (kept for backwards compat;
                                                #    RAG-derived ids no longer populated)
    created_at: float
    last_hit_at: float
    hit_count: int
    confidence: float                          # EWMA-updated; seed 0.7
    answer_embedding: np.ndarray | None         # encoded answer; set at write-back
    priority: str                               # "original" | "derived"
    time_ranges: list[tuple[float, float]]      # unix-ts pairs
    numeric_vals: list[float]                   # raw numeric values
    answer_token_len: int
    content_tokens: set[str]                    # POS-based NOUN/PROPN/VERB/ADJ
    entry_id: str                               # 16-hex uuid
    # Tier-2 online stats
    tier2_exposure_count: int
    tier2_cos_sum: float
    # Per-entry learner (ablation only; not used by production v5 path)
    learner_observations: list
    learner_coefs: tuple | None
    learner_pending: int
    # Query-level metadata (warmup-inject time)
    query_op: str
    predicate: str
    has_deictic: bool
    polar_tokens: frozenset
    answer_head: str
```

The dataclass is **identical to `attrhc.cache.entry.CacheEntry`** except
that the docstring is updated to state `evidence_ids` is always empty in
this pipeline. No behavioural change.

### 4.2 `AttrPayload` and `AttributeBucket`

Lifted verbatim from `attrhc/cache/entry.py`:

```python
@dataclass
class AttrPayload:
    value: Any
    embedding: np.ndarray
    raw_text: str = ""

@dataclass
class AttributeBucket:
    attr_type: AttrType
    payloads: list[AttrPayload] = field(default_factory=list)
```

### 4.3 Stored vs. runtime separation

| Field | Runtime (`CacheEntry`) | On disk (`EntryRecord`) |
|---|---|---|
| `query` | str | str |
| `answer` | str | str |
| `query_embedding` | `np.ndarray` float32 | list[float] (JSON) / BLOB (SQLite) |
| `answer_embedding` | `np.ndarray` or None | list[float] or None |
| `buckets` | dict[AttrType, AttributeBucket] | list[BucketRecord] |
| `evidence_ids` | list[str] (always []) | list[str] (always []) |
| `confidence` | float | float |
| `created_at` | float (unix) | float (unix) |
| `last_hit_at` | float (unix) | float (unix) |
| `hit_count` | int | int |
| `priority` | str | str |
| `time_ranges` | list[tuple[float, float]] | list[list[float]] |
| `numeric_vals` | list[float] | list[float] |
| `answer_token_len` | int | int |
| `content_tokens` | set[str] | list[str] (sorted) |
| `entry_id` | str | str |
| `query_op`, `predicate`, `has_deictic`, `polar_tokens`, `answer_head` | preserved | preserved |
| Tier-2 stats | preserved | preserved |
| Learner state | preserved (ablation) | preserved (ablation) |

`attrsc/persistence/schema.py` defines `EntryRecord` (a JSON-friendly
mirror of `CacheEntry`) with `to_entry()` / `from_entry()` conversion
methods. The conversion is one-way during round-trips; the in-memory
runtime object is the source of truth inside a session.

---

## 5. Persistence layer design

### 5.1 JSON (default)

- One file per cache store: `<store_path>.json`
- Top-level shape:

  ```json
  {
    "schema_version": 1,
    "encoder_model": "BAAI/bge-base-en-v1.5",
    "created_at": 1755513600.0,
    "entries": [
      {
        "entry_id": "abc123...",
        "query": "Who founded Microsoft?",
        "answer": "Bill Gates and Paul Allen",
        "query_embedding": [0.012, -0.034, ...],
        "answer_embedding": [0.021, ...] | null,
        "buckets": [
          {
            "attr_type": "entity",
            "payloads": [
              {"value": "Microsoft", "raw_text": "Microsoft", "embedding": [0.012, ...]}
            ]
          }
        ],
        "evidence_ids": [],
        "confidence": 0.7,
        "created_at": 1755513600.0,
        "last_hit_at": 1755513600.0,
        "hit_count": 0,
        "priority": "original",
        "time_ranges": [[2023.0, 2023.0]],
        "numeric_vals": [1.5],
        "answer_token_len": 5,
        "content_tokens": ["microsoft", "founder"],
        "tier2_exposure_count": 0,
        "tier2_cos_sum": 0.0,
        "query_op": "lookup",
        "predicate": "found",
        "has_deictic": false,
        "polar_tokens": [],
        "answer_head": "__syn_4__"
      }
    ]
  }
  ```

- Atomic write: write to `path + ".tmp"`, then `os.replace`.
- `embeddings` are encoded as JSON arrays of float (16-32 significant
  digits via `json.dumps` default). Round-trip is lossless for float32.

### 5.2 SQLite (optional)

- One file per store: `<store_path>.sqlite`
- One table: `entries(entry_id TEXT PRIMARY KEY, query TEXT, answer TEXT,
  query_embedding BLOB, answer_embedding BLOB, buckets_json TEXT,
  evidence_ids_json TEXT, confidence REAL, created_at REAL, last_hit_at
  REAL, hit_count INTEGER, priority TEXT, time_ranges_json TEXT,
  numeric_vals_json TEXT, answer_token_len INTEGER, content_tokens_json
  TEXT, tier2_exposure_count INTEGER, tier2_cos_sum REAL, query_op TEXT,
  predicate TEXT, has_deictic INTEGER, polar_tokens_json TEXT,
  answer_head TEXT)`
- BLOB layout for `query_embedding` / `answer_embedding`:
  `<uint32_le dim><float32*dim bytes>` (numpy `tobytes()` with a header
  so dim is recoverable). Reconstruction: read dim header, then
  `np.frombuffer(rest, dtype=np.float32)`.
- `buckets_json`, `evidence_ids_json`, `time_ranges_json`,
  `numeric_vals_json`, `content_tokens_json`, `polar_tokens_json` are
  stored as JSON TEXT columns (matching the JSON-store shape).

### 5.3 Common interface

```python
class CacheStore(Protocol):
    def load(self) -> list[CacheEntry]: ...
    def save(self, entries: list[CacheEntry]) -> None: ...
```

`JSONStore` and `SQLiteStore` both implement this protocol. `AttrSC` uses
it through two methods:

```python
class AttrSC:
    def save(self, store: CacheStore) -> None: ...
    @classmethod
    def load(cls, store: CacheStore, *, max_capacity: int = 1000) -> "AttrSC": ...
```

The legacy `save_state(path)` / `load_state(path)` methods (pickle) are
**removed** in the new package.

---

## 6. SubGoal / SubGoalPattern typing

### 6.1 SubGoal (existing, lifted verbatim from `attrhc.decompose.schema`)

The typed sub-goal schema is unchanged:

- `AttrType` (enum): `ENTITY | CATEGORY | TIME | NUMERIC | GEO | RAW | SEMANTIC`
- `Op` (enum): `EXISTENCE | COMPARISON | AGGREGATION | RANKING | CLUSTERING | TEMPORAL_DIFF | LOOKUP`
- Sub-goals: `EntitySubGoal`, `TimeSubGoal`, `NumericSubGoal`,
  `GeoSubGoal`, `RawSubGoal`, `SemanticSubGoal`
- `Decomposition`: container with `sub_goals`, `raw_query`,
  `content_tokens: set[str]`

### 6.2 `SubGoalPattern` (NEW — for cache-key construction)

`SubGoalPattern` is a thin JSON-serialisable wrapper used to derive a
deterministic cache key from a `Decomposition`. It is **not** used as a
primary key (the primary key is `entry.entry_id`); it is used for
inspection / debugging / CLI display.

```python
@dataclass(frozen=True)
class SubGoalPattern:
    """JSON-friendly normalised view of one SubGoal."""
    type: str          # AttrType value, e.g. "entity"
    op: str            # Op value, e.g. "lookup"
    value: str | None  # EntitySubGoal.value / GeoSubGoal.name / RawSubGoal.description
    start: str | None  # TimeSubGoal.start
    end: str | None    # TimeSubGoal.end
    unit: str | None   # NumericSubGoal.unit
    confidence: float

    @classmethod
    def from_subgoal(cls, g: SubGoal) -> "SubGoalPattern": ...

    def to_dict(self) -> dict: ...
    @classmethod
    def from_dict(cls, d: dict) -> "SubGoalPattern": ...
```

`SubGoalPattern` does NOT contain embeddings — embeddings live on the
`CacheEntry` (or on each `AttrPayload.embedding`). It is purely a
schema-level fingerprint of the typed attribute.

### 6.3 Serialisation

- All `SubGoal` subclasses already serialise via
  `g.model_dump(mode="json")` (Pydantic v2). The package preserves this.
- `SubGoalPattern.to_dict()` / `from_dict()` are explicit JSON-safe
  helpers; they are what `JSONStore` writes into the `buckets` /
  `content_tokens` blocks.
- Embeddings are stored as `list[float]` (JSON) or as a BLOB with a
  `uint32_le dim` header (SQLite) — see §5.

---

## 7. Decomposer and cache lookup origin

### 7.1 Why lift verbatim

The decomposer (`attrhc/decompose/*.py`) and cache lookup
(`attrhc/cache/{attrhc.py, entry.py, tau_v5.py, three_signal.py, ...}`)
are **pure** modules — they depend only on `numpy`, `pydantic`,
`rapidfuzz`, and (for the decomposer) `spacy`. None of them reference
`attrhc.retrieval`, `attrhc.rag`, or `ContentDB`. The retrieval-only
imports are limited to:

- `attrhc.cache.attrhc._key_terms` helper (in `attrhc.retrieval.skyline_retriever`)
  → replaced by a local pure helper in `attrsc.cache.tier2_lookup_v5`.
- `attrhc.cache.warmup_calibrator.retriever` hook → becomes a no-op
  (`retriever=None` is the supported config in this pipeline).
- `attrhc.decompose.rule_based.parse_ts_range` (lazy import in
  `attrhc.retrieval.doc_enricher`) → replaced by a local pure parser
  in `attrsc.decompose.rule_based` (the existing parser is already
  regex-based and has no I/O; it's a direct copy).

The lift is therefore mechanical and source-equivalent.

### 7.2 Source → target map

| Source (`attrhc/...`) | Target (`attrsc/...`) | Rewrite rules |
|---|---|---|
| `attrhc/__init__.py` | `attrsc/__init__.py` | Rewrite to re-export the new public API; set `__version__ = "0.2.0"`. |
| `attrhc/decompose/__init__.py` | `attrsc/decompose/__init__.py` | Rewrite imports to `from .schema ...` and `from .decomposer / .rule_based`. No external deps. |
| `attrhc/decompose/schema.py` | `attrsc/decompose/schema.py` | Verbatim (no `attrhc` references). |
| `attrhc/decompose/prompts.py` | `attrsc/decompose/prompts.py` | Verbatim. |
| `attrhc/decompose/decomposer.py` | `attrsc/decompose/decomposer.py` | Verbatim except `from ..llm.base import LLMBackend` → `from ..llm.base import LLMBackend`. |
| `attrhc/decompose/rule_based.py` | `attrsc/decompose/rule_based.py` | Verbatim; remove the lazy `from ..retrieval.doc_enricher import parse_ts_range` (replace with local pure `parse_ts_range` copied from `attrhc/retrieval/doc_enricher.py`'s top-level function — same algorithm, no I/O). |
| `attrhc/encoders/{__init__,text,time,numeric,geo}_encoder.py` | `attrsc/encoders/...` | Verbatim. |
| `attrhc/llm/__init__.py` | `attrsc/llm/__init__.py` | Re-export `LLMBackend, LLMResponse, HashEchoLLM, MockLLM, build_llm`. |
| `attrhc/llm/base.py` | `attrsc/llm/base.py` | Verbatim + add `HashEchoLLM` class (deterministic; echoes hash(prompt)). |
| `attrhc/cache/__init__.py` | `attrsc/cache/__init__.py` | Re-export the public surface; drop `plan_index` import. |
| `attrhc/cache/entry.py` | `attrsc/cache/entry.py` | Verbatim except docstring updated to mark `evidence_ids` always-empty. |
| `attrhc/cache/attrhc.py` | `attrsc/cache/attrsc.py` | Verbatim except: drop `PlanIndex` (replace with `None` no-op); drop `pickle` `save_state`/`load_state`; add `save(store)`/`load(cls, store)` hooks. |
| `attrhc/cache/tau_v5.py` | `attrsc/cache/tau_v5.py` | Verbatim; rename `from attrhc.cache.attrhc import AttrType` → `from .entry import AttrType` (via module-level re-import). |
| `attrhc/cache/tier2_lookup.py` | `attrsc/cache/tier2_lookup.py` | Verbatim; replace `from ..retrieval.skyline_retriever import _key_terms` with local `_key_terms` helper (algorithmic equivalent that scans sub-goal values/tokens). |
| `attrhc/cache/tier2_lookup_v5.py` | `attrsc/cache/tier2_lookup_v5.py` | Verbatim; same `_key_terms` replacement. |
| `attrhc/cache/three_signal.py` | `attrsc/cache/three_signal.py` | Verbatim; remove `from .skyline.typed_skyline import compute_omega` lazy import (replace with a pure binned-cosine implementation). |
| `attrhc/cache/eviction.py` | `attrsc/cache/eviction.py` | Verbatim. |
| `attrhc/cache/online_learner.py` | `attrsc/cache/online_learner.py` | Verbatim; remains for ablation surface. |
| `attrhc/cache/warmup_calibrator.py` | `attrsc/cache/warmup_calibrator.py` | Verbatim; `retriever` argument kept for API compat but always passed `None` from this pipeline's warmup scripts. |
| `attrhc/cache/aej.py` | `attrsc/cache/aej.py` | Verbatim. |

### 7.3 Lifted module invariants

After the lift, the following properties MUST hold (verified by the
`tests/` suite — see §10):

1. `attrsc.cache.attrsc.lookup_two_tier` and
   `attrsc.cache.tier2_lookup_v5.lookup_tier2_v5` produce **identical**
   hit/miss decisions to the legacy `attrhc.cache.attrhc.lookup_two_tier`
   and `attrhc.cache.tier2_lookup_v5.lookup_tier2_v5` on the same
   `(query_emb, sub_goals)` input.
2. `attrsc.decompose.RuleBasedDecomposer` produces **identical**
   `Decomposition` objects to `attrhc.decompose.RuleBasedDecomposer` on
   the same query (modulo the removed `attr_index` enrichment, which
   `attrsc/` simply does not pass).
3. `attrsc.decompose.Decomposer` with `MockLLM` falls back to the same
   `RawSubGoal`-only decomposition as the legacy code.
4. `attrsc.persistence.JSONStore.save/load` round-trips every
   `CacheEntry` byte-equal to the in-memory representation for all
   fields except `query_embedding` (which goes through
   `tolist()` / `np.asarray`).

---

## 8. Migration strategy

### 8.1 What moves into `deprecated/`

Use `git mv` to preserve history. Each move is one work group in the
plan JSON:

| Source | Target | Notes |
|---|---|---|
| `attrhc/` | `deprecated/attrhc/` | whole tree |
| `data_pipeline/` | `deprecated/data_pipeline/` | whole tree |
| `baselines/` | `deprecated/baselines/` | whole tree |
| `experiments/` | `deprecated/experiments/` | all files |
| `scripts/` (ContentDB-dependent subset) | `deprecated/scripts/` | see plan for the file list |
| `cache/` | `deprecated/cache_artifacts/` | prebuilt `content_db*.pkl`, `crag_*.pkl`, `vldb_*` |
| `tests/` (attrhc/data_pipeline/baselines-dependent) | `deprecated/tests/attrhc_tests/` | see plan for the file list |

`docs/AttrSC_design_v5.md`, `docs/cache_eviction_theory.md`,
`docs/tier1-completeness-and-tier2-derivation.md`,
`docs/vldb-revision-plan.md` remain in `docs/` — they are design history
that the new spec cites. A new `docs/AttrSC_no_rag.md` (this document)
replaces them as the canonical design entry point.

### 8.2 How legacy imports stop affecting new code

After the moves:

1. `pyproject.toml`'s `[tool.setuptools.packages.find]` becomes
   `include = ["attrsc*"]` only. The legacy packages are no longer
   installed.
2. There are no `from attrhc.*` / `from data_pipeline.*` /
   `from baselines.*` imports anywhere under `attrsc/`. The new package
   is standalone.
3. Tests under `tests/` only import from `attrsc.*`. The attrhc tests
   move with their dependents (they may still pass in isolation if their
   `attrhc.*` paths are rewritten to `deprecated.attrhc.*` — but this
   is OPTIONAL; per the brief, legacy test surface is allowed to break).
4. `README.md` is rewritten so that the only entry point referenced is
   `attrsc/`. `AGENTS.md` is rewritten to drop `attrhc.*` references
   and redirect them to `attrsc.*` (one entry per line).

### 8.3 What stays accessible

- `attrsc/` is fully runnable from a fresh `pip install -e .` install.
- `attrsc/cli.py` provides `python -m attrsc --query "..."` smoke entry.
- `attrsc/llm/build_llm()` still supports the full backend matrix
  (mock / qwen_local / openai_compat / anthropic_compat / minimax /
  ollama), so users with the optional deps installed can plug in any of
  them.
- `deprecated/` is reachable by `python -c "import deprecated.attrhc..."`
  if needed for historical inspection, but it is NOT a public surface.

---

## 9. Test strategy

### 9.1 Test files

| File | Purpose | Dependencies |
|---|---|---|
| `tests/test_decompose.py` | unit tests for `RuleBasedDecomposer` + `Decomposer` (with `MockLLM`) | `attrsc.decompose.*` |
| `tests/test_cache.py` | unit tests for `AttrSC.lookup_two_tier`, `AttrSC.insert`, `AttrSC.update_feedback`, `AttrSC.soft_lookup`, `AttrSC._passes_hard_gate` | `attrsc.cache.*` |
| `tests/test_pipeline.py` | integration tests for `AttrSCPipeline.run()` (HIT path + MISS path + composition) | `attrsc.*` + `HashEchoLLM` |
| `tests/test_persistence.py` | round-trip tests for `JSONStore` and `SQLiteStore` (every field survives load/save) | `attrsc.persistence.*` |
| `tests/test_end_to_end.py` | small end-to-end test (5 warmup queries, 3 paraphrases + 3 hard negatives + 2 novel; assert correct HIT / MISS rates) | `attrsc.*` |

### 9.2 Test invariants

1. **No test file imports from `attrhc.*`, `data_pipeline.*`, or
   `baselines.*`.** Enforced by a `pytest` collection hook (or a
   `tests/conftest.py` that asserts no such imports on import).
2. **No test loads a prebuilt ContentDB pickle.** All cache state is
   built in-memory by the test itself.
3. **No test requires network.** `HashEchoLLM` is the default LLM.
4. **HashEchoLLM is deterministic** — the same prompt always returns the
   same answer — so MISS-path tests are reproducible.

### 9.3 Coverage targets

- `tests/test_decompose.py` covers: empty query, entity-only query,
  time-range query, numeric query, geo query, mixed query, and the
  `attr_index=None` behaviour (which is the only one the new package
  exposes).
- `tests/test_cache.py` covers: insert + lookup hit, insert + lookup
  miss (no candidates), insert + lookup miss (Tier 2 below τ), insert
  + lookup miss (Tier 1 reject), entity OR semantics, time
  containment / Jaccard, numeric proximity, geo fuzzy, semantic
  cosine, evict-to-capacity, soft_lookup.
- `tests/test_pipeline.py` covers: HIT returns stored answer, MISS
  invokes LLM with raw query only, MISS inserts new entry on return,
  PipelineResult fields populated correctly.
- `tests/test_persistence.py` covers: round-trip every field on
  `CacheEntry`, round-trip empty cache, round-trip cache with 100+
  entries, JSON + SQLite produce equivalent post-load state.
- `tests/test_end_to_end.py` covers: HIT rate on paraphrases > 0,
  HIT rate on hard negatives == 0, total throughput.

---

## 10. Open issues

1. **`extract_predicate` and `wordnet_are_antonyms` require NLTK WordNet.**
   The new pipeline keeps the legacy behaviour: if NLTK is unavailable,
   these helpers return neutral defaults. Documented in
   `attrsc.decompose.rule_based._ensure_wordnet`. No change needed.

2. **AEJ (`attrsc.cache.aej.AttributeEnhancedJudge`) requires spaCy.**
   When spaCy or the `en_core_web_sm` model is unavailable, AEJ falls
   back to attribute-only scoring. The new pipeline uses AEJ ONLY in
   the optional `warmup_calibrator` ablation path, so the offline test
   can simply skip those tests when spaCy is missing.

3. **Rule-based decomposer's pre-NER lowercase-ticker heuristic.** The
   legacy code has a long comment about removing a noisy heuristic. The
   new package keeps the **uppercase ticker + known-acronyms** path
   (which is the version currently active) and drops the lowercase
   heuristic — this is a *strict improvement* (fewer over-extractions)
   and brings the new code in line with the latest behavioural state of
   the legacy code.

4. **`three_signal.omega` lazy-imports
   `attrhc.cache.skyline.typed_skyline.compute_omega`.** The new package
   implements a pure binned-cosine `omega(entry, query_emb, B=10)`
   locally in `attrsc/cache/three_signal.py`. The algorithm is identical
   (plateau-binned cosine) and the test suite covers the equivalence.

5. **`warmup_calibrator.WarmupCalibrator.retriever` hook.** The new
   pipeline always passes `retriever=None` (no retrieval); the hook is
   preserved for API compatibility. AEJ receives empty docs → returns
   `(False, 0.0)`. Warmup scripts that depend on this hook now produce
   neutral scores; if a downstream consumer relied on real
   retrieveral-derived labels, it must be marked `deprecated/` and
   rewired.

6. **`AttrSC.save_state` / `load_state` removed.** These used pickle.
   Migration: any prebuilt cache pkl files under `cache/` move to
   `deprecated/cache_artifacts/` and are NOT auto-loaded by the new
   package. Users who want to migrate a legacy cache must run a
   one-time script that reads the pkl, converts each `CacheEntry` to an
   `EntryRecord`, and writes JSON. This script lives under
   `deprecated/scripts/migrate_attrhc_pkl_to_attrsc_json.py` and is
   **not** part of the supported surface.

7. **No ContentDB / no RAG pipeline means no `answer_embedding` is
   produced from retrieved documents.** `answer_embedding` is still set
   when the LLM returns an answer on MISS (we encode the answer text
   with the text encoder), preserving the field's purpose for the v5
   soft-lookup signal.

8. **No FAISS / HNSW / vector store.** Tier 2 uses brute-force cosine
   over `self.entries.values()`. This is the same as the legacy v5
   behaviour. For cache sizes > ~10K entries, users may want to swap
   in an ANN backend; the `AttrSC.entries` accessor remains dict-based
   and can be replaced via subclassing.

9. **`sub_goal_pattern.to_dict()` is JSON-safe but not deterministic
   across Python versions** because `set[str]` ordering is non-stable.
   For deterministic round-trips, callers should sort the resulting
   list — `EntryRecord.from_entry()` does this. No user action needed.

10. **The `extract_competition_tokens` / `extract_answer_head` /
    `wordnet_are_antonyms` / `detect_query_op` / `extract_predicate` /
    `has_deictic_time` / `extract_polar_tokens` helpers are kept under
    `attrsc.decompose.rule_based` for backwards compatibility with the
    `Category D / E / F / C1.5` hard-gate checks.** They are pure regex /
    NLTK helpers and do not pull in `attrhc.*`.

---

## Appendix A — ASCII diagram (final form)

```text
                                    ┌────────────────────────┐
                                    │   attrsc.AttrSCPipeline │
                                    └────────────────────────┘
                                              │
                          ┌───────────────────┼────────────────────────┐
                          ▼                   ▼                        ▼
              attrsc.decompose.       attrsc.encoders.            attrsc.cache.AttrSC
              Decomposer /            TextEncoder /                insert / lookup_two_tier_v5
              RuleBasedDecomposer     TimeEncoder /                (Tier 1 hard gate)
              (query → sub-goals)     NumericEncoder /             (Tier 2 closed-form τ)
                                      GeoEncoder                   evict_to_capacity
                                          │
                                          ▼
                                    query_embedding (np.ndarray)
                                              │
                                              ▼
                                     ┌────────────────┐
                                     │ cache.lookup_* │
                                     └────────────────┘
                                              │
                              ┌───────────────┴───────────────┐
                              ▼                               ▼
                    state == ALL (HIT)                state == NONE (MISS)
                              │                               │
                              ▼                               ▼
                 attrsc.answer.compose_answer      attrsc.llm.LLMBackend.generate
                 return cached answer              build_prompt(query) → LLM → answer
                 (no LLM call)                     cache.insert(new CacheEntry)
                              │                               │
                              └───────────────┬───────────────┘
                                              ▼
                                attrsc.answer.PipelineResult
                                {answer, cache_hit, decomposed_subgoals, ...}
```

## Appendix B — Forbidden-imports list (enforced in `pyproject.toml`)

```text
attrsc/
├── must NOT import:   attrhc, attrhc.cache, attrhc.decompose,
│                       attrhc.encoders, attrhc.llm, attrhc.rag,
│                       attrhc.retrieval, attrhc.evaluator, attrhc.metrics,
│                       attrhc.utils, attrhc.verifier, attrhc.offline,
│                       attrhc.config, attrhc.skyline
├── must NOT import:   data_pipeline, data_pipeline.common,
│                       data_pipeline.load_msmarco, data_pipeline.load_crag
└── must NOT import:   baselines, baselines.cache, baselines.cachecraft,
                        baselines.category_cache, baselines.context_cache,
                        baselines.cortex, baselines.gencache,
                        baselines.krites, baselines.vcache,
                        baselines.semantic_caching,
                        baselines.hybrid_search, baselines.self_query,
                        baselines.metadata_postfilter
```

Enforcement: a `tests/test_no_legacy_imports.py` that walks every
`attrsc/` module's AST and fails if any forbidden import is present.