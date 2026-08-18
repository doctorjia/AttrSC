# KGCache Baseline for AttrSC — Design

| Field | Value |
|---|---|
| Document | `/root/AttrSC/docs/superpowers/specs/2026-08-18-kgcache-baseline-design.md` |
| Companion plan | (to be written by `writing-plans` skill after spec approval) |
| Branch | `vldb-revision` |
| Status | DESIGN — pending user review |

---

## 1. Goals and Non-goals

### 1.1 Goals (concrete)

1. Reproduce the **two-tier caching layer** of the KGCache paper
   (Stanic et al., arXiv 2608.07954v1) inside a new top-level package
   `KGCache/`:
   - **Entity-level cache** (paper §3.1): a hash map `e → N(e)` of
     one-hop KG neighborhoods, with LRU / LFU / Oracle replacement
     policies.
   - **Semantic-context cache** (paper §3.3): an embedding-indexed cache
     with cosine-similarity threshold `τ`, with the same three policies.

2. Provide a **minimal Think-on-Graph (ToG) engine** (§4) over a
   **pluggable KG backend**:
   - Backend abstraction `KGBackend` with `get_neighbors(e) → list[(r, o)]`.
   - **Oxigraph backend** (default) using `pyoxigraph` + SPARQL
     `SELECT ?r ?o WHERE { e ?r ?o }`.
   - **In-memory backend** (fallback) using a `dict[e, list[(r, o)]]` for
     unit tests and demos that do not need an RDF store.
   - ToG engine performs iterative entity expansion + LLM pruning + answer
     generation; each hop consults the entity cache first, falls through
     to the backend on miss.

3. Wire the caching layer into the **AttrSC baseline harness** as a
   new sibling `baseline/kgcache/` package:
   - Implements the existing `CacheBaseline` protocol (see
     `baseline/cache/base.py`): `lookup(query, q_emb) → Optional[str]`,
     `insert(query, q_emb, answer) → None`.
   - **Two-tier lookup** within the wrapper: entity-keyed first
     (key tokens extracted from the query), then semantic (cosine ≥ τ).
   - Both tiers share the same `EvictionPolicy` so the LRU/LFU/Oracle
     comparison is apples-to-apples.

4. Ship a **runnable evaluation harness** that loads
   `data/vCache_SemBenchmarkLmArena/train.parquet` and reports hit-rate,
   class-correct F1, and per-policy breakdown — the harness is the
   smoke test that proves the baseline works on the benchmark the user
   requested.

5. Ship **unit tests** covering: cache hit/miss, each eviction policy,
   the entity-key extractor, the wrapper protocol, and a ToG smoke run
   over the in-memory backend with `HashEchoLLM`.

### 1.2 Non-goals

- **No full KGQA dataset reproduction**. We do not download Freebase,
  WebQSP, or CWQ. The paper's Tables 1-3 and Figures 1-5 are not
  reproduced — only the caching layer and a minimal ToG engine.
- **No Reason-on-Graph (RoG)**. The user explicitly limited scope to
  ToG.
- **No live LLM calls by default**. `LLMBackend` defaults to
  `HashEchoLLM` / `MockLLM` so the package is fully runnable offline.
  Real API backends are not provided.
- **No new retrieval / RAG machinery inside `attrsc/`**. The KGCache
  package is *adjacent* to AttrSC, not part of it. `attrsc/` is not
  modified by this work.
- **No pickle, no vCache VerifiedDecisionPolicy, no spacy**. The entity
  extractor uses a hand-rolled token / noun-phrase heuristic to keep the
  dependency footprint minimal.
- **No new commits without explicit user authorization** (per
  `CLAUDE.md` hard rule 6).

---

## 2. Mapping from the paper to this implementation

| Paper concept | This implementation |
|---|---|
| Entity-level cache `e → N(e)` (§3.1) | `KGCache/cache/entity_cache.py::EntityCache` keyed by a hashable `Entity` (str id or tuple). Value is `Neighborhood` (`list[tuple[str, str]]`). |
| LRU eviction (§3.2) | `EvictionPolicy` impl with `OrderedDict.move_to_end` + `popitem(last=False)`. |
| LFU eviction (§3.2) | `Counter` of access counts; on full cache, evict the entry with `min` count. |
| Oracle policy (§3.2) | `OraclePolicy(freq: dict[Entity, int])` — pre-populated from a request trace; no runtime updates. |
| Semantic cache (§3.3) | `KGCache/cache/semantic_cache.py::SemanticCache` — stores `(query, embedding, payload)` triples; exhaustive cosine scan on lookup. |
| Cosine sim `sim(d_i, d_j) = u·v / (‖u‖·‖v‖)` (Eq. 1) | `numpy` dot over `l2`-normalized vectors. |
| Threshold τ ∈ [0, 1] (§3.3) | Constructor arg `threshold: float = 0.90` (matches the paper's F1-neutral point for WebQSP). |
| Oxigraph / Virtuoso backend (§4) | `KGCache/backend/oxigraph_backend.py` (Oxigraph only; Virtuoso is out of scope). |
| ToG iterative expansion + pruning (§4) | `KGCache/tog/engine.py::ToGEngine.answer(question, topic_entities)` — `max_depth` iterative loops with an LLM `select_relations` / `prune_entities` call per hop. |
| LLM backend | `KGCache/tog/llm_backend.py::LLMBackend` protocol with `HashEchoLLM`, `MockLLM` defaults. |

---

## 3. Architecture

### 3.1 Layout

```
KGCache/                              # NEW top-level package (paper reproduction)
├── __init__.py                       # Re-exports EntityCache, SemanticCache, ToGEngine
├── README.md                         # Reproduction notes, mapping back to paper sections
├── cache/
│   ├── __init__.py
│   ├── entity_cache.py               # §3.1 + §3.2
│   ├── semantic_cache.py             # §3.3
│   └── policies.py                   # EvictionPolicy + LRU / LFU / Oracle
├── backend/
│   ├── __init__.py
│   ├── base.py                       # KGBackend ABC
│   ├── oxigraph_backend.py           # pyoxigraph wrapper
│   └── memory_backend.py             # dict-backed fallback for tests
├── tog/
│   ├── __init__.py
│   ├── engine.py                     # minimal ToG
│   └── llm_backend.py                # LLMBackend protocol + HashEchoLLM / MockLLM
├── tests/
│   ├── __init__.py
│   ├── test_entity_cache.py
│   ├── test_semantic_cache.py
│   ├── test_policies.py
│   ├── test_backend_memory.py
│   └── test_tog_smoke.py
└── examples/
    └── run_tog_demo.py               # In-memory backend + HashEchoLLM demo

baseline/kgcache/                     # NEW baseline wrapper
├── __init__.py
├── kgcache_wrapper.py                # Implements CacheBaseline protocol
├── entity_extractor.py               # Query → list[key_token]
└── README.md

scripts/eval_kgcache_lmarena.py       # NEW: SemBenchmarkLmArena evaluation harness

tests/test_kgcache_wrapper.py         # NEW: wrapper unit tests
```

### 3.2 Data flow — wrapper on LM-Arena benchmark

```
�──────────────────────────────────────────────────────────────────┐
│ scripts/eval_kgcache_lmarena.py                                   │
│                                                                  │
│ for (query, emb, response, class_id) in lmarena_parquet:         │
│   ┌────────────────────────────────────────────────────────────┐ │
│   │ baseline/kgcache/kgcache_wrapper.py::KGCacheWrapper         │ │
│   │ (wraps KGCache/cache/{entity,semantic}_cache.py + policies)│ │
│   │                                                            │ │
│   │ lookup(query, q_emb):                                      │ │
│   │   keys = entity_extractor.extract(query)                   │ │
│   │   if keys and any(k in entity_cache for k in keys):        │ │
│   │     return entity_cache.get(keys[0])               # HIT  │ │
│   │   elif (hit := semantic_cache.lookup(query, q_emb)):       │ │
│   │     cached_answer, score = hit                             │ │
│   │     if score >= threshold:                                 │ │
│   │       return cached_answer                          # HIT  │ │
│   │   return None                                       # MISS │ │
│   │                                                            │ │
│   │ insert(query, emb, answer):                                │ │
│   │   entity_cache.put_all(entity_extractor.extract(query),    │ │
│   │                         answer)                            │ │
│   │   semantic_cache.put(query, emb, answer)                   │ │
│   └────────────────────────────────────────────────────────────┘ │
│                                                                  │
│   on_hit  : if cached.class_id == query.class_id → correct_hit  │
│   on_miss : cache.insert(); correctness counted as "miss"        │
└──────────────────────────────────────────────────────────────────┘
```

### 3.3 Data flow — KGCache package standalone

```
┌──────────────────────────────────────────────────────────────────┐
│ KGCache/tog/engine.py::ToGEngine.answer(q, topic_entities)       │
│                                                                  │
│ frontier = [(topic_entities, depth=0)]                           │
│ for hop in range(max_depth):                                     │
│   new_frontier = []                                              │
│   for e in frontier:                                             │
│     Ne = entity_cache.get(e)                       # cache first│
│     if Ne is None:                                               │
│       Ne = backend.get_neighbors(e)                # KG fallback│
│       entity_cache.put(e, Ne)                                   │ │
│     new_frontier += llm.prune(Ne, question)         # LLM prunes│
│   if llm.is_answer_sufficient(new_frontier, question):          │
│     break                                                        │
│ return llm.synthesize_answer(question, new_frontier)             │
│                                                                  │
│ (Optional semantic cache: ToGEngine.answer() first checks the     │
│  semantic cache by query embedding — if hit, skip the loop and   │
│  return the cached answer directly, mirroring §3.3.)              │
└──────────────────────────────────────────────────────────────────┘
```

---

## 4. Component design

### 4.1 `KGCache/cache/policies.py`

```python
class EvictionPolicy(ABC):
    name: str
    def on_hit(self, key: Hashable) -> None: ...
    def on_insert(self, key: Hashable) -> None: ...
    def evict(self, keys: list[Hashable]) -> Hashable | None:
        """Pick which key to evict. Return None for NoEviction."""

class NoEviction(EvictionPolicy): ...

class LRUPolicy(EvictionPolicy):
    """OrderedDict-backed; evict the least-recently used key."""
    ...

class LFUPolicy(EvictionPolicy):
    """Counter-backed; evict the key with min access count (ties → LRU)."""
    ...

class OraclePolicy(EvictionPolicy):
    """Offline static-frequency policy; pre-populated freq map, never updates."""
    def __init__(self, freq: Mapping[Hashable, int]) -> None: ...
```

### 4.2 `KGCache/cache/entity_cache.py`

```python
@dataclass(frozen=True)
class Neighborhood:
    triples: tuple[tuple[str, str], ...]   # (relation, object)

class EntityCache:
    def __init__(self, capacity: int = 1000,
                 policy: EvictionPolicy | None = None) -> None: ...
    def get(self, entity: str) -> Neighborhood | None: ...
    def put(self, entity: str, neighborhood: Neighborhood) -> None: ...
    def __contains__(self, entity: str) -> bool: ...
    def __len__(self) -> int: ...
```

### 4.3 `KGCache/cache/semantic_cache.py`

```python
class SemanticCache:
    def __init__(self, capacity: int = 1000,
                 threshold: float = 0.90,
                 policy: EvictionPolicy | None = None) -> None: ...
    def lookup(self, query: str,
               q_emb: np.ndarray) -> tuple[str, float] | None:
        """Return (cached_answer, cosine_score) on hit, else None."""
        ...
    def insert(self, query: str, q_emb: np.ndarray,
               answer: str) -> None: ...
```

### 4.4 `KGCache/backend/base.py` + impls

```python
class KGBackend(ABC):
    def get_neighbors(self, entity: str) -> Neighborhood | None: ...
    def load(self, triples: Iterable[tuple[str, str, str]]) -> None: ...
    def close(self) -> None: ...

class MemoryBackend(KGBackend):
    """dict-backed; supports load() before any get_neighbors()."""

class OxigraphBackend(KGBackend):
    """pyoxigraph-backed; SPARQL on each get_neighbors()."""
    def __init__(self, store_path: str | None = None) -> None: ...
```

`pyoxigraph` is imported lazily inside `OxigraphBackend.__init__`; the
file is import-safe even without `pyoxigraph` installed (so the
in-memory backend and unit tests work in any environment).

### 4.5 `KGCache/tog/engine.py`

```python
@dataclass
class ToGConfig:
    max_depth: int = 3
    max_branching: int = 5
    semantic_threshold: float = 0.90
    enable_semantic_cache: bool = True

@dataclass
class ToGResult:
    answer: str
    hops: int
    backend_calls: int       # KG retrievals (excludes cache hits)
    llm_calls: int
    semantic_cache_hit: bool

class ToGEngine:
    def __init__(self, llm: LLMBackend,
                 backend: KGBackend,
                 entity_cache: EntityCache,
                 semantic_cache: SemanticCache | None = None,
                 config: ToGConfig | None = None) -> None: ...
    def answer(self, question: str,
               topic_entities: list[str]) -> ToGResult: ...
```

### 4.6 `KGCache/tog/llm_backend.py`

Mirrors the `attrsc.llm.base` style — protocol + two deterministic stubs:

```python
class LLMBackend(Protocol):
    def generate(self, prompt: str) -> str: ...

class HashEchoLLM:
    """Deterministic: echoes a hash of the prompt. No network."""

class MockLLM:
    """Returns canned responses from a dict[prompt-substring → answer]."""
```

### 4.7 `baseline/kgcache/entity_extractor.py`

Heuristic, no spacy:

```python
class KeyTokenExtractor:
    def __init__(self, stopwords: frozenset[str] = STOPWORDS) -> None: ...
    def extract(self, query: str) -> list[str]:
        """Lowercase → split on non-alpha → drop stopwords/short tokens
        → keep tokens with at least one ASCII letter and len ≥ 3.
        Returns at most top-K (default 5) tokens by length desc."""
```

This gives the wrapper *something* to key on. The accuracy is
deliberately low — it exists to honor the paper's two-tier structure,
not to compete with embedding-based retrieval.

### 4.8 `baseline/kgcache/kgcache_wrapper.py`

```python
class KGCacheWrapper(CacheBaseline):
    name = "kgcache"

    def __init__(self, capacity: int = 1000,
                 threshold: float = 0.90,
                 policy: str = "lru",         # 'lru' | 'lfu' | 'oracle'
                 oracle_freq: Mapping[str, int] | None = None,
                 extractor: KeyTokenExtractor | None = None) -> None: ...

    def lookup(self, query: str,
               q_emb: np.ndarray) -> str | None: ...
    def insert(self, query: str, q_emb: np.ndarray,
               answer: str) -> None: ...
    @property
    def hit_rate(self) -> float: ...
```

Lookup order (matches the wrapper diagram in §3.2):

1. Extract `keys = extractor.extract(query)`.
2. If `keys` and any key is in `entity_cache`, return its cached answer.
3. Else ask `semantic_cache.lookup(query, q_emb)`. If cosine ≥ τ,
   return the cached answer.
4. Else return `None` (miss).

### 4.9 `scripts/eval_kgcache_lmarena.py`

CLI flags:

```
--parquet PATH              # default: data/vCache_SemBenchmarkLmArena/train.parquet
--emb-col NAME              # default: emb_text-embedding-3-small
--response-col NAME         # default: response_gpt-4o-mini
--mode {sequential,warmup_then_test}
                            # default: sequential
--policy {lru,lfu,oracle}   # default: lru
--capacity INT              # default: 1000
--threshold FLOAT           # default: 0.90
--max-rows INT              # default: all rows
--output PATH               # optional JSON summary
```

Protocol (two modes, selected by `--mode {sequential, warmup_then_test}`):

- **`sequential`** (default; matches paper §5.1): iterate rows in their
  parquet order. On hit → record; on miss → `cache.insert(query, emb,
  response)`. Hits and misses are interleaved with cache growth —
  the first occurrence of each class seeds the cache.
- **`warmup_then_test`** (matches the AttrSC-baseline convention used
  by the `baseline/cache/` family): identify the *first* row per
  `ID_Set` and call `cache.insert()` on each before any `lookup()`;
  then iterate all rows for lookup-only. Lets us measure pure
  generalization to paraphrases within a class.

Either mode reports the same summary metrics. `sequential` is the
mode that produces numbers comparable to the paper's Figure 4
"sequential access" bars; `warmup_then_test` is the mode the
AttrSC baselines use, so we keep both.

Output JSON:

```json
{
  "policy": "lru",
  "capacity": 1000,
  "threshold": 0.90,
  "n_queries": 60000,
  "n_classes": 3500,
  "hits": 12345,
  "misses": 47655,
  "hit_rate": 0.2057,
  "entity_cache_hits": 2000,
  "semantic_cache_hits": 10345,
  "class_correct_hits": 9800,
  "class_correct_f1_proxy": 0.794
}
```

---

## 5. Error handling

- **Missing dependency** (`pyoxigraph` not installed when
  `OxigraphBackend()` is constructed): raise `ImportError` with the
  install hint. The package imports without `pyoxigraph` (lazy import).
- **Cache capacity = 0**: treated as `NoEvictionPolicy` (unbounded),
  matching the convention in `baseline/cache/lru.py`.
- **Empty embedding** passed to `SemanticCache.lookup`: raise
  `ValueError` (callers must pre-compute).
- **`KeyTokenExtractor.extract` returns `[]`**: wrapper falls back to
  semantic cache only — entity-tier is a no-op for that query.
- **LM-Arena parquet missing**: `eval_kgcache_lmarena.py` exits with a
  clear error pointing to the expected path.

---

## 6. Testing strategy

| Suite | Coverage |
|---|---|
| `KGCache/tests/test_entity_cache.py` | hit/miss, LRU/LFU eviction ordering, Oracle staticity |
| `KGCache/tests/test_semantic_cache.py` | cosine threshold, embedding dimension mismatch errors |
| `KGCache/tests/test_policies.py` | each policy's eviction picks the right key |
| `KGCache/tests/test_backend_memory.py` | `MemoryBackend.load → get_neighbors` round-trip |
| `KGCache/tests/test_tog_smoke.py` | `ToGEngine.answer()` over a 5-triple in-memory KG with `HashEchoLLM` |
| `tests/test_kgcache_wrapper.py` | `CacheBaseline` protocol: `lookup` returns `None` on cold cache, `insert` then `lookup` returns the inserted answer, hit rate stats are tracked |

Test runner: `python -m pytest KGCache/tests tests/test_kgcache_wrapper.py -x -q`.

---

## 7. Out-of-scope (explicit)

- Freebase / WebQSP / CWQ dataset acquisition and ToG/RoG accuracy
  evaluation. We provide the caching + ToG machinery; benchmarking
  accuracy is a follow-up.
- Virtuoso backend. Oxigraph only.
- Online learning / VerifiedDecisionPolicy. Not a KGCache concept;
  belongs to vCache.
- Multi-LLM provider scaffolding (OpenAI / Anthropic). `HashEchoLLM`
  is enough for the offline smoke tests.
- Migration of `attrsc/` to use the cache layer. The new package sits
  alongside `attrsc/`, not inside it.

---

## 8. Dependencies (new)

| Dependency | Used by | Optional? |
|---|---|---|
| `pyoxigraph` | `KGCache/backend/oxigraph_backend.py` | Yes — lazy import; `MemoryBackend` covers the non-RDF path |
| `numpy` | `SemanticCache` cosine math, `KGCacheWrapper.embeddings` | Required (already in repo) |

No new top-level requirements beyond `pyoxigraph`, which is added to
`pyproject.toml` under an `extras` group `[kgcache]` so the rest of the
project is unaffected.

---

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| `pyoxigraph` install fails on some platforms | Optional dep; `MemoryBackend` always works; `OxigraphBackend` only instantiated by user request. |
| LM-Arena parquet schema drift (the `emb_*` column names could change in a future v of the dataset) | The script accepts `--emb-col` / `--response-col` flags and falls back to a clear error if the column is missing. |
| Heuristic key-token extractor is noisy | Acceptable: it is *one* of two tiers; the semantic tier handles the rest. We do not pretend entity extraction is competitive with embeddings — that is the paper's whole point. |
| `OraclePolicy` requires a pre-computed frequency map | Wrapper accepts `oracle_freq: Mapping[str, int] | None`; the eval script computes it from the LM-Arena trace — `Counter(t for q in trace for t in extractor.extract(q))` — before running. Frequency is over **key tokens**, not whole queries, so it is directly usable by `EntityCache` and by the wrapper's entity tier. |
| Confusing `KGCache/` folder with `baseline/kgcache/` | `KGCache/` is a paper-reproduction package; `baseline/kgcache/` re-uses its primitives and adapts them to the LM-Arena benchmark. README in each folder spells out the relationship. |

---

## 10. Acceptance criteria

1. `python -c "from KGCache import EntityCache, SemanticCache, ToGEngine"` succeeds.
2. `python -m pytest KGCache/tests -x -q` is green.
3. `python -m pytest tests/test_kgcache_wrapper.py -x -q` is green.
4. `python -m pytest tests/test_no_legacy_imports.py -x -q` remains green (the new code imports nothing from `deprecated/`).
5. `python scripts/eval_kgcache_lmarena.py --policy lru --max-rows 5000` runs end-to-end and writes a summary JSON with `hit_rate`, `entity_cache_hits`, `semantic_cache_hits`.
6. The same script with `--policy lfu` and `--policy oracle` produces non-empty results without raising.
7. The same script with `--mode warmup_then_test` runs end-to-end and reports a (much higher) hit-rate consistent with the AttrSC-baseline convention.
8. `pyoxigraph` is listed under `[project.optional-dependencies] kgcache = ["pyoxigraph>=0.3"]` in `pyproject.toml`; the rest of the repo does not require it.

---

## 11. Open questions for the reviewer

None — the design is ready for review.
