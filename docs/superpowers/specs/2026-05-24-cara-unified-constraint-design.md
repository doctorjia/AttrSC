# CARA Unified Constraint Framework — Design Spec
Date: 2026-05-24  
Target venue: ICDE

---

## 1. Problem

Existing RAG retrieval methods (dense retrieval, RAG-Sketch skyline) are constraint-blind: they score chunks by semantic similarity alone. For analytical queries that express explicit constraints (MAX, LOOKUP, PARTITION, CATEGORICAL), all N candidate chunks receive the same retrieval priority, so the Pareto set never collapses — O(N) token cost regardless of query structure.

---

## 2. Constraint Taxonomy (Loong Analysis)

From 1600 Loong queries across four task types:

| Constraint Type | Operator(s) | Primary Loong Subsets | Approx Coverage |
|---|---|---|---|
| LOOKUP | `lookup` | L1-fin (95%), L2-legal (55%) | ~23% |
| MAX/MIN | `max`, `min` | L2-fin (71%), L4-legal (12%) | ~18% |
| RANK | `rank_asc`, `rank_desc` | L2-fin (12%), L4-legal (37%) | ~8% |
| THRESHOLD | `>=`, `<=`, `>`, `<` | L2-fin (6%), L4-legal (51%) | ~13% |
| PARTITION | `partition` | L3-fin (100%) | ~16% |
| CATEGORICAL | `categorical` | L3-legal (100%), L1-legal (65%) | ~14% |
| CHAIN/NONE | — | L4-fin, L3/L4-paper | ~23% (semantic fallback) |

---

## 3. Architecture

```
Offline
  Documents → HybridFactExtractor → FactIndex
                 ├─ numerical facts: (entity, attr, value, unit, period)
                 └─ categorical facts: (entity, attr, value_text)

Online
  Query → ConstraintParser → ConstraintSpec{attribute, operator, ...}
                                    │
                          ConstraintRetriever.retrieve()
                                    │
              ┌────────┬────────┬───────┬───────────┬──────────────┐
           LOOKUP   MAX/MIN   RANK  THRESHOLD  PARTITION  CATEGORICAL
              │        │       │       │           │           │
           O(1)      O(1)    O(N)   O(k)        O(N→K)    O(N→K)
              └────────┴───────┴───────┴───────────┴───────────┘
                                    │
                            (doc, score) list → LLM Reader
```

L4 CHAIN queries → semantic fallback (explicitly documented as boundary).

---

## 4. Data Model

### Fact (extended)
```python
@dataclass
class Fact:
    chunk_id: str
    entity: str
    attribute_raw: str
    attribute: str          # canonical snake_case
    value: float            # NaN for categorical facts
    unit: str
    period: str
    confidence: float = 1.0
    source_type: str = "text"
    raw_text: str = ""
    fact_type: str = "numerical"   # NEW: "numerical" | "categorical"
    value_text: str = ""           # NEW: text value for categorical facts
```

### ConstraintSpec (extended)
```python
@dataclass
class ConstraintSpec:
    attribute: str
    operator: OpStr         # extended with: "lookup", "partition", "categorical"
    threshold: float = 0.0
    top_k: int = 10
    lookup_value: str = ""                              # for "lookup"
    partition_boundaries: list[tuple[str, float]] = field(default_factory=list)
    # [("高", 1e9), ("中", 5e8), ("低", 0.0)] — sorted high→low
    target_categories: list[str] = field(default_factory=list)
    # for "categorical": ["行政行为-行政登记", "执行案由-刑事", ...]
```

---

## 5. FactIndex Extensions

New index structures:
- `_categorical: dict[str, dict[str, str]]`  — `{attribute: {chunk_id: value_text}}`

New query methods:
- `query_lookup(attribute, value_text) → list[Fact]`  — exact/fuzzy text match
- `query_partition(attribute, boundaries) → dict[str, list[Fact]]`  — `{bucket_label: [Fact]}`
- `query_categorical(attribute, target_categories) → dict[str, list[Fact]]`  — `{category: [Fact]}`

Updated `phi_meta`:
- `lookup`: 1.0 if chunk has matching value_text, 0.0 otherwise
- `partition`: 1.0 if chunk's value falls in any named bucket, else 0.5
- `categorical`: 1.0 if chunk's category matches any target, else 0.0

---

## 6. Extraction Pipeline Extensions

### Categorical extraction (new)
Two sources:
1. **Legal case type** (`CJKLegalExtractor`): regex on "案由：X" patterns in document headers
2. **LLM categorical extraction**: extend `_EXTRACTION_SYSTEM` prompt to also extract `{"entity": ..., "attribute": "case_type", "value_text": "行政行为-行政登记", "fact_type": "categorical"}`

### Partition boundary parsing (constraint parser)
`parse_constraint_regex` extended to recognise:
```
"按.*分组.*高.*(\d+).*以上.*中.*(\d+).*以上.*低"
→ ConstraintSpec(operator="partition", partition_boundaries=[("高", N1), ("中", N2), ("低", 0)])
```

---

## 7. New Retrieval Paths (additions to ConstraintRetriever)

| Path | Trigger | Return set size | Token reduction |
|---|---|---|---|
| 5. LOOKUP | `operator="lookup"` | O(1) — exactly matched chunk | ~90% |
| 6. PARTITION | `operator="partition"` | O(N) — all chunks labelled by bucket | 0% reduction but structured output |
| 7. CATEGORICAL | `operator="categorical"` | O(k) — k=len(target_categories) | 60-80% |

PARTITION returns ALL chunks (no token reduction) but adds bucket labels — the value is structured output, not token savings.

---

## 8. Evaluation Plan

### Experiment 1: Constraint type distribution analysis (motivation)
- Input: all 1600 Loong queries
- Output: Table 1 — constraint type × Loong level/domain matrix
- Script: `experiments/exp_constraint_analysis.py`

### Experiment 2: Retrieval efficiency (main result)
- Metrics: hit@k (recall), n_pareto (token proxy), reduction_pct
- Baselines: Semantic top-k, RAG-Sketch keyword skyline
- Ours: CARA per constraint type
- Subsets: L1-fin, L2-fin, L3-fin, L2-legal, L3-legal, L4-legal

### Experiment 3: End-to-end QA accuracy
- Fixed LLM reader (gpt-4.1-nano), vary retrieval context
- Metrics: Exact Match + LLM-judge score
- Show: same accuracy, fewer tokens

### Experiment 4: L4 boundary analysis
- Show CARA hit@k on L4 = semantic baseline (no improvement)
- Explicitly documents where CARA does not help

---

## 9. Implementation Scope

Files to modify:
- `attrhc/retrieval/fact_extractor.py` — Fact fields, CJKLegalExtractor, LLM prompt extension
- `attrhc/retrieval/fact_index.py` — categorical index, three new query methods, phi_meta extension
- `attrhc/retrieval/constraint_retriever.py` — parse_constraint_regex extension, three new paths

Files to create:
- `experiments/exp_constraint_analysis.py` — Loong constraint taxonomy statistics

Out of scope: changes to ContentDB, embedding model, LLM reader.
