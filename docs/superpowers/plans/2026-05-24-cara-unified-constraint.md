# CARA Unified Constraint Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the CARA retrieval framework to support six constraint types (LOOKUP, MAX/MIN, RANK, THRESHOLD, PARTITION, CATEGORICAL) and produce a Loong constraint-type distribution analysis script.

**Architecture:** Extend `Fact` with `fact_type`/`value_text` fields; extend `ConstraintSpec` with three new operators and parameter fields; add `_categorical` secondary index and three new query methods to `FactIndex`; add `CJKLegalExtractor` for offline categorical extraction; add three new retrieval paths to `ConstraintRetriever`; create `exp_constraint_analysis.py` for paper Table 1.

**Tech Stack:** Python 3.10+, dataclasses, pytest, json, re, pathlib

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `attrhc/retrieval/fact_extractor.py` | Modify | Add `fact_type`/`value_text` to `Fact`; add `CJKLegalExtractor`; update `HybridFactExtractor` |
| `attrhc/retrieval/fact_index.py` | Modify | Extend `OpStr`/`ConstraintSpec`; add `_categorical` index; add 3 query methods; extend `phi_meta`/`apply` |
| `attrhc/retrieval/constraint_retriever.py` | Modify | Extend `parse_constraint_regex`; add 3 retrieval paths |
| `tests/test_cara_unified.py` | Create | All unit tests for Tasks 1–6 |
| `experiments/exp_constraint_analysis.py` | Create | Loong constraint taxonomy statistics |

---

## Task 1: Extend `Fact` dataclass for categorical facts

**Files:**
- Modify: `attrhc/retrieval/fact_extractor.py:27-43`
- Test: `tests/test_cara_unified.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_cara_unified.py`:

```python
"""Tests for CARA unified constraint framework."""
import math
import pytest
from attrhc.retrieval.fact_extractor import Fact


def _num_fact(**kw) -> Fact:
    defaults = dict(chunk_id="c1", entity="A", attribute_raw="x",
                    attribute="total_revenue", value=1_000_000.0,
                    unit="CNY", period="2024")
    defaults.update(kw)
    return Fact(**defaults)


def _cat_fact(**kw) -> Fact:
    defaults = dict(chunk_id="c1", entity="Doc1", attribute_raw="案由",
                    attribute="case_type", value=float("nan"),
                    unit="", period="", fact_type="categorical",
                    value_text="行政行为-行政登记")
    defaults.update(kw)
    return Fact(**defaults)


def test_numerical_fact_valid():
    assert _num_fact().is_valid()


def test_numerical_fact_nan_invalid():
    assert not _num_fact(value=float("nan")).is_valid()


def test_categorical_fact_valid():
    assert _cat_fact().is_valid()


def test_categorical_fact_empty_text_invalid():
    assert not _cat_fact(value_text="").is_valid()


def test_fact_default_fact_type_is_numerical():
    f = _num_fact()
    assert f.fact_type == "numerical"
    assert f.value_text == ""
```

- [ ] **Step 2: Run to confirm failures**

```bash
cd /root/AttrHC && python -m pytest tests/test_cara_unified.py -v 2>&1 | head -30
```

Expected: `AttributeError: 'Fact' object has no attribute 'fact_type'`

- [ ] **Step 3: Add fields and update `is_valid()`**

In `attrhc/retrieval/fact_extractor.py`, replace the `Fact` dataclass (lines 26-42):

```python
@dataclass
class Fact:
    """One extracted (entity, attribute, value) triple from a chunk."""
    chunk_id: str
    entity: str
    attribute_raw: str          # exact text from the document
    attribute: str              # normalised canonical key (snake_case English)
    value: float                # numeric value (NaN for categorical facts)
    unit: str                   # "CNY" | "USD" | "%" | "count" | "unknown"
    period: str                 # "2024" | "2024-Q1" | "2023-H2" | "current" | ""
    confidence: float = 1.0    # extraction confidence [0,1]
    source_type: str = "text"  # "table" | "text" | "regex" | "categorical"
    raw_text: str = ""          # source sentence/cell (for debug)
    fact_type: str = "numerical"  # "numerical" | "categorical"
    value_text: str = ""          # text value for categorical facts

    def is_valid(self) -> bool:
        import math
        if self.fact_type == "categorical":
            return bool(self.value_text.strip())
        return not math.isnan(self.value)
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
python -m pytest tests/test_cara_unified.py -v 2>&1 | head -20
```

Expected: 5 tests PASS

- [ ] **Step 5: Verify backward compatibility — old JSON loads cleanly**

```bash
python -c "
from attrhc.retrieval.fact_index import FactIndex
idx = FactIndex.load('results/fact_index/synthetic.json')
print('loaded', idx.n_facts, 'facts, first fact_type:', idx.facts_for_attribute('total_revenue')[0].fact_type)
"
```

Expected: `loaded N facts, first fact_type: numerical`

- [ ] **Step 6: Commit**

```bash
git add attrhc/retrieval/fact_extractor.py tests/test_cara_unified.py
git commit -m "feat: extend Fact with fact_type/value_text for categorical support"
```

---

## Task 2: Extend `ConstraintSpec` with new operators and fields

**Files:**
- Modify: `attrhc/retrieval/fact_index.py:38-54`
- Test: `tests/test_cara_unified.py`

- [ ] **Step 1: Add tests for new ConstraintSpec fields**

Append to `tests/test_cara_unified.py`:

```python
from attrhc.retrieval.fact_index import ConstraintSpec


def test_constraint_spec_lookup():
    spec = ConstraintSpec(attribute="case_type", operator="lookup",
                          lookup_value="行政行为-行政登记")
    assert spec.is_lookup()
    assert not spec.is_threshold()
    assert not spec.is_partition()
    assert not spec.is_categorical()


def test_constraint_spec_partition():
    spec = ConstraintSpec(
        attribute="total_assets", operator="partition",
        partition_boundaries=[("高", 1e9), ("中", 5e8), ("低", 0.0)]
    )
    assert spec.is_partition()
    assert len(spec.partition_boundaries) == 3


def test_constraint_spec_categorical():
    spec = ConstraintSpec(
        attribute="case_type", operator="categorical",
        target_categories=["行政行为-行政登记", "执行案由-刑事"]
    )
    assert spec.is_categorical()
    assert "行政行为-行政登记" in spec.target_categories


def test_existing_operators_unchanged():
    spec = ConstraintSpec(attribute="total_revenue", operator="max")
    assert spec.is_comparative()
    spec2 = ConstraintSpec(attribute="total_revenue", operator=">=", threshold=1e8)
    assert spec2.is_threshold()
```

- [ ] **Step 2: Run to confirm failures**

```bash
python -m pytest tests/test_cara_unified.py::test_constraint_spec_lookup -v
```

Expected: `TypeError: ConstraintSpec.__init__() got an unexpected keyword argument 'lookup_value'`

- [ ] **Step 3: Replace `OpStr` and `ConstraintSpec` in `fact_index.py`**

Replace lines 38-54 in `attrhc/retrieval/fact_index.py`:

```python
OpStr = Literal[
    "max", "min", ">=", ">", "<=", "<", "=", "==",
    "rank_asc", "rank_desc",
    "lookup",      # point equality on text value
    "partition",   # multi-threshold numeric bucketing
    "categorical", # type-based document classification
]


@dataclass
class ConstraintSpec:
    """Parsed constraint extracted from a query."""
    attribute: str
    operator: OpStr
    threshold: float = 0.0
    top_k: int = 1
    lookup_value: str = ""
    partition_boundaries: list[tuple[str, float]] = field(default_factory=list)
    # sorted high→low: [("高", 1e9), ("中", 5e8), ("低", 0.0)]
    target_categories: list[str] = field(default_factory=list)

    def is_comparative(self) -> bool:
        return self.operator in ("max", "min", "rank_asc", "rank_desc")

    def is_threshold(self) -> bool:
        return self.operator in (">=", ">", "<=", "<", "=", "==")

    def is_lookup(self) -> bool:
        return self.operator == "lookup"

    def is_partition(self) -> bool:
        return self.operator == "partition"

    def is_categorical(self) -> bool:
        return self.operator == "categorical"
```

- [ ] **Step 4: Run all tests — expect PASS**

```bash
python -m pytest tests/test_cara_unified.py -v 2>&1 | tail -15
```

Expected: 9 tests PASS

- [ ] **Step 5: Commit**

```bash
git add attrhc/retrieval/fact_index.py tests/test_cara_unified.py
git commit -m "feat: extend ConstraintSpec with lookup/partition/categorical operators"
```

---

## Task 3: Add categorical index and three new query methods to `FactIndex`

**Files:**
- Modify: `attrhc/retrieval/fact_index.py:67-82` (FactIndex `__init__` and `add_facts`)
- Modify: `attrhc/retrieval/fact_index.py:104-144` (add new query methods after `query_rank`)
- Test: `tests/test_cara_unified.py`

- [ ] **Step 1: Add query method tests**

Append to `tests/test_cara_unified.py`:

```python
from attrhc.retrieval.fact_index import FactIndex


def _make_index_with_cats():
    idx = FactIndex()
    from attrhc.retrieval.fact_extractor import Fact
    idx.add_facts([
        Fact(chunk_id="c1", entity="Doc1", attribute_raw="案由", attribute="case_type",
             value=float("nan"), unit="", period="", fact_type="categorical",
             value_text="行政行为-行政登记"),
        Fact(chunk_id="c2", entity="Doc2", attribute_raw="案由", attribute="case_type",
             value=float("nan"), unit="", period="", fact_type="categorical",
             value_text="执行案由-刑事"),
        Fact(chunk_id="c3", entity="Doc3", attribute_raw="案由", attribute="case_type",
             value=float("nan"), unit="", period="", fact_type="categorical",
             value_text="合同纠纷"),
    ])
    return idx


def test_add_categorical_facts_counted():
    idx = _make_index_with_cats()
    assert idx.n_facts == 3


def test_query_lookup_match():
    idx = _make_index_with_cats()
    results = idx.query_lookup("case_type", "行政行为-行政登记")
    assert len(results) == 1
    assert results[0].chunk_id == "c1"


def test_query_lookup_no_match():
    idx = _make_index_with_cats()
    assert idx.query_lookup("case_type", "不存在的案由") == []


def test_query_categorical_returns_matching_groups():
    idx = _make_index_with_cats()
    result = idx.query_categorical("case_type", ["行政行为-行政登记", "执行案由-刑事"])
    assert set(result.keys()) == {"行政行为-行政登记", "执行案由-刑事"}
    assert result["行政行为-行政登记"][0].chunk_id == "c1"
    assert result["执行案由-刑事"][0].chunk_id == "c2"


def test_query_categorical_missing_category_omitted():
    idx = _make_index_with_cats()
    result = idx.query_categorical("case_type", ["行政行为-行政登记", "不存在"])
    assert "不存在" not in result


def test_query_partition_assigns_buckets():
    from attrhc.retrieval.fact_extractor import Fact
    idx = FactIndex()
    idx.add_facts([
        Fact(chunk_id="c1", entity="A", attribute_raw="x", attribute="total_assets",
             value=2e9, unit="CNY", period="2024"),
        Fact(chunk_id="c2", entity="B", attribute_raw="x", attribute="total_assets",
             value=7e8, unit="CNY", period="2024"),
        Fact(chunk_id="c3", entity="C", attribute_raw="x", attribute="total_assets",
             value=1e8, unit="CNY", period="2024"),
    ])
    buckets = idx.query_partition("total_assets",
                                  [("高", 1e9), ("中", 5e8), ("低", 0.0)])
    assert buckets["高"][0].chunk_id == "c1"
    assert buckets["中"][0].chunk_id == "c2"
    assert buckets["低"][0].chunk_id == "c3"


def test_query_partition_empty_bucket_absent():
    from attrhc.retrieval.fact_extractor import Fact
    idx = FactIndex()
    idx.add_facts([
        Fact(chunk_id="c1", entity="A", attribute_raw="x", attribute="revenue",
             value=5e9, unit="CNY", period="2024"),
    ])
    buckets = idx.query_partition("revenue", [("高", 1e9), ("中", 5e8), ("低", 0.0)])
    assert "高" in buckets
    assert "中" not in buckets
    assert "低" not in buckets
```

- [ ] **Step 2: Run to confirm failures**

```bash
python -m pytest tests/test_cara_unified.py -k "query_lookup or query_categorical or query_partition or add_categorical" -v 2>&1 | head -20
```

Expected: 7 tests FAIL with `AttributeError` or `AssertionError`

- [ ] **Step 3: Update `FactIndex.__init__` to add `_categorical` index**

In `attrhc/retrieval/fact_index.py`, replace `__init__`:

```python
def __init__(self) -> None:
    self._by_attr: dict[str, list[Fact]] = defaultdict(list)
    self._by_chunk: dict[str, list[Fact]] = defaultdict(list)
    self._by_entity: dict[str, list[Fact]] = defaultdict(list)
    # secondary index for categorical facts: {attribute: {chunk_id: value_text}}
    self._categorical: dict[str, dict[str, str]] = defaultdict(dict)
    self._n_facts: int = 0
```

- [ ] **Step 4: Update `add_facts` to populate `_categorical`**

In `attrhc/retrieval/fact_index.py`, replace `add_facts`:

```python
def add_facts(self, facts: list[Fact]) -> None:
    for f in facts:
        if not f.is_valid():
            continue
        self._by_attr[f.attribute].append(f)
        self._by_chunk[f.chunk_id].append(f)
        self._by_entity[f.entity].append(f)
        if f.fact_type == "categorical":
            self._categorical[f.attribute][f.chunk_id] = f.value_text
        self._n_facts += 1
```

- [ ] **Step 5: Add `query_lookup`, `query_partition`, `query_categorical` after `query_rank`**

Add these three methods to `FactIndex` in `attrhc/retrieval/fact_index.py` after the `query_rank` method (after line 144):

```python
def query_lookup(self, attribute: str, value_text: str) -> list[Fact]:
    """Return facts whose value_text exactly matches the target (categorical)."""
    return [
        f for f in self._by_attr.get(attribute, [])
        if f.fact_type == "categorical" and f.value_text == value_text
    ]

def query_partition(
    self,
    attribute: str,
    boundaries: list[tuple[str, float]],
) -> dict[str, list[Fact]]:
    """Assign numerical facts to named buckets defined by (label, min_value) pairs.

    boundaries must be sorted high→low, e.g.:
        [("高", 1e9), ("中", 5e8), ("低", 0.0)]
    A fact is assigned to the first bucket whose min_value it meets or exceeds.
    """
    facts = [f for f in self._by_attr.get(attribute, []) if f.is_valid()
             and f.fact_type == "numerical"]
    result: dict[str, list[Fact]] = {}
    for f in facts:
        for label, min_val in boundaries:
            if f.value >= min_val:
                result.setdefault(label, []).append(f)
                break
    return result

def query_categorical(
    self,
    attribute: str,
    target_categories: list[str],
) -> dict[str, list[Fact]]:
    """Return {category: [Fact]} for each target category that has matches."""
    result: dict[str, list[Fact]] = {}
    cat_index = self._categorical.get(attribute, {})
    for chunk_id, value_text in cat_index.items():
        if value_text in target_categories:
            facts_for_chunk = [
                f for f in self._by_chunk.get(chunk_id, [])
                if f.attribute == attribute and f.fact_type == "categorical"
            ]
            if facts_for_chunk:
                result.setdefault(value_text, []).extend(facts_for_chunk)
    return result
```

- [ ] **Step 6: Run all tests — expect PASS**

```bash
python -m pytest tests/test_cara_unified.py -v 2>&1 | tail -20
```

Expected: 16 tests PASS

- [ ] **Step 7: Commit**

```bash
git add attrhc/retrieval/fact_index.py tests/test_cara_unified.py
git commit -m "feat: add _categorical index and query_lookup/partition/categorical to FactIndex"
```

---

## Task 4: Extend `phi_meta` and `apply` for new constraint types

**Files:**
- Modify: `attrhc/retrieval/fact_index.py:163-205` (`phi_meta` and `apply`)
- Test: `tests/test_cara_unified.py`

- [ ] **Step 1: Add phi_meta tests**

Append to `tests/test_cara_unified.py`:

```python
def test_phi_meta_lookup_match():
    idx = _make_index_with_cats()
    spec = ConstraintSpec(attribute="case_type", operator="lookup",
                          lookup_value="行政行为-行政登记")
    assert idx.phi_meta("c1", spec) == 1.0
    assert idx.phi_meta("c2", spec) == 0.0


def test_phi_meta_lookup_unknown_chunk():
    idx = _make_index_with_cats()
    spec = ConstraintSpec(attribute="case_type", operator="lookup",
                          lookup_value="行政行为-行政登记")
    assert idx.phi_meta("c_unknown", spec) == 0.5


def test_phi_meta_categorical_match():
    idx = _make_index_with_cats()
    spec = ConstraintSpec(attribute="case_type", operator="categorical",
                          target_categories=["行政行为-行政登记"])
    assert idx.phi_meta("c1", spec) == 1.0
    assert idx.phi_meta("c2", spec) == 0.0


def test_phi_meta_partition_hit():
    from attrhc.retrieval.fact_extractor import Fact
    idx = FactIndex()
    idx.add_facts([
        Fact(chunk_id="c1", entity="A", attribute_raw="x", attribute="total_assets",
             value=2e9, unit="CNY", period="2024"),
    ])
    spec = ConstraintSpec(attribute="total_assets", operator="partition",
                          partition_boundaries=[("高", 1e9), ("低", 0.0)])
    assert idx.phi_meta("c1", spec) == 1.0


def test_phi_meta_partition_miss():
    idx = FactIndex()
    spec = ConstraintSpec(attribute="total_assets", operator="partition",
                          partition_boundaries=[("高", 1e9), ("低", 0.0)])
    assert idx.phi_meta("c_missing", spec) == 0.5
```

- [ ] **Step 2: Run to confirm failures**

```bash
python -m pytest tests/test_cara_unified.py -k "phi_meta" -v
```

Expected: 5 tests FAIL (`phi_meta` doesn't handle new operators)

- [ ] **Step 3: Extend `phi_meta` in `fact_index.py`**

In `phi_meta`, after the `# Threshold` block (after line 205), add new branches. Replace the full method:

```python
def phi_meta(self, chunk_id: str, constraint: ConstraintSpec) -> float:
    """Return constraint satisfaction score for a chunk in [0, 1]."""
    op = constraint.operator

    # ── Lookup: exact text match ───────────────────────────────────────────
    if op == "lookup":
        cat_map = self._categorical.get(constraint.attribute, {})
        if chunk_id not in cat_map:
            return 0.5
        return 1.0 if cat_map[chunk_id] == constraint.lookup_value else 0.0

    # ── Categorical: any target category match ─────────────────────────────
    if op == "categorical":
        cat_map = self._categorical.get(constraint.attribute, {})
        if chunk_id not in cat_map:
            return 0.5
        return 1.0 if cat_map[chunk_id] in constraint.target_categories else 0.0

    # ── Partition: chunk value falls in any bucket ─────────────────────────
    if op == "partition":
        facts = self._by_chunk.get(chunk_id, [])
        relevant = [f for f in facts if f.attribute == constraint.attribute
                    and f.fact_type == "numerical" and f.is_valid()]
        if not relevant:
            return 0.5
        v = max(relevant, key=lambda f: f.confidence).value
        for _label, min_val in constraint.partition_boundaries:
            if v >= min_val:
                return 1.0
        return 0.0

    # ── Numerical: MAX/MIN/RANK/THRESHOLD (existing logic) ─────────────────
    facts = self._by_chunk.get(chunk_id, [])
    relevant = [f for f in facts if f.attribute == constraint.attribute
                and f.fact_type == "numerical" and f.is_valid()]
    if not relevant:
        return 0.5
    best = max(relevant, key=lambda f: f.confidence)
    v = best.value
    all_facts = [f for f in self._by_attr.get(constraint.attribute, [])
                 if f.is_valid() and f.fact_type == "numerical"]
    if not all_facts:
        return 0.5
    if op in ("max", "rank_desc"):
        values = sorted([f.value for f in all_facts], reverse=True)
        try:
            rank = values.index(v)
            return max(0.0, 1.0 - rank / len(values))
        except ValueError:
            return 0.0
    if op in ("min", "rank_asc"):
        values = sorted([f.value for f in all_facts])
        try:
            rank = values.index(v)
            return max(0.0, 1.0 - rank / len(values))
        except ValueError:
            return 0.0
    op_fn = _OPS.get(op)
    if op_fn and op_fn(v, constraint.threshold):
        return 1.0
    return 0.0
```

- [ ] **Step 4: Extend `apply` to dispatch new operators**

Replace the `apply` method in `fact_index.py`:

```python
def apply(self, constraint: ConstraintSpec) -> list[Fact]:
    """Dispatch to the appropriate query method based on constraint operator."""
    op = constraint.operator
    attr = constraint.attribute
    if op == "max":
        return self.query_max(attr, top_k=constraint.top_k)
    if op == "min":
        return self.query_min(attr, top_k=constraint.top_k)
    if op == "rank_asc":
        return self.query_rank(attr, ascending=True)
    if op == "rank_desc":
        return self.query_rank(attr, ascending=False)
    if op == "lookup":
        return self.query_lookup(attr, constraint.lookup_value)
    if op == "partition":
        buckets = self.query_partition(attr, constraint.partition_boundaries)
        return [f for facts in buckets.values() for f in facts]
    if op == "categorical":
        groups = self.query_categorical(attr, constraint.target_categories)
        return [f for facts in groups.values() for f in facts]
    return self.query_threshold(attr, op, constraint.threshold)
```

- [ ] **Step 5: Run all tests — expect PASS**

```bash
python -m pytest tests/test_cara_unified.py -v 2>&1 | tail -15
```

Expected: 21 tests PASS

- [ ] **Step 6: Commit**

```bash
git add attrhc/retrieval/fact_index.py tests/test_cara_unified.py
git commit -m "feat: extend phi_meta and apply for lookup/partition/categorical operators"
```

---

## Task 5: Add `CJKLegalExtractor` for offline categorical fact extraction

**Files:**
- Modify: `attrhc/retrieval/fact_extractor.py` (append new class; update `HybridFactExtractor`)
- Test: `tests/test_cara_unified.py`

- [ ] **Step 1: Add extractor tests**

Append to `tests/test_cara_unified.py`:

```python
from attrhc.retrieval.fact_extractor import CJKLegalExtractor


def test_cjk_legal_extractor_finds_case_type():
    ext = CJKLegalExtractor()
    text = "案件名称：某某合同纠纷案\n案由：合同，无因管理，不当得利纠纷\n当事人：张某"
    facts = ext.extract("chunk1", "Doc1", text)
    assert len(facts) == 1
    f = facts[0]
    assert f.fact_type == "categorical"
    assert f.attribute == "case_type"
    assert "合同" in f.value_text
    assert f.chunk_id == "chunk1"
    assert f.entity == "Doc1"


def test_cjk_legal_extractor_no_match_returns_empty():
    ext = CJKLegalExtractor()
    text = "这是一份没有案由信息的普通文本。"
    assert ext.extract("c1", "E1", text) == []


def test_cjk_legal_extractor_colon_variant():
    ext = CJKLegalExtractor()
    text = "案由:行政行为-行政登记"
    facts = ext.extract("c1", "E1", text)
    assert facts and facts[0].value_text == "行政行为-行政登记"
```

- [ ] **Step 2: Run to confirm failures**

```bash
python -m pytest tests/test_cara_unified.py -k "cjk" -v
```

Expected: `ImportError: cannot import name 'CJKLegalExtractor'`

- [ ] **Step 3: Implement `CJKLegalExtractor`**

Append to `attrhc/retrieval/fact_extractor.py` (before `HybridFactExtractor`):

```python
# ── CJK legal categorical extractor ───────────────────────────────────────────

_CASE_TYPE_PATTERNS = [
    re.compile(r"案由[：:]\s*(.+?)(?:\n|$)", re.UNICODE),
    re.compile(r"案件类型[：:]\s*(.+?)(?:\n|$)", re.UNICODE),
]


class CJKLegalExtractor:
    """Extract case-type categorical facts from Chinese legal documents."""

    def extract(self, chunk_id: str, entity: str, text: str) -> list[Fact]:
        facts: list[Fact] = []
        for pat in _CASE_TYPE_PATTERNS:
            for m in pat.finditer(text):
                value_text = m.group(1).strip()
                if not value_text:
                    continue
                facts.append(Fact(
                    chunk_id=chunk_id,
                    entity=entity,
                    attribute_raw="案由",
                    attribute="case_type",
                    value=float("nan"),
                    unit="",
                    period="",
                    confidence=0.9,
                    source_type="categorical",
                    raw_text=m.group(0)[:120],
                    fact_type="categorical",
                    value_text=value_text,
                ))
        return facts
```

- [ ] **Step 4: Update `HybridFactExtractor` to use `CJKLegalExtractor`**

Replace `HybridFactExtractor.__init__` and `extract` in `attrhc/retrieval/fact_extractor.py`:

```python
class HybridFactExtractor:
    """Run regex + CJK legal extraction first; fall back to LLM for sparse results."""

    def __init__(self, llm=None, min_facts: int = 3) -> None:
        self._llm_extractor = LLMFactExtractor(llm) if llm is not None else None
        self._legal_extractor = CJKLegalExtractor()
        self._min_facts = min_facts

    def extract(self, chunk_id: str, entity: str, text: str) -> list[Fact]:
        facts = extract_facts_regex(chunk_id, entity, text)
        facts += self._legal_extractor.extract(chunk_id, entity, text)
        if len(facts) < self._min_facts and self._llm_extractor is not None:
            llm_facts = self._llm_extractor.extract(chunk_id, entity, text)
            llm_attrs = {f.attribute for f in llm_facts}
            extra = [f for f in facts if f.attribute not in llm_attrs]
            facts = llm_facts + extra
        return facts
```

- [ ] **Step 5: Run all tests — expect PASS**

```bash
python -m pytest tests/test_cara_unified.py -v 2>&1 | tail -15
```

Expected: 24 tests PASS

- [ ] **Step 6: Commit**

```bash
git add attrhc/retrieval/fact_extractor.py tests/test_cara_unified.py
git commit -m "feat: add CJKLegalExtractor for categorical case-type extraction"
```

---

## Task 6: Extend `parse_constraint_regex` and add three retrieval paths

**Files:**
- Modify: `attrhc/retrieval/constraint_retriever.py`
- Test: `tests/test_cara_unified.py`

- [ ] **Step 1: Add parser and retriever tests**

Append to `tests/test_cara_unified.py`:

```python
from attrhc.retrieval.constraint_retriever import parse_constraint_regex


def test_parse_lookup_chinese():
    spec = parse_constraint_regex("银河电子的'交易性金融资产'是多少？")
    assert spec is not None
    assert spec.operator == "lookup"
    assert spec.attribute == "trading_financial_assets"


def test_parse_lookup_english():
    spec = parse_constraint_regex("What is the Basic Earnings Per Share of Alpha Corp?")
    assert spec is not None
    assert spec.operator == "lookup"


def test_parse_partition():
    spec = parse_constraint_regex(
        "请按照'total_assets'将公司分组：高（10亿以上），中（5亿以上），低（5亿以下）"
    )
    assert spec is not None
    assert spec.operator == "partition"
    assert len(spec.partition_boundaries) >= 2


def test_parse_categorical():
    spec = parse_constraint_regex(
        "按照'行政行为-行政登记''执行案由-刑事'这2种案由对判决文书进行分类"
    )
    assert spec is not None
    assert spec.operator == "categorical"
    assert "行政行为-行政登记" in spec.target_categories
    assert "执行案由-刑事" in spec.target_categories


def test_existing_max_min_unchanged():
    spec = parse_constraint_regex("请回答'营业总收入'最高的公司是哪一个？")
    assert spec is not None
    assert spec.operator == "max"
```

- [ ] **Step 2: Run to confirm failures**

```bash
python -m pytest tests/test_cara_unified.py -k "parse_lookup or parse_partition or parse_categorical" -v
```

Expected: 4 tests FAIL

- [ ] **Step 3: Extend `parse_constraint_regex` in `constraint_retriever.py`**

Add new patterns at the top of the file (after the existing `_PCT_THRESHOLD` definition):

```python
# Lookup: "X的'attr'是多少" / "What is the attr of X"
_LOOKUP_ZH = re.compile(
    r"(?P<entity>[^\s，。？'\"「」]{2,20})[的之]'?(?P<attr>[^'？，。\n]{2,30})'?(?:是多少|是什么|为多少)",
    re.UNICODE,
)
_LOOKUP_EN = re.compile(
    r"[Ww]hat (?:is|are) the (?P<attr>[A-Za-z][A-Za-z\s]{2,40}) of (?P<entity>[A-Z][A-Za-z\s]{1,30})\??",
)

# Partition: "按'attr'分组：高（N亿以上）中（M亿以上）低"
_PARTITION_HEADER = re.compile(
    r"(?:按|按照)[^分]{0,20}分组|(?:categorize|group)\s+by",
    re.I | re.UNICODE,
)
_PARTITION_BUCKET = re.compile(
    r"(?P<label>[高中低A-Za-z一-鿿]{1,10})[（(（].*?(?P<num>[\d\.]+)\s*(?P<scale>亿|万)?\s*(?:以上|or above|and above)",
    re.UNICODE,
)

# Categorical: "按照'CatA''CatB'...对...进行分类"
_CATEGORICAL_ZH = re.compile(
    r"按照((?:['''「」'"][一-鿿\w\-·，、]+['''「」'"][\s，、]*){2,})",
    re.UNICODE,
)
_CAT_VALUE = re.compile(r"['''「」'"]([^'''「」'\"]{2,50})['''「」'\"]")
```

Then add the three new branches to `parse_constraint_regex` **before** the `return None` at the end:

```python
    # LOOKUP — point query for a specific entity's attribute value
    m_lu_zh = _LOOKUP_ZH.search(query)
    if m_lu_zh:
        attr = normalise_attribute(m_lu_zh.group("attr"))
        entity = m_lu_zh.group("entity")
        return ConstraintSpec(attribute=attr, operator="lookup", lookup_value=entity)
    m_lu_en = _LOOKUP_EN.search(query)
    if m_lu_en:
        attr = normalise_attribute(m_lu_en.group("attr"))
        entity = m_lu_en.group("entity").strip()
        return ConstraintSpec(attribute=attr, operator="lookup", lookup_value=entity)

    # PARTITION — multi-threshold bucketing
    if _PARTITION_HEADER.search(query):
        attr_raw = _extract_attribute(query)
        if attr_raw:
            boundaries: list[tuple[str, float]] = []
            scale_map = {"亿": 1e8, "万": 1e4, None: 1.0}
            for m_b in _PARTITION_BUCKET.finditer(query):
                label = m_b.group("label").strip()
                val = float(m_b.group("num")) * scale_map.get(m_b.group("scale"), 1.0)
                boundaries.append((label, val))
            if boundaries:
                boundaries.sort(key=lambda x: -x[1])  # high→low
                boundaries.append(("其他", 0.0))
                return ConstraintSpec(
                    attribute=normalise_attribute(attr_raw),
                    operator="partition",
                    partition_boundaries=boundaries,
                )

    # CATEGORICAL — classify documents by type labels
    m_cat = _CATEGORICAL_ZH.search(query)
    if m_cat:
        cats = _CAT_VALUE.findall(m_cat.group(0))
        if len(cats) >= 2:
            # attribute is "case_type" by default for legal classification queries
            return ConstraintSpec(
                attribute="case_type",
                operator="categorical",
                target_categories=cats,
            )

    return None
```

- [ ] **Step 4: Run parser tests — expect PASS**

```bash
python -m pytest tests/test_cara_unified.py -k "parse_" -v
```

Expected: 5 tests PASS

- [ ] **Step 5: Add three new retrieval paths to `ConstraintRetriever.retrieve()`**

In `attrhc/retrieval/constraint_retriever.py`, insert three new path blocks after the existing "Path 3: MAX/MIN" block (before "Path 4: Semantic fallback"):

```python
        # ── Path 5: LOOKUP — O(1) point query ────────────────────────────────
        if use_constraint and constraint.is_lookup():
            matching = self.fact_index.query_lookup(
                constraint.attribute, constraint.lookup_value
            )
            hits: list[tuple[Document, float]] = []
            seen: set[str] = set()
            for f in matching:
                doc = self.db.get(f.chunk_id)
                if doc and f.chunk_id not in seen:
                    hits.append((doc, f.confidence))
                    seen.add(f.chunk_id)
            n_returned = len(hits)
            reduction = round(100.0 * (1.0 - n_returned / max(1, n_total)), 1)
            return hits[:top_k], {
                "method": "lookup",
                "constraint_found": True, "coverage_ok": True,
                "n_total": n_total, "n_pareto": n_returned,
                "reduction_pct": reduction,
            }

        # ── Path 6: PARTITION — all chunks with bucket assignment ─────────────
        if use_constraint and constraint.is_partition():
            buckets = self.fact_index.query_partition(
                constraint.attribute, constraint.partition_boundaries
            )
            hits = []
            seen: set[str] = set()
            for label, facts in buckets.items():
                for f in facts:
                    doc = self.db.get(f.chunk_id)
                    if doc and f.chunk_id not in seen:
                        doc_with_label = Document(
                            doc_id=doc.doc_id,
                            text=doc.text,
                            metadata={**(doc.metadata or {}), "partition_label": label},
                        )
                        hits.append((doc_with_label, f.confidence))
                        seen.add(f.chunk_id)
            # append unindexed docs via semantic score
            omega = self._semantic_scores(q_vec)
            for doc_id, sc in sorted(omega.items(), key=lambda x: -x[1]):
                if doc_id not in seen:
                    doc = self.db.get(doc_id)
                    if doc:
                        hits.append((doc, sc * 0.5))
                        seen.add(doc_id)
            return hits[:top_k], {
                "method": "partition",
                "constraint_found": True, "coverage_ok": True,
                "n_total": n_total, "n_pareto": len(seen),
                "reduction_pct": 0.0,
            }

        # ── Path 7: CATEGORICAL — k representative chunks per category ────────
        if use_constraint and constraint.is_categorical():
            groups = self.fact_index.query_categorical(
                constraint.attribute, constraint.target_categories
            )
            hits = []
            seen: set[str] = set()
            for cat, facts in groups.items():
                for f in facts:
                    doc = self.db.get(f.chunk_id)
                    if doc and f.chunk_id not in seen:
                        hits.append((doc, f.confidence))
                        seen.add(f.chunk_id)
            n_returned = len(seen)
            reduction = round(100.0 * (1.0 - n_returned / max(1, n_total)), 1)
            return hits[:top_k], {
                "method": "categorical",
                "constraint_found": True, "coverage_ok": True,
                "n_total": n_total, "n_pareto": n_returned,
                "reduction_pct": reduction,
            }
```

- [ ] **Step 6: Run all tests — expect PASS**

```bash
python -m pytest tests/test_cara_unified.py -v 2>&1 | tail -10
```

Expected: 29 tests PASS

- [ ] **Step 7: Run full test suite to check regressions**

```bash
python -m pytest tests/ -v --tb=short 2>&1 | tail -20
```

Expected: all pre-existing tests PASS

- [ ] **Step 8: Commit**

```bash
git add attrhc/retrieval/constraint_retriever.py tests/test_cara_unified.py
git commit -m "feat: add LOOKUP/PARTITION/CATEGORICAL retrieval paths to ConstraintRetriever"
```

---

## Task 7: Create `exp_constraint_analysis.py` — Loong constraint taxonomy statistics

**Files:**
- Create: `experiments/exp_constraint_analysis.py`

- [ ] **Step 1: Create the script**

Create `experiments/exp_constraint_analysis.py`:

```python
"""Analyze constraint type distribution across Loong benchmark queries.

Produces Table 1 for the CARA paper: constraint type × level/domain matrix.

Usage
-----
python -m experiments.exp_constraint_analysis \
    --loong-jsonl ~/Loong/data/loong.jsonl \
    --out results/constraint_analysis.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


# ── Constraint classifier ─────────────────────────────────────────────────────

_MAX_MIN     = re.compile(r"(最高|最低|最大|最小|highest|lowest|maximum|minimum)", re.I)
_RANK        = re.compile(r"(排序|递增|递减|排名|ascending|descending|order by)", re.I)
_THRESHOLD   = re.compile(r"(以上|以下|超过|大于|小于|above|below|more than|less than|>=|<=)", re.I)
_PARTITION   = re.compile(r"(分组|分类.*组|categorize|group\s+by|classify.*into)", re.I)
_CATEGORICAL = re.compile(
    r"(按照.*案由.*分类|按案由|case type|classify.*by.*type|classify.*by.*categor)", re.I
)
_LOOKUP      = re.compile(
    r"(是多少|是什么|what is the|what are the|请回答.*是|please (state|give|provide))", re.I
)


def classify_query(q: str) -> str:
    if _CATEGORICAL.search(q):  # check before THRESHOLD (both may match legal queries)
        return "CATEGORICAL"
    if _PARTITION.search(q):
        return "PARTITION"
    if _MAX_MIN.search(q):
        return "MAX/MIN"
    if _RANK.search(q):
        return "RANK"
    if _THRESHOLD.search(q):
        return "THRESHOLD"
    if _LOOKUP.search(q):
        return "LOOKUP"
    return "CHAIN/NONE"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loong-jsonl", default="/root/Loong/data/loong.jsonl")
    parser.add_argument("--out", default="results/constraint_analysis.json")
    args = parser.parse_args()

    with open(args.loong_jsonl) as f:
        records = [json.loads(line) for line in f]

    CONSTRAINT_TYPES = ["LOOKUP", "MAX/MIN", "RANK", "THRESHOLD", "PARTITION", "CATEGORICAL", "CHAIN/NONE"]
    LEVELS  = [1, 2, 3, 4]
    DOMAINS = ["financial", "legal", "paper"]

    # Per cell: {(level, domain): Counter}
    cells: dict[tuple, Counter] = {}
    for rec in records:
        lv = rec.get("level")
        dom = rec.get("type")
        q = rec.get("question", "")
        key = (lv, dom)
        cells.setdefault(key, Counter())
        cells[key][classify_query(q)] += 1

    # Print table
    header = f"{'L/Domain':<18}" + "".join(f"{ct:>14}" for ct in CONSTRAINT_TYPES)
    print(header)
    print("-" * (18 + 14 * len(CONSTRAINT_TYPES)))

    rows = []
    for lv in LEVELS:
        for dom in DOMAINS:
            key = (lv, dom)
            if key not in cells:
                continue
            cnt = cells[key]
            total = sum(cnt.values())
            constrained = total - cnt.get("CHAIN/NONE", 0)
            row = {"level": lv, "domain": dom, "total": total, "constrained": constrained,
                   "constrained_pct": round(100 * constrained / max(1, total), 1)}
            for ct in CONSTRAINT_TYPES:
                row[ct] = cnt.get(ct, 0)
            rows.append(row)
            cells_str = "".join(
                f"{cnt.get(ct, 0):>14}" for ct in CONSTRAINT_TYPES
            )
            print(f"L{lv}-{dom:<14}{cells_str}")

    # Overall totals
    total_all = len(records)
    total_constrained = sum(1 for r in records if classify_query(r.get("question", "")) != "CHAIN/NONE")
    print("-" * (18 + 14 * len(CONSTRAINT_TYPES)))
    print(f"{'TOTAL':<18}  n={total_all}, constrained={total_constrained} ({100*total_constrained//total_all}%)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the analysis**

```bash
python -m experiments.exp_constraint_analysis \
    --loong-jsonl ~/Loong/data/loong.jsonl \
    --out results/constraint_analysis.json
```

Expected: table printed to stdout + `results/constraint_analysis.json` created. Verify L2-financial shows ~71% MAX/MIN and L3-legal shows ~100% CATEGORICAL.

- [ ] **Step 3: Commit**

```bash
git add experiments/exp_constraint_analysis.py results/constraint_analysis.json
git commit -m "feat: add exp_constraint_analysis.py for paper Table 1 (Loong constraint taxonomy)"
```

---

## Self-Review

**Spec coverage check:**
- ✅ Section 4 (Fact model): Task 1
- ✅ Section 4 (ConstraintSpec): Task 2
- ✅ Section 5 (FactIndex extensions + phi_meta): Tasks 3, 4
- ✅ Section 6 (CJKLegalExtractor): Task 5
- ✅ Section 6 (partition boundary parsing): Task 6 (parse_constraint_regex)
- ✅ Section 7 (3 new retrieval paths): Task 6 (ConstraintRetriever)
- ✅ Section 8 Experiment 1 (constraint distribution): Task 7
- ✅ Backward compatibility (old JSON loads): Task 1 Step 5

**Placeholder scan:** No TBDs, all steps have concrete code.

**Type consistency:**
- `ConstraintSpec.partition_boundaries` defined Task 2 → used in Task 4 phi_meta, Task 6 parse + retriever ✅
- `ConstraintSpec.target_categories` defined Task 2 → used in Tasks 4, 6 ✅
- `query_lookup(attribute, value_text)` defined Task 3 → called in Task 4 phi_meta, Task 6 retriever ✅
- `query_partition(attribute, boundaries)` defined Task 3 → called Task 4, Task 6 ✅
- `CJKLegalExtractor` defined Task 5 → referenced Task 5 HybridFactExtractor ✅
- `Document` used in Path 6/7 — already imported in `constraint_retriever.py` via `from attrhc.retrieval.content_db import ContentDB, Document` ✅
