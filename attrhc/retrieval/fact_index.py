"""Fact index: inverted store for constraint-aware chunk retrieval.

Stores (entity, attribute, value, unit, period) facts extracted offline from
document chunks.  At query time the index supports four operations:

  query_max(attribute)                  → chunk_ids of entities with top value
  query_min(attribute)                  → chunk_ids of entities with lowest value
  query_threshold(attribute, op, v)     → chunk_ids satisfying the predicate
  query_rank(attribute, ascending)      → all chunk_ids sorted by value

The index also exposes a constraint satisfaction score φ_meta(chunk_id, C)
∈ [0, 1] that replaces the keyword-presence binary φ used in schema-guided
retrieval.  This score has genuine discrimination power for numerical
comparison queries where the keyword appears in every candidate chunk.
"""

from __future__ import annotations

import bisect
import json
import math
import operator as _op
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Literal

from .fact_extractor import Fact


# ── Constraint specification ───────────────────────────────────────────────────

_OPS: dict[str, Callable[[float, float], bool]] = {
    ">=": _op.ge, ">": _op.gt,
    "<=": _op.le, "<": _op.lt,
    "=":  _op.eq, "==": _op.eq,
}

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


# ── FactIndex ─────────────────────────────────────────────────────────────────

class FactIndex:
    """In-memory inverted index over extracted facts.

    Structure:
        _by_attr  : attribute → list[Fact]          (for constraint queries)
        _by_chunk : chunk_id  → list[Fact]           (for lookup by chunk)
        _by_entity: entity    → list[Fact]           (for entity-centric view)
    """

    def __init__(self) -> None:
        self._by_attr: dict[str, list[Fact]] = defaultdict(list)
        self._by_chunk: dict[str, list[Fact]] = defaultdict(list)
        self._by_entity: dict[str, list[Fact]] = defaultdict(list)
        # secondary index for categorical facts: {attribute: {chunk_id: value_text}}
        self._categorical: dict[str, dict[str, str]] = defaultdict(dict)
        self._n_facts: int = 0

    # ── Ingestion ─────────────────────────────────────────────────────────────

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

    def add_chunk_facts(self, chunk_id: str, facts: list[Fact]) -> None:
        self.add_facts(facts)

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def n_facts(self) -> int:
        return self._n_facts

    @property
    def attributes(self) -> list[str]:
        return list(self._by_attr.keys())

    def facts_for_attribute(self, attribute: str) -> list[Fact]:
        return self._by_attr.get(attribute, [])

    def facts_for_chunk(self, chunk_id: str) -> list[Fact]:
        return self._by_chunk.get(chunk_id, [])

    # ── Constraint queries ────────────────────────────────────────────────────

    def query_max(self, attribute: str, top_k: int = 1) -> list[Fact]:
        """Return top_k facts with the highest value for attribute."""
        facts = [f for f in self._by_attr.get(attribute, []) if f.is_valid()]
        if not facts:
            return []
        facts.sort(key=lambda f: f.value, reverse=True)
        return facts[:top_k]

    def query_min(self, attribute: str, top_k: int = 1) -> list[Fact]:
        """Return top_k facts with the lowest value for attribute."""
        facts = [f for f in self._by_attr.get(attribute, []) if f.is_valid()]
        if not facts:
            return []
        facts.sort(key=lambda f: f.value)
        return facts[:top_k]

    def query_threshold(
        self,
        attribute: str,
        op_str: str,    # ">=", ">", "<=", "<", "="
        threshold: float,
    ) -> list[Fact]:
        """Return all facts satisfying value op threshold."""
        op_fn = _OPS.get(op_str)
        if op_fn is None:
            raise ValueError(f"Unknown operator: {op_str!r}")
        return [
            f for f in self._by_attr.get(attribute, [])
            if f.is_valid() and op_fn(f.value, threshold)
        ]

    def query_rank(
        self,
        attribute: str,
        ascending: bool = True,
    ) -> list[Fact]:
        """Return all facts sorted by value (for RANK/SORT queries)."""
        facts = [f for f in self._by_attr.get(attribute, []) if f.is_valid()]
        facts.sort(key=lambda f: f.value, reverse=not ascending)
        return facts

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

    # ── φ_meta constraint satisfaction score ──────────────────────────────────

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
            # Use bisect on negated values for correct rank with duplicates.
            neg_values = [-x for x in values]
            rank = bisect.bisect_left(neg_values, -v)
            if rank >= len(values):
                return 0.0
            return max(0.0, 1.0 - rank / len(values))
        if op in ("min", "rank_asc"):
            values = sorted([f.value for f in all_facts])
            rank = bisect.bisect_left(values, v)
            if rank >= len(values):
                return 0.0
            return max(0.0, 1.0 - rank / len(values))
        op_fn = _OPS.get(op)
        if op_fn and op_fn(v, constraint.threshold):
            return 1.0
        return 0.0

    # ── Coverage statistics ────────────────────────────────────────────────────

    def coverage_report(self) -> dict:
        """Summary statistics about index coverage."""
        return {
            "n_facts": self._n_facts,
            "n_attributes": len(self._by_attr),
            "n_chunks": len(self._by_chunk),
            "n_entities": len(self._by_entity),
            "top_attributes": [
                {"attribute": a, "n_facts": len(fs)}
                for a, fs in sorted(
                    self._by_attr.items(), key=lambda x: -len(x[1])
                )[:20]
            ],
        }

    # ── Serialisation ─────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "facts": [asdict(f) for facts in self._by_attr.values() for f in facts]
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "FactIndex":
        path = Path(path)
        data = json.loads(path.read_text())
        idx = cls()
        for d in data.get("facts", []):
            try:
                f = Fact(**d)
                if f.is_valid():
                    idx._by_attr[f.attribute].append(f)
                    idx._by_chunk[f.chunk_id].append(f)
                    idx._by_entity[f.entity].append(f)
                    idx._n_facts += 1
            except Exception:
                continue
        return idx
