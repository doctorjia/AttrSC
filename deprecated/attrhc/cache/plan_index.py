"""DEPRECATED — `PlanIndex` is not used by AttrSC v5.

Reason: `PlanIndex` is a pre-v5 candidate-generation index based on
typed buckets + PMI-based query expansion. v5's production lookup
(`AttrSC._passes_hard_gate` + `lookup_two_tier`) operates over the
flat `cache.entries` dict with typed sub-goal checks directly — no
`PlanIndex` candidate generator in the hot path.

Kept in place because some pre-v5 experiment scripts (in
`deprecated/experiments/`) still construct it. Do not use in new code.

---

Plan-side index over cache entries (PDF slide 18-19) — historical
reference.

Maps:
- M_attr: AttrType -> list[entry_id] for fast type-filtered candidate lookup
- M_doc: evidence_id -> set[entry_id] for evidence-driven lookup
- pmi: type-cooccurrence statistics for query expansion

Acts as the "candidate generator" upstream of the typed-similarity matcher
and the set-cover step. Bounded-fanout: candidate set is intersected from
the buckets of the active types in the query.
"""

from __future__ import annotations

import warnings
from collections import defaultdict

warnings.warn(
    "attrhc.cache.plan_index is DEPRECATED — PlanIndex is not used by "
    "AttrSC v5.",
    DeprecationWarning,
    stacklevel=2,
)

from ..decompose.schema import AttrType
from .entry import CacheEntry


class PlanIndex:
    def __init__(self) -> None:
        self.m_attr: dict[AttrType, set[str]] = defaultdict(set)
        self.m_doc: dict[str, set[str]] = defaultdict(set)
        self._cooc: dict[tuple[AttrType, AttrType], int] = defaultdict(int)
        self._type_count: dict[AttrType, int] = defaultdict(int)
        self._n_entries = 0

    def add(self, entry: CacheEntry) -> None:
        types = entry.types_covered()
        for t in types:
            self.m_attr[t].add(entry.entry_id)
            self._type_count[t] += 1
        for ev in entry.evidence_ids:
            self.m_doc[ev].add(entry.entry_id)
        ts = sorted(types, key=lambda x: x.value)
        for i, a in enumerate(ts):
            for b in ts[i + 1 :]:
                self._cooc[(a, b)] += 1
                self._cooc[(b, a)] += 1
        self._n_entries += 1

    def remove(self, entry: CacheEntry) -> None:
        for t in entry.types_covered():
            self.m_attr[t].discard(entry.entry_id)
            self._type_count[t] = max(0, self._type_count[t] - 1)
        for ev in entry.evidence_ids:
            self.m_doc[ev].discard(entry.entry_id)
        self._n_entries = max(0, self._n_entries - 1)

    def candidates_for_types(self, types: list[AttrType]) -> set[str]:
        if not types:
            return set()
        sets = [self.m_attr.get(t, set()) for t in types]
        # union (any-type match) — set-cover step handles partial coverage
        out: set[str] = set()
        for s in sets:
            out |= s
        return out

    def candidates_for_evidence(self, evidence_ids: list[str]) -> set[str]:
        out: set[str] = set()
        for ev in evidence_ids:
            out |= self.m_doc.get(ev, set())
        return out

    def expand_types_pmi(self, types: list[AttrType], top_k: int = 1) -> list[AttrType]:
        """Add up-to top_k highly co-occurring types to the active set."""
        if self._n_entries == 0 or not types:
            return list(types)
        scored: dict[AttrType, float] = {}
        for t in types:
            for (a, b), c in self._cooc.items():
                if a != t:
                    continue
                if b in types:
                    continue
                pa = self._type_count[a] / self._n_entries
                pb = self._type_count[b] / self._n_entries
                pab = c / self._n_entries
                if pa <= 0 or pb <= 0 or pab <= 0:
                    continue
                import math

                pmi = math.log(pab / (pa * pb))
                scored[b] = max(scored.get(b, 0.0), pmi)
        ranked = sorted(scored.items(), key=lambda kv: -kv[1])
        return list(types) + [t for t, _ in ranked[:top_k]]
