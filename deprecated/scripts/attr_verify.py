"""Post-hoc attribute verification for v6-v2 generated queries.

Used by Stage 2/3 generators to verify that LLM-produced paraphrases/hn
actually satisfy the typed-attribute constraints we put in the prompt.

Two distinct checks:
  * verify_attrs(q, src_bag, new=new_bag) — all src attrs present in new
    (paraphrase mode).
  * verify_excluded(q, new=new_bag, excluded_bag) — no excluded attr
    leaked into new (hn mode).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.decompose.schema import AttrType


@dataclass
class AttrBag:
    entity: list[str] = field(default_factory=list)
    time: list[str] = field(default_factory=list)
    numeric: list[str] = field(default_factory=list)
    geo: list[str] = field(default_factory=list)

    def flat(self) -> list[str]:
        return self.entity + self.time + self.numeric + self.geo


# Lazy singleton — spaCy load is expensive (~3-5s)
_decomposer: RuleBasedDecomposer | None = None


def _get_decomposer() -> RuleBasedDecomposer:
    global _decomposer
    if _decomposer is None:
        _decomposer = RuleBasedDecomposer()
    return _decomposer


def extract_attrs_from_query(q: str) -> AttrBag:
    """Run RuleBasedDecomposer on q and collect verbatim typed values."""
    decomp = _get_decomposer()(q)
    bag = AttrBag()
    for sg in decomp.sub_goals:
        if sg.type in (AttrType.ENTITY, AttrType.CATEGORY):
            v: Any = getattr(sg, "value", None)
            if v:
                bag.entity.append(str(v))
        elif sg.type == AttrType.TIME:
            for attr in ("start", "end"):
                v = getattr(sg, attr, None)
                if v:
                    bag.time.append(str(v))
        elif sg.type == AttrType.NUMERIC:
            v = getattr(sg, "value", None)
            if v is not None:
                bag.numeric.append(str(v))
        elif sg.type == AttrType.GEO:
            v = getattr(sg, "name", None)
            if v:
                bag.geo.append(str(v))
    return bag


def _attr_in_attrs(needle: str, haystack_bag: AttrBag) -> bool:
    """Case-insensitive substring check: does `needle` appear in any value of bag?"""
    needle_l = needle.lower()
    for hay in haystack_bag.flat():
        if needle_l in hay.lower():
            return True
    return False


def verify_attrs(
    new_q: str, src_bag: AttrBag, *,
    new: AttrBag | None = None,
) -> tuple[bool, list[str], list[str]]:
    """For PARAPHRASE mode: every attr in src_bag must be in new_bag.

    Args:
        new_q: the LLM-generated query (used for future logging only).
        src_bag: the source query's attribute bag.
        new: the LLM-generated query's attribute bag. If None, runs the
            decomposer on new_q (slow — prefer passing `new`).

    Returns:
        (passed, missing, extra) where missing is src attrs absent from new,
        extra is new attrs not in src (informational only).
    """
    if new is None:
        new = extract_attrs_from_query(new_q)
    missing = [a for a in src_bag.flat() if not _attr_in_attrs(a, new)]
    passed = len(missing) == 0
    extra = [a for a in new.flat() if not _attr_in_attrs(a, src_bag)]
    return passed, missing, extra


def verify_excluded(
    new_q: str, *,
    new: AttrBag | None = None,
    excluded_bag: AttrBag,
) -> tuple[bool, list[str]]:
    """For HN mode: NONE of the attrs in excluded_bag may appear in new.

    Returns (ok, violated) where violated is the list of excluded attrs
    that DID leak into new.
    """
    if new is None:
        new = extract_attrs_from_query(new_q)
    violated = [a for a in excluded_bag.flat() if _attr_in_attrs(a, new)]
    return len(violated) == 0, violated
