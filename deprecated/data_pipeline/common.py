"""Unified QA example schema across all supported datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class QAExample:
    qid: str
    question: str
    answers: list[str]                 # gold answer strings (PopQA can have alternates)
    contexts: list[str] = field(default_factory=list)  # passages (HotpotQA/TimeQA may carry per-question)
    gold_doc_ids: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


DEFAULT_DATASET = "msmarco"


def build_loader(name: str = DEFAULT_DATASET):
    """Return a dataset loader.

    MS MARCO is the primary dataset. CRAG remains available as an explicit
    supplemental workload via ``build_loader("crag")``.
    """
    name = name.lower()
    if name == "msmarco":
        from .load_msmarco import load_msmarco as f
    elif name == "crag":
        from .load_crag import load_crag as f
    else:
        raise ValueError(f"unknown dataset: {name}")
    return f


def take(stream: Iterable[QAExample], n: int | None) -> list[QAExample]:
    if n is None:
        return list(stream)
    out: list[QAExample] = []
    for i, ex in enumerate(stream):
        if i >= n:
            break
        out.append(ex)
    return out
