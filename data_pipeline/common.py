"""Unified QA example schema across CRAG/PopQA/HotpotQA/TimeQA/Loong (PDF Table 1)."""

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


def build_loader(name: str):
    name = name.lower()
    if name == "popqa":
        from .load_popqa import load_popqa as f
    elif name == "hotpotqa":
        from .load_hotpotqa import load_hotpotqa as f
    elif name == "timeqa":
        from .load_timeqa import load_timeqa as f
    elif name == "crag":
        from .load_crag import load_crag as f
    elif name == "loong":
        from .load_loong import load_loong as f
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
