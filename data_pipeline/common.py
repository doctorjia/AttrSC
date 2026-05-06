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
    elif name == "natural_questions":
        from .load_natural_questions import load_natural_questions as f
    elif name == "msmarco":
        from .load_msmarco import load_msmarco as f
    elif name == "triviaqa":
        from .load_triviaqa import load_triviaqa as f
    elif name == "pubmed_qa":
        from .load_pubmed_qa import load_pubmed_qa as f
    elif name == "quora_qp":
        from .load_quora_qp import load_quora_qp as f
    elif name == "eli5":
        from .load_eli5 import load_eli5 as f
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
