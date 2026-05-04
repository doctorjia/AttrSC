"""TimeQA loader (HuggingFace `chenghao/time_sensitive_QA` mirror).

TimeQA records have:
    question, answer (list), context (list of passages), idx
"""

from __future__ import annotations

from typing import Iterator

from .common import QAExample

CANDIDATE_SOURCES = (
    ("chenghao/time_sensitive_QA", None),
    ("HuggingFaceH4/timeqa", None),
)


def load_timeqa(split: str = "validation", limit: int | None = None) -> Iterator[QAExample]:
    from datasets import load_dataset

    ds = None
    last_err: Exception | None = None
    for name, cfg in CANDIDATE_SOURCES:
        try:
            ds = load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
            break
        except Exception as e:
            last_err = e
    if ds is None:
        raise RuntimeError(f"could not load TimeQA from any candidate source: {last_err}")

    n = 0
    for row in ds:
        if limit is not None and n >= limit:
            break
        answers = row.get("answer") or row.get("answers") or []
        if isinstance(answers, str):
            answers = [answers]
        ctx = row.get("context") or row.get("paragraphs") or []
        if isinstance(ctx, str):
            ctx = [ctx]
        yield QAExample(
            qid=str(row.get("idx", row.get("id", n))),
            question=row["question"],
            answers=[str(a) for a in answers if a],
            contexts=list(ctx),
            meta={k: row[k] for k in row.keys() if k not in {"question", "answer", "context"}},
        )
        n += 1
