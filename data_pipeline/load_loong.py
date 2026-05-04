"""Loong long-context QA loader (HuggingFace `Tongyi-NLP/Loong`)."""

from __future__ import annotations

from typing import Iterator

from .common import QAExample


def load_loong(split: str = "test", limit: int | None = None) -> Iterator[QAExample]:
    from datasets import load_dataset

    last_err: Exception | None = None
    for name in ("Tongyi-NLP/Loong", "tongyi-nlp/Loong"):
        try:
            ds = load_dataset(name, split=split)
            break
        except Exception as e:
            last_err = e
            ds = None
    if ds is None:
        raise RuntimeError(f"Loong: could not load via datasets ({last_err})")

    n = 0
    for row in ds:
        if limit is not None and n >= limit:
            break
        ctx = row.get("context") or row.get("documents") or []
        if isinstance(ctx, str):
            ctx = [ctx]
        ans = row.get("answer") or []
        if isinstance(ans, str):
            ans = [ans]
        yield QAExample(
            qid=str(row.get("id", n)),
            question=row.get("question") or row.get("query"),
            answers=[str(a) for a in ans if a],
            contexts=list(ctx),
            meta={
                k: row[k]
                for k in row.keys()
                if k not in {"question", "query", "answer", "context", "documents"}
            },
        )
        n += 1
