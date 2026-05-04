"""CRAG loader (Meta CRAG benchmark — local jsonl preferred since the official
release ships as JSONL). Falls back to HuggingFace `metaresearch/crag-mock` if
available.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from attrhc.utils.io import read_jsonl
from .common import QAExample


def load_crag(
    path: str | None = None, split: str = "test", limit: int | None = None
) -> Iterator[QAExample]:
    if path:
        p = Path(path)
        if p.exists():
            n = 0
            for row in read_jsonl(p):
                if limit is not None and n >= limit:
                    break
                yield QAExample(
                    qid=str(row.get("interaction_id", row.get("id", n))),
                    question=row["query"] if "query" in row else row["question"],
                    answers=[row.get("answer") or ""],
                    contexts=row.get("search_results", []) or row.get("contexts", []),
                    meta={
                        k: row[k]
                        for k in ("domain", "question_type", "static_or_dynamic")
                        if k in row
                    },
                )
                n += 1
            return

    # HuggingFace fallback (best-effort)
    try:
        from datasets import load_dataset

        ds = load_dataset("metaresearch/crag-mock", split=split)
    except Exception as e:
        raise RuntimeError(
            f"CRAG: provide local jsonl path or install datasets with HF access: {e}"
        )
    n = 0
    for row in ds:
        if limit is not None and n >= limit:
            break
        yield QAExample(
            qid=str(row.get("interaction_id", n)),
            question=row.get("query") or row.get("question"),
            answers=[row.get("answer") or ""],
            contexts=row.get("search_results", []) or [],
            meta={k: row[k] for k in row.keys() if k not in {"query", "answer", "search_results"}},
        )
        n += 1
