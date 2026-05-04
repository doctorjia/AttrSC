"""PopQA loader (HuggingFace `akariasai/PopQA`).

PopQA fields used: id, question, possible_answers (json list).
"""

from __future__ import annotations

import json
from typing import Iterator

from .common import QAExample


def load_popqa(split: str = "test", limit: int | None = None) -> Iterator[QAExample]:
    from datasets import load_dataset

    ds = load_dataset("akariasai/PopQA", split=split)
    n = 0
    for row in ds:
        if limit is not None and n >= limit:
            break
        answers_raw = row.get("possible_answers") or row.get("answer") or "[]"
        if isinstance(answers_raw, str):
            try:
                answers = json.loads(answers_raw)
            except Exception:
                answers = [answers_raw]
        else:
            answers = list(answers_raw)
        yield QAExample(
            qid=str(row.get("id", n)),
            question=row["question"],
            answers=[str(a) for a in answers if a],
            meta={k: row[k] for k in ("subj", "prop", "obj", "s_uri", "o_uri", "prop_id") if k in row},
        )
        n += 1
