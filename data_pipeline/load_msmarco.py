"""MS MARCO v2.1 loader (HuggingFace: microsoft/ms_marco).

Fields used:
    query        → question
    query_id     → qid
    answers      → answers (list; may be empty for some rows)
    wellFormedAnswers → fallback answers
    passages     → contexts (passage_text with URL prefix)
    query_type   → meta
"""

from __future__ import annotations

from typing import Iterator

from .common import QAExample


def load_msmarco(
    path: str | None = None,
    split: str = "validation",
    limit: int | None = None,
) -> Iterator[QAExample]:
    """Load MS MARCO v2.1 from HuggingFace (auto-cached locally).

    Args:
        path: Unused (kept for loader interface compatibility).
        split: One of "train", "validation".
        limit: Maximum number of examples to return.
    """
    from datasets import load_dataset

    ds = load_dataset("microsoft/ms_marco", "v2.1", split=split)

    n = 0
    for row in ds:
        if limit is not None and n >= limit:
            return

        # Primary answers field; fall back to wellFormedAnswers when empty.
        answers: list[str] = list(row.get("answers") or [])
        if not answers:
            wfa = row.get("wellFormedAnswers") or []
            answers = [w for w in wfa if w and w != "[]"]

        passages = row.get("passages") or {}
        if isinstance(passages, dict):
            texts = passages.get("passage_text") or []
            urls = passages.get("url") or []
            # Pair each passage with its URL for provenance.
            contexts = [
                f"{url}: {text}" if url else text
                for text, url in zip(texts, urls or ([""] * len(texts)))
            ]
        else:
            contexts = []

        yield QAExample(
            qid=str(row.get("query_id", n)),
            question=row.get("query", ""),
            answers=answers,
            contexts=contexts,
            meta={"query_type": row.get("query_type", "")},
        )
        n += 1
