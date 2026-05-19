"""TriviaQA rc loader (HuggingFace: mandarjoshi/trivia_qa, config rc).

Fields used:
    question        → question
    question_id     → qid
    answer          → answers (value + aliases, deduplicated)
    search_results.search_context  → contexts (web snippets)
    entity_pages.wiki_context      → contexts (Wikipedia passages)
"""

from __future__ import annotations

from typing import Iterator

from .common import QAExample


def load_triviaqa(
    path: str | None = None,
    split: str = "validation",
    limit: int | None = None,
) -> Iterator[QAExample]:
    """Load TriviaQA rc from HuggingFace (auto-cached locally).

    Args:
        path: Unused (kept for loader interface compatibility).
        split: One of "train", "validation", "test".
        limit: Maximum number of examples to return.
    """
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc", split=split)

    n = 0
    for row in ds:
        if limit is not None and n >= limit:
            return

        answer_data = row.get("answer") or {}
        value = answer_data.get("value", "")
        aliases: list[str] = list(answer_data.get("aliases") or [])
        # Deduplicate while preserving order; canonical value first.
        seen: set[str] = set()
        answers: list[str] = []
        for a in ([value] + aliases):
            if a and a not in seen:
                answers.append(a)
                seen.add(a)

        contexts: list[str] = []
        sr = row.get("search_results") or {}
        if isinstance(sr, dict):
            contexts.extend(c for c in (sr.get("search_context") or []) if c)
        ep = row.get("entity_pages") or {}
        if isinstance(ep, dict):
            contexts.extend(c for c in (ep.get("wiki_context") or []) if c)

        yield QAExample(
            qid=str(row.get("question_id", n)),
            question=row.get("question", ""),
            answers=answers,
            contexts=contexts,
            meta={"source": row.get("question_source", "")},
        )
        n += 1
