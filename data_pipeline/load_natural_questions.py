"""Natural Questions loader (HuggingFace: google-research-datasets/natural_questions).

HF stores annotations in columnar format (dict-of-lists, not list-of-dicts).
Answers are extracted from short_answers[*].text across all annotators.
Contexts are built from the article's non-HTML tokens (first ~500 words).
"""

from __future__ import annotations

from typing import Iterator

from .common import QAExample


def load_natural_questions(
    path: str | None = None,
    split: str = "validation",
    limit: int | None = None,
) -> Iterator[QAExample]:
    """Load Natural Questions from HuggingFace (auto-cached locally).

    Args:
        path: Unused (kept for loader interface compatibility).
        split: One of "train", "validation".
        limit: Maximum number of examples to return.
    """
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/natural_questions", split=split)

    n = 0
    for row in ds:
        if limit is not None and n >= limit:
            return

        # --- answers ----------------------------------------------------------
        # annotations is a dict-of-lists: {'short_answers': [per-annotator dicts], ...}
        anns = row.get("annotations") or {}
        short_ann_list = anns.get("short_answers") or []
        yes_no_list = anns.get("yes_no_answer") or []

        answers: list[str] = []
        seen: set[str] = set()
        for sa_ann in short_ann_list:
            for text in (sa_ann.get("text") or []):
                if text and text not in seen:
                    answers.append(text)
                    seen.add(text)

        if not answers:
            for yn in yes_no_list:
                if yn == 1:
                    answers = ["yes"]
                    break
                elif yn == 0:
                    answers = ["no"]
                    break

        # --- context ----------------------------------------------------------
        # Extract readable text by filtering out HTML tokens, then take the
        # first ~500 words as a single passage.
        doc = row.get("document") or {}
        toks = doc.get("tokens") or {}
        tokens: list[str] = list(toks.get("token") or [])
        is_html: list[bool] = list(toks.get("is_html") or [False] * len(tokens))

        text_words = [t for t, h in zip(tokens, is_html) if not h][:500]
        context_str = " ".join(text_words).strip()

        contexts = [context_str] if context_str else []

        # --- question ---------------------------------------------------------
        q_field = row.get("question") or {}
        question = q_field.get("text", "") if isinstance(q_field, dict) else str(q_field)

        yield QAExample(
            qid=str(row.get("id", n)),
            question=question,
            answers=answers,
            contexts=contexts,
            meta={
                "title": doc.get("title", ""),
                "url": doc.get("url", ""),
            },
        )
        n += 1
