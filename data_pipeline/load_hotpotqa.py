"""HotpotQA loader (HuggingFace `hotpot_qa` dataset).

HotpotQA records have:
    question, answer, context (dict with title/sentences), supporting_facts, id, type, level
"""

from __future__ import annotations

from typing import Iterator

from .common import QAExample


def load_hotpotqa(
    path: str | None = None,
    split: str = "validation",
    config: str = "distractor",
    limit: int | None = None,
) -> Iterator[QAExample]:
    """Load HotpotQA from HuggingFace datasets.

    Args:
        path: Ignored (for compatibility with loader interface)
        split: One of "train", "validation"
        config: One of "distractor", "fullwiki"
        limit: Maximum number of examples to return
    """
    from datasets import load_dataset

    ds = load_dataset("hotpot_qa", config, split=split)

    n = 0
    for row in ds:
        if limit is not None and n >= limit:
            return

        ctx = row.get("context") or {}
        if isinstance(ctx, dict):
            titles = ctx.get("title", [])
            sents = ctx.get("sentences", [])
            passages = []
            for t, ss in zip(titles, sents):
                if isinstance(ss, list):
                    text = " ".join(ss)
                else:
                    text = str(ss)
                passages.append(f"{t}: {text}")
        else:
            passages = [str(ctx)] if ctx else []

        sup = row.get("supporting_facts", {})
        if isinstance(sup, dict):
            sup_titles = list(set(sup.get("title", []))) if sup else []
        else:
            sup_titles = []

        yield QAExample(
            qid=str(row.get("id", n)),
            question=row.get("question", ""),
            answers=[str(row.get("answer", ""))],
            contexts=passages,
            gold_doc_ids=sup_titles,
            meta={
                "type": row.get("type", ""),
                "level": row.get("level", ""),
            },
        )
        n += 1
