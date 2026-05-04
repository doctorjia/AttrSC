"""HotpotQA loader (HuggingFace `hotpot_qa`)."""

from __future__ import annotations

from typing import Iterator

from .common import QAExample


def load_hotpotqa(
    split: str = "validation",
    config: str = "distractor",
    limit: int | None = None,
) -> Iterator[QAExample]:
    from datasets import load_dataset

    ds = load_dataset("hotpot_qa", config, split=split)
    n = 0
    for row in ds:
        if limit is not None and n >= limit:
            break
        ctx = row.get("context") or {}
        titles = ctx.get("title", [])
        sents = ctx.get("sentences", [])
        passages = []
        gold_ids = []
        for t, ss in zip(titles, sents):
            text = " ".join(ss)
            passages.append(f"{t}: {text}")
            gold_ids.append(t)
        sup = row.get("supporting_facts", {})
        sup_titles = list(set(sup.get("title", []))) if sup else []
        yield QAExample(
            qid=str(row.get("id", n)),
            question=row["question"],
            answers=[row["answer"]],
            contexts=passages,
            gold_doc_ids=sup_titles or gold_ids,
            meta={"type": row.get("type"), "level": row.get("level")},
        )
        n += 1
