"""HotpotQA loader (local parquet from hotpotqa/hotpot_qa).

HotpotQA records have:
    question, answer, context (dict with title/sentences), supporting_facts, id, type, level
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .common import QAExample


def load_hotpotqa(
    path: str | None = None,
    split: str = "validation",
    config: str = "distractor",
    limit: int | None = None,
) -> Iterator[QAExample]:
    """Load HotpotQA from local parquet files.

    Args:
        path: Local datasets directory (default: ~/Documents/AttrHC/datasets/HotpotQA)
        split: One of "train", "validation"
        config: One of "distractor", "fullwiki"
        limit: Maximum number of examples to return
    """
    import pandas as pd

    if path is None:
        path = Path.home() / "Documents/AttrHC/datasets/HotpotQA"
    else:
        path = Path(path)

    # Map config and split to parquet file
    filename = f"{config}-{split}-0000.parquet"
    parquet_file = path / filename

    if not parquet_file.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_file}")

    df = pd.read_parquet(parquet_file)
    n = 0
    for _, row in df.iterrows():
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
