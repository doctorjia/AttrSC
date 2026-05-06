"""PubMed QA loader (local parquet from qiaojin/PubMedQA).

PubMedQA records have:
    question, context (dict with background, body, conclusion), final_decision
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .common import QAExample


def load_pubmed_qa(
    path: str | None = None, split: str = "train", limit: int | None = None
) -> Iterator[QAExample]:
    """Load PubMedQA from local parquet files.

    Args:
        path: Local datasets directory (default: ~/Documents/AttrHC/datasets/PubMed_QA)
        split: One of "train", "pqa_artificial", "pqa_labeled", "pqa_unlabeled"
        limit: Maximum number of examples to return
    """
    import pandas as pd

    if path is None:
        path = Path.home() / "Documents/AttrHC/datasets/PubMed_QA"
    else:
        path = Path(path)

    # Map split to parquet file
    split_file_map = {
        "train": "pqa_artificial-train.parquet",
        "pqa_artificial": "pqa_artificial-train.parquet",
        "pqa_labeled": "pqa_labeled-train.parquet",
        "pqa_unlabeled": "pqa_unlabeled-train.parquet",
    }

    filename = split_file_map.get(split, f"{split}.parquet")
    parquet_file = path / filename

    if not parquet_file.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_file}")

    df = pd.read_parquet(parquet_file)
    n = 0
    for _, row in df.iterrows():
        if limit is not None and n >= limit:
            return

        ctx = row.get("context", {})
        if isinstance(ctx, dict):
            context_parts = [
                ctx.get("background", ""),
                ctx.get("body", ""),
                ctx.get("conclusion", ""),
            ]
            contexts = [c for c in context_parts if c]
        else:
            contexts = [str(ctx)] if ctx else []

        yield QAExample(
            qid=str(row.get("id", n)),
            question=row.get("question", ""),
            answers=[str(row.get("final_decision", ""))],
            contexts=contexts,
            meta={
                "prompt": row.get("prompt", ""),
                "吉": row.get("吉", ""),  # long answer label if present
            },
        )
        n += 1
