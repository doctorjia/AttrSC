"""Quora Question Pairs loader (local parquet from AlekseyKorshuk/quora-question-pairs).

Quora QP records have:
    question1, question2, is_duplicate
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .common import QAExample


def load_quora_qp(
    path: str | None = None, split: str = "train", limit: int | None = None
) -> Iterator[QAExample]:
    """Load Quora Question Pairs from local parquet files.

    Args:
        path: Local datasets directory (default: ~/Documents/AttrHC/datasets/Quora_Question_Pairs)
        split: Only "train" is available
        limit: Maximum number of examples to return
    """
    import pandas as pd

    if path is None:
        path = Path.home() / "Documents/AttrHC/datasets/Quora_Question_Pairs"
    else:
        path = Path(path)

    parquet_file = path / "train.parquet"
    if not parquet_file.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_file}")

    df = pd.read_parquet(parquet_file)
    n = 0
    for _, row in df.iterrows():
        if limit is not None and n >= limit:
            return

        # For semantic cache, we treat this as a question pair
        # qid is generated from index
        q1 = str(row.get("question1", ""))
        q2 = str(row.get("question2", ""))
        is_dup = row.get("is_duplicate", -1)

        yield QAExample(
            qid=str(n),
            question=q1,
            answers=[q2],  # The second question as the "answer"
            contexts=[q2],  # Also store in contexts
            gold_doc_ids=[str(is_dup)],  # Store duplicate label
            meta={
                "question2": q2,
                "is_duplicate": int(is_dup) if is_dup != -1 else -1,
            },
        )
        n += 1
