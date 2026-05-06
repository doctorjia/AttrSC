"""MS MARCO loader (local parquet from microsoft/ms_marco).

MS MARCO records have:
    query, passages (dict with text, url, do mmarginal_rank, etc.)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .common import QAExample


def load_msmarco(
    path: str | None = None, split: str = "train", limit: int | None = None
) -> Iterator[QAExample]:
    """Load MS MARCO from local parquet files.

    Args:
        path: Local datasets directory (default: ~/Documents/AttrHC/datasets/MS_MARCO)
        split: One of "train", "validation", "test"
        limit: Maximum number of examples to return
    """
    import pandas as pd

    if path is None:
        path = Path.home() / "Documents/AttrHC/datasets/MS_MARCO"
    else:
        path = Path(path)

    # Find parquet files for the split
    if split == "train":
        # Try v2.1 first (larger), then v1.1
        parquet_files = list(path.glob("v2.1-train*.parquet")) or list(path.glob("train*.parquet"))
    elif split == "validation":
        parquet_files = list(path.glob("*validation*.parquet"))
    elif split == "test":
        parquet_files = list(path.glob("*test*.parquet"))
    else:
        raise ValueError(f"Unknown split: {split}")

    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {path} for split={split}")

    n = 0
    for pf in sorted(parquet_files):
        df = pd.read_parquet(pf)
        for _, row in df.iterrows():
            if limit is not None and n >= limit:
                return

            passages_data = row.get("passages", {})
            if isinstance(passages_data, dict):
                passage_texts = passages_data.get("passage_text", [])
                passage_urls = passages_data.get("url", [])
                contexts = [f"{url}: {text}" for text, url in zip(passage_texts, passage_urls)]
            elif isinstance(passages_data, list):
                contexts = [p.get("passage_text", str(p)) if isinstance(p, dict) else str(p) for p in passages_data]
            else:
                contexts = []

            yield QAExample(
                qid=str(row.get("query_id", n)),
                question=row.get("query", ""),
                answers=[],  # MS MARCO doesn't have explicit answers in all splits
                contexts=contexts,
                meta={
                    "wellFormedAnswer": row.get("wellFormedAnswer", ""),
                    "isFinalAnnotatorDecision": row.get("isFinalAnnotatorDecision", ""),
                },
            )
            n += 1
