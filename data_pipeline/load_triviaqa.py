"""TriviaQA loader (local parquet from mandarjoshi/trivia_qa).

TriviaQA records have:
    question, answer (dict with aliases, normalized_aliases, text), context (list of strings)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .common import QAExample


def load_triviaqa(
    path: str | None = None, split: str = "train", limit: int | None = None
) -> Iterator[QAExample]:
    """Load TriviaQA from local parquet files.

    Args:
        path: Local datasets directory (default: ~/Documents/AttrHC/datasets/TriviaQA)
        split: One of "train", "validation", "test"
        limit: Maximum number of examples to return
    """
    import pandas as pd

    if path is None:
        path = Path.home() / "Documents/AttrHC/datasets/TriviaQA"
    else:
        path = Path(path)

    # Find parquet files for the split
    if split == "train":
        pattern = "rc-train-*.parquet"
    elif split == "validation":
        pattern = "rc-validation-*.parquet"
    elif split == "test":
        pattern = "rc-test-*.parquet"
    else:
        raise ValueError(f"Unknown split: {split}")

    parquet_files = sorted(path.glob(pattern))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {path} matching {pattern}")

    n = 0
    for pf in parquet_files:
        df = pd.read_parquet(pf)
        for _, row in df.iterrows():
            if limit is not None and n >= limit:
                return

            answer_data = row.get("answer", {})
            if isinstance(answer_data, dict):
                answer_texts = answer_data.get("aliases", []) + [answer_data.get("text", "")]
                answers = [str(a) for a in answer_texts if a]
            else:
                answers = [str(answer_data)] if answer_data else []

            ctx = row.get("context", [])
            if isinstance(ctx, list):
                contexts = [c.get("text", str(c)) if isinstance(c, dict) else str(c) for c in ctx]
            else:
                contexts = []

            yield QAExample(
                qid=str(row.get("question_id", n)),
                question=row.get("question", ""),
                answers=answers,
                contexts=contexts,
                meta={
                    "source": row.get("source", ""),
                    "url": row.get("url", ""),
                },
            )
            n += 1
