"""Natural Questions loader (local parquet from google-research-datasets/natural_questions).

NQ records have:
    question_text, answer (dict with short/long/all_text), annotations (list of annotations)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .common import QAExample


def load_natural_questions(
    path: str | None = None, split: str = "validation", limit: int | None = None
) -> Iterator[QAExample]:
    """Load Natural Questions from local parquet files.

    Args:
        path: Local datasets directory (default: ~/Documents/AttrHC/datasets/Natural_Questions)
        split: One of "validation", "test", or "train"
        limit: Maximum number of examples to return
    """
    import pandas as pd

    if path is None:
        path = Path.home() / "Documents/AttrHC/datasets/Natural_Questions"
    else:
        path = Path(path)

    # Map split to parquet file pattern
    if split == "train":
        pattern = "partial-train-*.parquet"
    elif split == "validation":
        pattern = "partial-validation-*.parquet"
    elif split == "test":
        pattern = "dev-validation-*.parquet"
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

            answer_data = row.get("annotations", {})
            if isinstance(answer_data, list) and len(answer_data) > 0:
                answer_data = answer_data[0]

            short_ans = answer_data.get("short_answers", [])
            long_ans = answer_data.get("long_answers", [])

            answers = []
            if short_ans and isinstance(short_ans, list):
                answers = [str(a) for a in short_ans if a]
            elif long_ans and isinstance(long_ans, dict):
                answers = [str(long_ans.get("text", ""))]
            else:
                all_text = answer_data.get("long_answer", {})
                if isinstance(all_text, dict):
                    answers = [all_text.get("text", "")]
                elif isinstance(answer_data, dict):
                    answers = [answer_data.get("short_answer", "")]

            yield QAExample(
                qid=str(row.get("id", n)),
                question=row.get("question_text", ""),
                answers=[a for a in answers if a],
                contexts=[],
                meta={
                    "document_url": row.get("document_url", ""),
                    "example_type": answer_data.get("example_type", "") if isinstance(answer_data, dict) else "",
                },
            )
            n += 1
