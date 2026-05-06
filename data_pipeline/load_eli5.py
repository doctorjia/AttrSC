"""ELI5 loader (local parquet from vincentmin/eli5_rlhf_explainlikeim5).

ELI5 records have:
    question (dict with title, selftext), answers (list of dicts with text, score)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .common import QAExample


def load_eli5(
    path: str | None = None, split: str = "train", limit: int | None = None
) -> Iterator[QAExample]:
    """Load ELI5 from local parquet files.

    Args:
        path: Local datasets directory (default: ~/Documents/AttrHC/datasets/ELI5)
        split: One of "train", "test"
        limit: Maximum number of examples to return
    """
    import pandas as pd

    if path is None:
        path = Path.home() / "Documents/AttrHC/datasets/ELI5"
    else:
        path = Path(path)

    if split == "train":
        parquet_files = sorted(path.glob("train-*.parquet"))
    elif split == "test":
        parquet_files = sorted(path.glob("test*.parquet"))
    else:
        raise ValueError(f"Unknown split: {split}")

    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {path} for split={split}")

    n = 0
    for pf in parquet_files:
        df = pd.read_parquet(pf)
        for _, row in df.iterrows():
            if limit is not None and n >= limit:
                return

            question_data = row.get("question", {})
            if isinstance(question_data, dict):
                q_title = question_data.get("title", "")
                q_selftext = question_data.get("selftext", "")
                question_text = f"{q_title}: {q_selftext}" if q_selftext else q_title
            else:
                question_text = str(question_data)

            answers_data = row.get("answers", [])
            if isinstance(answers_data, list) and len(answers_data) > 0:
                # Get the highest scored answer
                best_answer = max(answers_data, key=lambda x: x.get("score", 0) if isinstance(x, dict) else 0)
                if isinstance(best_answer, dict):
                    answer_texts = [best_answer.get("text", "")]
                else:
                    answer_texts = [str(best_answer)]
            else:
                answer_texts = []

            # Collect all answers for context
            all_answer_texts = []
            if isinstance(answers_data, list):
                for a in answers_data:
                    if isinstance(a, dict):
                        all_answer_texts.append(a.get("text", ""))
                    else:
                        all_answer_texts.append(str(a))

            yield QAExample(
                qid=str(row.get("id", n)),
                question=question_text,
                answers=answer_texts,
                contexts=all_answer_texts,
                meta={
                    "title": q_title if isinstance(question_data, dict) else "",
                    "score": best_answer.get("score", 0) if isinstance(best_answer, dict) else 0,
                },
            )
            n += 1
