"""CRAG loader (Meta CRAG benchmark).

CRAG data is downloaded from https://github.com/facebookresearch/CRAG/
The data file is bz2-compressed JSONL.
"""

from __future__ import annotations

import bz2
import json
from pathlib import Path
from typing import Iterator

from .common import QAExample


def load_crag(
    path: str | None = None, split: str = "test", limit: int | None = None
) -> Iterator[QAExample]:
    """Load CRAG dataset.

    Args:
        path: Local path to crag JSONL or bz2 file, or directory containing it.
              If not provided, searches common locations.
        split: Ignored (the CRAG file contains both dev/test)
        limit: Maximum number of examples to return
    """
    # Try to find the CRAG data file
    if path is None:
        candidates = [
            Path.home() / "datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2",
            Path.home() / "datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl",
            Path.home() / "Documents/AttrHC/datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2",
            Path("data/crag_task_1_and_2_dev_v4.jsonl.bz2"),
        ]
        for candidate in candidates:
            if candidate.exists():
                path = str(candidate)
                break

    if path is None or not Path(path).exists():
        raise RuntimeError(
            f"CRAG: local data file not found. "
            f"Please download from https://github.com/facebookresearch/CRAG/ "
            f"and place in ~/datasets/CRAG/data/"
        )

    p = Path(path)
    if p.is_dir():
        p = p / "crag_task_1_and_2_dev_v4.jsonl.bz2"

    # Handle bz2 compression
    if str(p).endswith(".bz2"):
        opener = lambda: bz2.open(p, "rt", encoding="utf-8")
    else:
        opener = lambda: open(p, encoding="utf-8")

    n = 0
    with opener() as f:
        for line in f:
            if limit is not None and n >= limit:
                break
            row = json.loads(line)
            # Extract search_results as contexts
            search_results = row.get("search_results", [])
            contexts = []
            if search_results:
                for r in search_results:
                    snippet = r.get("page_snippet", "")
                    title = r.get("page_name", "")
                    contexts.append(f"{title}: {snippet}" if title else snippet)

            yield QAExample(
                qid=str(row.get("interaction_id", n)),
                question=row.get("query", ""),
                answers=[row.get("answer") or ""],
                contexts=contexts,
                meta={
                    k: row[k]
                    for k in ("domain", "question_type", "static_or_dynamic", "split")
                    if k in row
                },
            )
            n += 1
