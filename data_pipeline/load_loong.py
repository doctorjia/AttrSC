"""Loong long-context QA loader (local JSONL from GitHub MozerWang/Loong).

Loong is a long-context evaluation benchmark requiring local markdown documents.
Dataset is available at: https://github.com/MozerWang/Loong
"""

from __future__ import annotations

import json as _json
from pathlib import Path
from typing import Iterator

from .common import QAExample


def load_loong(split: str = "test", limit: int | None = None, path: str | None = None) -> Iterator[QAExample]:
    """Load Loong from local JSONL file.

    Args:
        split: Ignored (split is determined by the JSONL file)
        limit: Maximum number of examples to return
        path: Local path to loong.jsonl (or directory containing it).
              If not provided, attempts to find it in common locations.
    """
    # Try to find the JSONL file
    if path is None:
        # Common locations to check
        candidates = [
            Path.home() / "datasets/Loong/data/loong.jsonl",
            Path.home() / "Documents/AttrHC/datasets/Loong/data/loong.jsonl",
            Path.home() / "Downloads/Loong/data/loong.jsonl",
            Path("data/loong.jsonl"),
            Path.home() / "AttrHC/datasets/Loong/data/loong.jsonl",
        ]
        for candidate in candidates:
            if candidate.exists():
                path = str(candidate)
                break

    if path is None or not Path(path).exists():
        raise RuntimeError(
            f"Loong: local JSONL file not found. "
            f"Please download from https://github.com/MozerWang/Loong and provide path."
        )

    p = Path(path)
    if p.is_dir():
        p = p / "data" / "loong.jsonl"

    n = 0
    with open(p) as f:
        for line in f:
            if limit is not None and n >= limit:
                break
            row = _json.loads(line)
            # Loong has complex nested structure - flatten for QAExample
            question = row.get("question") or row.get("query") or ""
            ans = row.get("answer") or {}
            # Answer can be a dict with Reference/Citation or a string
            if isinstance(ans, dict):
                answers = []
                if "Reference" in ans:
                    answers.extend(a for a in ans["Reference"] if a)
                if "Citation" in ans:
                    answers.extend(a for a in ans["Citation"] if a)
            elif isinstance(ans, str):
                answers = [ans]
            else:
                answers = [str(a) for a in (ans if isinstance(ans, list) else [ans])]

            yield QAExample(
                qid=str(row.get("id", n)),
                question=question,
                answers=[str(a) for a in answers if a],
                contexts=[],  # Loong requires local .md files which we can't access here
                meta={
                    "level": row.get("level", ""),
                    "type": row.get("type", ""),
                    "length": row.get("length", 0),
                    "language": row.get("language", ""),
                    "instruction": row.get("instruction", "")[:500] if row.get("instruction") else "",
                },
            )
            n += 1
