"""CRAG loader — local .jsonl.bz2 (preferred) or plain .jsonl."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from attrhc.utils.io import read_jsonl
from .common import QAExample

_TEXT_LIMIT = 5000  # chars per page_result


def load_crag(
    path: str | None = None,
    split: str | None = None,
    limit: int | None = None,
    question_types: list[str] | None = None,
    domains: list[str] | None = None,
) -> Iterator[QAExample]:
    """Yield QAExample from a local CRAG .jsonl[.bz2] file.

    Args:
        path: Path to local .jsonl or .jsonl.bz2 file.
        split: Official CRAG split filter — "0" or "1". None means all rows.
        limit: Maximum number of examples to yield.
        question_types: Whitelist of question_type values, e.g. ["simple", "simple_w_condition"].
        domains: Whitelist of domain values, e.g. ["finance", "sports"].

    Each context string is page_result truncated to _TEXT_LIMIT (5000) chars.
    Meta contains: domain, question_type, static_or_dynamic, split, query_time.
    """
    if not path:
        raise ValueError("CRAG requires a local file path")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CRAG file not found: {p}")

    n = 0
    for row in read_jsonl(p):
        if limit is not None and n >= limit:
            break
        if split is not None and str(row.get("split", "")) != str(split):
            continue
        if question_types is not None and row.get("question_type") not in question_types:
            continue
        if domains is not None and row.get("domain") not in domains:
            continue

        contexts: list[str] = []
        for sr in (row.get("search_results") or []):
            text = (sr.get("page_result") or sr.get("page_snippet") or "")[:_TEXT_LIMIT]
            if text.strip():
                contexts.append(text)

        yield QAExample(
            qid=str(row.get("interaction_id", n)),
            question=row.get("query") or row.get("question") or "",
            answers=[row.get("answer") or ""],
            contexts=contexts,
            meta={k: row[k] for k in (
                "domain", "question_type", "static_or_dynamic", "split", "query_time"
            ) if k in row},
        )
        n += 1
