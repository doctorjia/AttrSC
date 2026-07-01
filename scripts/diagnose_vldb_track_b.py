"""Post-process Track-B streaming per-query results.

The Track-B runner already performs real generation, online write-back, and
time-ordered replay.  This script turns its per-query JSONL into reviewer-facing
diagnostics for final QA quality, error propagation proxies, stale-query audit,
and call/token cost without making new LLM calls.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


DYNAMIC_PAT = re.compile(
    r"\b("
    r"current|currently|latest|recent|recently|now|today|yesterday|tomorrow|"
    r"upcoming|next|last|most recent|this year|this season|live|as of"
    r")\b",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diagnose VLDB Track-B stream results")
    p.add_argument("--per-query", required=True, help="attrsc_adaptive_per_query.jsonl")
    p.add_argument("--out", required=True, help="Output JSON path")
    p.add_argument("--wrong-f1-threshold", type=float, default=0.5)
    p.add_argument("--propagation-window", type=int, default=25)
    p.add_argument("--sample-limit", type=int, default=50)
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def is_valid(row: dict[str, Any]) -> bool:
    return "error" not in row


def is_hit(row: dict[str, Any]) -> bool:
    return bool(row.get("hit", False))


def is_negative(row: dict[str, Any]) -> bool:
    return row.get("type") != "paraphrase"


def is_wrong_hit(row: dict[str, Any], *, f1_threshold: float) -> bool:
    return is_hit(row) and (is_negative(row) or float(row.get("f1", 0.0)) < f1_threshold)


def mean(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return round(sum(float(r.get(key, 0.0)) for r in rows) / len(rows), 6)


def sum_int(rows: list[dict[str, Any]], key: str) -> int:
    return int(sum(int(r.get(key, 0) or 0) for r in rows))


def summarize(rows: list[dict[str, Any]], *, wrong_f1_threshold: float) -> dict[str, Any]:
    valid = [r for r in rows if is_valid(r)]
    n = len(valid)
    hits = [r for r in valid if is_hit(r)]
    negatives = [r for r in valid if is_negative(r)]
    neg_hits = [r for r in negatives if is_hit(r)]
    wrong_hits = [r for r in valid if is_wrong_hit(r, f1_threshold=wrong_f1_threshold)]
    llm_calls = [r for r in valid if bool(r.get("llm_called", True))]
    return {
        "n": n,
        "em": mean(valid, "em"),
        "f1": mean(valid, "f1"),
        "hit_rate": round(len(hits) / max(n, 1), 6),
        "negative_accept_rate": round(len(neg_hits) / max(len(negatives), 1), 6),
        "wrong_return_probability": round(len(wrong_hits) / max(n, 1), 6),
        "wrong_cache_hits": len(wrong_hits),
        "llm_calls": len(llm_calls),
        "llm_call_rate": round(len(llm_calls) / max(n, 1), 6),
        "prompt_tokens": sum_int(valid, "prompt_tokens"),
        "completion_tokens": sum_int(valid, "completion_tokens"),
        "judge_prompt_tokens": sum_int(valid, "pre_gen_prompt_tokens"),
        "judge_completion_tokens": sum_int(valid, "pre_gen_completion_tokens"),
    }


def stream_buckets(rows: list[dict[str, Any]], *, wrong_f1_threshold: float) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    cuts = {
        "early_0_25": rows[: max(1, n // 4)],
        "middle_25_75": rows[n // 4: max(n // 4, 3 * n // 4)],
        "late_75_100": rows[3 * n // 4:],
    }
    return {
        name: summarize(bucket, wrong_f1_threshold=wrong_f1_threshold)
        for name, bucket in cuts.items()
    }


def stale_audit(rows: list[dict[str, Any]], *, wrong_f1_threshold: float, sample_limit: int) -> dict[str, Any]:
    dynamic_with_idx = [
        (i, r) for i, r in enumerate(rows)
        if is_valid(r) and DYNAMIC_PAT.search(str(r.get("query") or r.get("question") or ""))
    ]
    dynamic = [r for _, r in dynamic_with_idx]
    wrong = [r for r in dynamic if is_wrong_hit(r, f1_threshold=wrong_f1_threshold)]
    wrong_ids = {id(r) for r in wrong}
    samples = [
        {
            "idx": i,
            "qid": r.get("qid"),
            "type": r.get("type"),
            "query": r.get("query") or r.get("question"),
            "hit": r.get("hit"),
            "f1": r.get("f1"),
            "answer": r.get("answer"),
            "gold": r.get("gold"),
        }
        for i, r in dynamic_with_idx
        if id(r) in wrong_ids
    ]
    return {
        "keyword_pattern": DYNAMIC_PAT.pattern,
        "summary": summarize(dynamic, wrong_f1_threshold=wrong_f1_threshold),
        "wrong_dynamic_hit_samples": samples[:sample_limit],
    }


def propagation(rows: list[dict[str, Any]], *, wrong_f1_threshold: float, window: int) -> dict[str, Any]:
    valid_positions = [i for i, r in enumerate(rows) if is_valid(r)]
    valid_set = set(valid_positions)
    anchors = [
        i for i, r in enumerate(rows)
        if i in valid_set and is_wrong_hit(r, f1_threshold=wrong_f1_threshold)
    ]
    follow_rows: list[dict[str, Any]] = []
    windows = []
    for i in anchors:
        after = [r for r in rows[i + 1:i + 1 + window] if is_valid(r)]
        if not after:
            continue
        follow_rows.extend(after)
        windows.append({
            "anchor_idx": i,
            "anchor_qid": rows[i].get("qid"),
            "anchor_type": rows[i].get("type"),
            "anchor_f1": rows[i].get("f1"),
            "next_n": len(after),
            "next_summary": summarize(after, wrong_f1_threshold=wrong_f1_threshold),
        })
    return {
        "window": window,
        "n_wrong_hit_anchors": len(anchors),
        "pooled_next_window_summary": summarize(follow_rows, wrong_f1_threshold=wrong_f1_threshold),
        "windows": windows[:100],
    }


def wrong_hit_samples(
    rows: list[dict[str, Any]], *, wrong_f1_threshold: float, sample_limit: int
) -> list[dict[str, Any]]:
    out = []
    for i, row in enumerate(rows):
        if not is_valid(row) or not is_wrong_hit(row, f1_threshold=wrong_f1_threshold):
            continue
        out.append({
            "idx": i,
            "qid": row.get("qid"),
            "type": row.get("type"),
            "query": row.get("query") or row.get("question"),
            "hit_score": row.get("hit_score"),
            "tau": row.get("tau"),
            "f1": row.get("f1"),
            "answer": row.get("answer"),
            "gold": row.get("gold"),
        })
        if len(out) >= sample_limit:
            break
    return out


def main() -> None:
    args = parse_args()
    path = Path(args.per_query)
    rows = load_jsonl(path)
    out = {
        "_meta": {
            "per_query": str(path),
            "wrong_f1_threshold": args.wrong_f1_threshold,
            "propagation_window": args.propagation_window,
        },
        "overall": summarize(rows, wrong_f1_threshold=args.wrong_f1_threshold),
        "stream_buckets": stream_buckets(rows, wrong_f1_threshold=args.wrong_f1_threshold),
        "stale_dynamic_audit": stale_audit(
            rows,
            wrong_f1_threshold=args.wrong_f1_threshold,
            sample_limit=args.sample_limit,
        ),
        "error_propagation_proxy": propagation(
            rows,
            wrong_f1_threshold=args.wrong_f1_threshold,
            window=args.propagation_window,
        ),
        "wrong_cache_hit_samples": wrong_hit_samples(
            rows,
            wrong_f1_threshold=args.wrong_f1_threshold,
            sample_limit=args.sample_limit,
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
