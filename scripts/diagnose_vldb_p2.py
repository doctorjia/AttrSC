#!/usr/bin/env python3
"""Offline diagnostics for VLDB AttrSC/baseline per-query outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


CURRENT_PATTERNS = (
    "current", "currently", "latest", "most recent", "recent", "upcoming",
    "next ", "last game", "last match", "standing", "standings", "today",
    "now", "2024", "2025", "2026",
)


def _load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _ehr(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    para_hits = sum(1 for r in rows if r.get("type") == "paraphrase" and r.get("hit"))
    nonpara_hits = sum(1 for r in rows if r.get("type") != "paraphrase" and r.get("hit"))
    return (para_hits - nonpara_hits) / len(rows)


def _summarize(rows: list[dict]) -> dict:
    n = len(rows)
    hits = [r for r in rows if r.get("hit")]
    para = [r for r in rows if r.get("type") == "paraphrase"]
    fps = [r for r in hits if float(r.get("f1", 0.0)) < 0.5]
    nonpara_hits = [r for r in hits if r.get("type") != "paraphrase"]
    return {
        "n": n,
        "ehr": _ehr(rows),
        "hit_rate": len(hits) / n if n else 0.0,
        "paraphrase_hit_rate": sum(1 for r in para if r.get("hit")) / len(para) if para else 0.0,
        "false_positive_rate": len(fps) / len(hits) if hits else 0.0,
        "nonparaphrase_hit_rate_among_hits": len(nonpara_hits) / len(hits) if hits else 0.0,
        "mean_f1": sum(float(r.get("f1", 0.0)) for r in rows) / n if n else 0.0,
        "llm_calls": sum(1 for r in rows if r.get("llm_called")),
    }


def _bucket(index: int, total: int) -> str:
    frac = index / max(total, 1)
    if frac < 0.25:
        return "early_25"
    if frac < 0.75:
        return "middle_50"
    return "late_25"


def _is_dynamic_current(query: str) -> bool:
    q = query.lower()
    return any(p in q for p in CURRENT_PATTERNS)


def diagnose_file(path: Path, sample_limit: int) -> dict:
    rows = _load_rows(path)
    by_type = {k: _summarize(v) for k, v in _group(rows, "type").items()}
    by_stream = {k: _summarize(v) for k, v in _group_by_bucket(rows).items()}
    dynamic_rows = [r for r in rows if _is_dynamic_current(r.get("query", ""))]
    non_dynamic_rows = [r for r in rows if not _is_dynamic_current(r.get("query", ""))]

    miss_para = [r for r in rows if r.get("type") == "paraphrase" and not r.get("hit")]
    fp_rows = [r for r in rows if r.get("hit") and float(r.get("f1", 0.0)) < 0.5]
    miss_reasons = Counter()
    for r in miss_para:
        if r.get("hit_score") in (None, 0, 0.0):
            miss_reasons["no_or_zero_candidate"] += 1
        elif r.get("tau") is not None and float(r.get("hit_score") or 0.0) < float(r.get("tau") or 0.0):
            miss_reasons["score_below_tau"] += 1
        else:
            miss_reasons["other_or_gate_reject"] += 1

    return {
        "file": str(path),
        "overall": _summarize(rows),
        "by_type": by_type,
        "by_stream_bucket": by_stream,
        "dynamic_current": {
            "matched_queries": len(dynamic_rows),
            "summary": _summarize(dynamic_rows),
            "non_dynamic_summary": _summarize(non_dynamic_rows),
        },
        "missed_paraphrase_reasons": dict(miss_reasons),
        "false_positive_samples": _samples(fp_rows, sample_limit),
        "missed_paraphrase_samples": _samples(miss_para, sample_limit),
    }


def _group(rows: list[dict], key: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        grouped[str(r.get(key, "?"))].append(r)
    return grouped


def _group_by_bucket(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    total = len(rows)
    for i, r in enumerate(rows):
        grouped[_bucket(i, total)].append(r)
    return grouped


def _samples(rows: list[dict], limit: int) -> list[dict]:
    out = []
    for r in rows[:limit]:
        out.append({
            "qid": r.get("qid"),
            "type": r.get("type"),
            "query": r.get("query"),
            "gold": r.get("gold"),
            "answer": r.get("answer"),
            "hit_score": r.get("hit_score"),
            "tau": r.get("tau"),
            "f1": r.get("f1"),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="results/vldb_ablation/p2_diagnostics/summary.json")
    ap.add_argument("--sample-limit", type=int, default=20)
    args = ap.parse_args()

    report = {
        "inputs": args.inputs,
        "reports": [diagnose_file(Path(p), args.sample_limit) for p in args.inputs],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
