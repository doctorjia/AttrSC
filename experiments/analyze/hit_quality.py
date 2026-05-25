"""Exp-V3: Post-hoc cache hit quality analysis.

Reads a per_query.jsonl produced by exp1_e2e.py (with --log-subgoal-types)
and emits three diagnostic tables:

  Table 1 – F1 by cache state
    cache_none | cache_partial | cache_all

  Table 2 – F1 by dominant sub-goal type (for cache hits only)
    entity | time | numeric | geo | semantic | raw | mixed

  Table 3 – Type-specific hit precision
    For each typed sub-goal type that appeared:
    fraction of cache hits where F1 ≥ median(cache_none F1)
    i.e. "typed hit beat the no-cache baseline"

Usage:
    python -m experiments.analyze.hit_quality \\
        --results results/verify/crag_typed/per_query.jsonl \\
        [--out results/verify/crag_typed/hit_quality.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dominant_type(subgoal_types: list[str]) -> str:
    if not subgoal_types:
        return "unknown"
    counts: dict[str, int] = defaultdict(int)
    for t in subgoal_types:
        counts[t] += 1
    top = max(counts, key=lambda k: counts[k])
    # mixed if two types tied at the top or there are ≥2 distinct types
    if len(counts) > 1 and list(counts.values()).count(counts[top]) > 1:
        return "mixed"
    if len(counts) > 1 and subgoal_types.count(top) < len(subgoal_types):
        return "mixed"
    return top


def mean(vals: list[float]) -> float:
    return statistics.mean(vals) if vals else float("nan")


def analyse(rows: list[dict]) -> dict:
    by_state: dict[str, list[float]] = defaultdict(list)
    by_type: dict[str, list[float]] = defaultdict(list)
    hit_precision: dict[str, dict[str, int]] = defaultdict(lambda: {"beats": 0, "total": 0})

    for r in rows:
        f1 = r.get("f1", 0.0)
        state = r.get("state", "cache_none")
        by_state[state].append(f1)

    none_f1s = by_state.get("cache_none", [0.0])
    none_median = statistics.median(none_f1s) if none_f1s else 0.0

    has_type_info = any("subgoal_types" in r for r in rows)

    for r in rows:
        f1 = r.get("f1", 0.0)
        state = r.get("state", "cache_none")
        types = r.get("subgoal_types", [])

        if types:
            dom = dominant_type(types)
            by_type[dom].append(f1)

            if state in ("cache_all", "cache_partial"):
                for t in set(types):
                    hit_precision[t]["total"] += 1
                    if f1 >= none_median:
                        hit_precision[t]["beats"] += 1

    # Table 1
    table1 = {
        state: {
            "n": len(vals),
            "f1_mean": round(mean(vals), 4),
            "f1_median": round(statistics.median(vals) if vals else float("nan"), 4),
        }
        for state, vals in by_state.items()
    }

    # Table 2
    table2 = {
        dom: {
            "n": len(vals),
            "f1_mean": round(mean(vals), 4),
            "f1_median": round(statistics.median(vals) if vals else float("nan"), 4),
        }
        for dom, vals in sorted(by_type.items())
    }

    # Table 3
    table3 = {
        t: {
            "hits": d["total"],
            "beats_baseline_n": d["beats"],
            "precision": round(d["beats"] / d["total"], 4) if d["total"] else float("nan"),
        }
        for t, d in sorted(hit_precision.items())
    }

    return {
        "none_median_f1": round(none_median, 4),
        "has_subgoal_type_info": has_type_info,
        "table1_f1_by_state": table1,
        "table2_f1_by_dominant_type": table2,
        "table3_hit_precision_by_type": table3,
    }


def print_report(result: dict) -> None:
    print(f"\nBaseline (cache_none) median F1: {result['none_median_f1']:.4f}")
    print(f"Sub-goal type info available: {result['has_subgoal_type_info']}")

    print("\n=== Table 1: F1 by Cache State ===")
    for state, stats in sorted(result["table1_f1_by_state"].items()):
        print(f"  {state:<16} n={stats['n']:>4}  mean={stats['f1_mean']:.4f}  median={stats['f1_median']:.4f}")

    if result["table2_f1_by_dominant_type"]:
        print("\n=== Table 2: F1 by Dominant Sub-goal Type (all rows with type info) ===")
        for dom, stats in result["table2_f1_by_dominant_type"].items():
            print(f"  {dom:<12} n={stats['n']:>4}  mean={stats['f1_mean']:.4f}  median={stats['f1_median']:.4f}")

    if result["table3_hit_precision_by_type"]:
        print(f"\n=== Table 3: Hit Precision by Type (fraction of hits with F1 ≥ {result['none_median_f1']:.4f}) ===")
        for t, stats in result["table3_hit_precision_by_type"].items():
            print(
                f"  {t:<12} hits={stats['hits']:>4}  "
                f"beats_baseline={stats['beats_baseline_n']:>4}  "
                f"precision={stats['precision']:.4f}"
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="Path to per_query.jsonl from exp1_e2e.py")
    p.add_argument("--out", default=None, help="Optional path to write JSON report")
    args = p.parse_args()

    rows = load_rows(Path(args.results))
    if not rows:
        print("No rows found in", args.results)
        return

    print(f"Loaded {len(rows)} rows from {args.results}")
    result = analyse(rows)
    print_report(result)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        print(f"\nReport written to {args.out}")


if __name__ == "__main__":
    main()
