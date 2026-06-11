"""EXP-N-Struct: StructuralSubGoal Op detection distribution analysis.

Runs detect_query_op() on the CRAG balanced test set and reports
the distribution of LOOKUP / RANKING / COMPARISON / AGGREGATION
classes across all four strata.

No human labels — reports the automatic classification distribution only,
which is useful for estimating how many queries would be affected by A14.

Usage:
    python -m experiments.exp_struct_coverage
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from attrhc.decompose.rule_based import detect_query_op

STRATA = [
    ("paraphrase",  "cache/crag_balanced_v2/test/test_paraphrase.jsonl", "q"),
    ("hard_neg",    "cache/crag_balanced_v2/test/test_hn.jsonl",         "q"),
    ("novel",       "cache/crag_balanced/test_novel.jsonl",              "question"),
    ("high_cos_hn", "cache/crag_balanced/v7_test.jsonl",                 "question"),
    ("warmup",      "cache/crag_balanced/warmup.jsonl",                  "question"),
]

CATS = ["lookup", "ranking", "comparison", "aggregation"]


def analyze_stratum(label: str, path: str, qfield: str) -> dict:
    p = Path(path)
    if not p.exists():
        # Try alternate novel path
        alt = path.replace("test_novel.jsonl", "../crag_balanced_v2/test/test_novel.jsonl")
        p = Path(alt)
        if not p.exists():
            print(f"  [{label}] SKIP (not found: {path})")
            return {}
    queries = []
    with open(p) as f:
        for line in f:
            ex = json.loads(line)
            q = ex.get(qfield) or ex.get("q") or ex.get("question", "")
            if q:
                queries.append(q)
    counts = Counter(detect_query_op(q) for q in queries)
    total = len(queries)
    print(f"  [{label:12s}] n={total:4d}  "
          + "  ".join(f"{c}={counts.get(c,0):4d} ({counts.get(c,0)/total*100:5.1f}%)" for c in CATS))
    return {"n": total, "counts": dict(counts)}


def main():
    print("=== EXP-N-Struct: Op Detection Distribution ===\n")

    all_results = {}
    for label, path, qfield in STRATA:
        r = analyze_stratum(label, path, qfield)
        if r:
            all_results[label] = r

    # Aggregate across all test strata (excluding warmup)
    print("\n── Aggregate (test strata only) ──")
    total_n = 0
    agg = Counter()
    for label, r in all_results.items():
        if label == "warmup":
            continue
        total_n += r["n"]
        agg.update(r["counts"])
    if total_n:
        print(f"  Total n={total_n}")
        for c in CATS:
            cnt = agg.get(c, 0)
            print(f"    {c:12s}: {cnt:4d}  ({cnt/total_n*100:5.1f}%)")

    # Summary: how many non-LOOKUP queries exist (would be affected by A14)
    non_lookup = total_n - agg.get("lookup", 0)
    print(f"\n  Non-LOOKUP queries: {non_lookup} ({non_lookup/total_n*100:.1f}%) — these can be affected by C1.6 gate")

    return all_results


if __name__ == "__main__":
    main()
