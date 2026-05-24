"""Analyze constraint type distribution across Loong benchmark queries.

Produces Table 1 for the CARA paper: constraint type × level/domain matrix.

Usage
-----
python -m experiments.exp_constraint_analysis \
    --loong-jsonl ~/Loong/data/loong.jsonl \
    --out results/constraint_analysis.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


# ── Constants ─────────────────────────────────────────────────────────────────

CONSTRAINT_TYPES = ["LOOKUP", "MAX/MIN", "RANK", "THRESHOLD", "PARTITION", "CATEGORICAL", "CHAIN/NONE"]
LEVELS  = [1, 2, 3, 4]
DOMAINS = ["financial", "legal", "paper"]


# ── Constraint classifier ─────────────────────────────────────────────────────

_MAX_MIN     = re.compile(r"(最高|最低|最大|最小|highest|lowest|maximum|minimum)", re.I)
_RANK        = re.compile(r"(排序|递增|递减|排名|ascending|descending|order by)", re.I)
_THRESHOLD   = re.compile(r"(以上|以下|超过|大于|小于|above|below|more than|less than|>=|<=)", re.I)
_PARTITION   = re.compile(r"(分组|分类.*组|categorize|group\s+by|classify.*into)", re.I)
_CATEGORICAL = re.compile(
    r"(按照.*案由.*分类|按案由|case type|classify.*by.*type|classify.*by.*categor)", re.I
)
_LOOKUP      = re.compile(
    r"(是多少|是什么|what is the|what are the|请回答.*是|please (state|give|provide))", re.I
)


def classify_query(q: str) -> str:
    if _CATEGORICAL.search(q):  # check before THRESHOLD (both may match legal queries)
        return "CATEGORICAL"
    if _PARTITION.search(q):
        return "PARTITION"
    if _MAX_MIN.search(q):
        return "MAX/MIN"
    if _RANK.search(q):
        return "RANK"
    if _THRESHOLD.search(q):
        return "THRESHOLD"
    if _LOOKUP.search(q):
        return "LOOKUP"
    return "CHAIN/NONE"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loong-jsonl", default="/root/Loong/data/loong.jsonl")
    parser.add_argument("--out", default="results/constraint_analysis.json")
    args = parser.parse_args()

    jsonl_path = Path(args.loong_jsonl)
    if not jsonl_path.exists():
        print(f"Error: input file not found: {jsonl_path}")
        return

    with open(jsonl_path) as f:
        records = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    # Per cell: {(level, domain): Counter}
    cells: dict[tuple, Counter] = {}
    for rec in records:
        lv = rec.get("level")
        dom = rec.get("type")
        q = rec.get("question", "")
        key = (lv, dom)
        cells.setdefault(key, Counter())
        cells[key][classify_query(q)] += 1

    # Print table
    header = f"{'L/Domain':<18}" + "".join(f"{ct:>14}" for ct in CONSTRAINT_TYPES)
    print(header)
    print("-" * (18 + 14 * len(CONSTRAINT_TYPES)))

    rows = []
    for lv in LEVELS:
        for dom in DOMAINS:
            key = (lv, dom)
            if key not in cells:
                continue
            cnt = cells[key]
            total = sum(cnt.values())
            constrained = total - cnt.get("CHAIN/NONE", 0)
            row = {"level": lv, "domain": dom, "total": total, "constrained": constrained,
                   "constrained_pct": round(100 * constrained / max(1, total), 1)}
            for ct in CONSTRAINT_TYPES:
                row[ct] = cnt.get(ct, 0)
            rows.append(row)
            cells_str = "".join(
                f"{cnt.get(ct, 0):>14}" for ct in CONSTRAINT_TYPES
            )
            print(f"L{lv}-{dom:<14}{cells_str}")

    # Overall totals derived from already-classified rows (avoids re-calling classify_query)
    total_constrained = sum(r["constrained"] for r in rows)
    total_all = sum(r["total"] for r in rows)
    print("-" * (18 + 14 * len(CONSTRAINT_TYPES)))
    print(f"{'TOTAL':<18}  n={total_all}, constrained={total_constrained} ({100*total_constrained/total_all:.1f}%)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
