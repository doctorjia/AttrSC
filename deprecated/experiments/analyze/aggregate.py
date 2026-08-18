"""Aggregate per-strategy / per-dataset summary jsons into a single CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results", help="root containing exp1/ exp2/ subdirs")
    p.add_argument("--out", default="results/all_summary.csv")
    args = p.parse_args()

    root = Path(args.root)
    rows: list[dict] = []
    for path in root.rglob("summary_*.json"):
        with open(path) as f:
            data = json.load(f)
        flat = {
            "experiment": path.parent.parent.name,
            "dataset": path.parent.name,
            "file": path.name,
        }
        for k, v in data.items():
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    flat[f"{k}.{k2}"] = v2
            else:
                flat[k] = v
        rows.append(flat)
    if not rows:
        print("no summary files found")
        return
    keys = sorted({k for r in rows for k in r.keys()})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
