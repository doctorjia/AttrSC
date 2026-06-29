#!/usr/bin/env python3
"""Build mixed-order VLDB test streams for P2 order robustness."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def _read_stratum(path: Path, type_label: str) -> list[dict]:
    rows: list[dict] = []
    with path.open() as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            q = d.get("question") or d.get("q") or ""
            a = d.get("answer") or d.get("a") or ""
            if not q:
                continue
            out = {
                "qid": d.get("qid", f"{type_label}_{i}"),
                "question": q,
                "answer": a,
                "answers": d.get("answers") or ([a] if a else []),
                "type": type_label,
                "src_qid": d.get("src_qid") or d.get("original_qid") or "",
                "cosine": d.get("cosine") or d.get("cos_to_src") or d.get("cos_to_doc") or 0.0,
            }
            meta = dict(d.get("meta") or {})
            if meta:
                out["meta"] = meta
            rows.append(out)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="cache/crag_repeat_v2")
    ap.add_argument("--out-dir", default="cache/crag_repeat_v2/p2_orders")
    ap.add_argument("--seeds", default="101,202")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    rows = []
    rows += _read_stratum(data_dir / "test" / "test_paraphrase.jsonl", "paraphrase")
    rows += _read_stratum(data_dir / "test" / "test_hn.jsonl", "hard_neg")
    rows += _read_stratum(data_dir / "test" / "test_novel.jsonl", "novel")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed_text in args.seeds.split(","):
        seed = int(seed_text.strip())
        shuffled = list(rows)
        random.Random(seed).shuffle(shuffled)
        out_path = out_dir / f"test_order_seed{seed}.jsonl"
        with out_path.open("w") as f:
            for i, row in enumerate(shuffled):
                row = dict(row)
                row["order_index"] = i
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {out_path} rows={len(shuffled)}")


if __name__ == "__main__":
    main()
