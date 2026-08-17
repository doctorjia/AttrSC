"""Build the public-demo data subset from CRAG Repeat v2.

Picks 5 source qids (one per domain: movie, finance, music, sports, open)
plus their calibration_paras, calibration_hn, test_paraphrase, and
test_hn entries, and writes them to ``examples/data/``.

This produces a tiny, fully self-contained demo dataset (<200 KB total)
so the public-repo branch can run the toy examples without the full
large legacy retrieval artifact or 620-qid warmup.

Output:
    examples/data/demo_warmup.jsonl           # 5 source qids (1 per domain)
    examples/data/demo_calibration_paras.jsonl  # ~5 paras
    examples/data/demo_calibration_hn.jsonl     # ~5 hn
    examples/data/demo_test_paraphrase.jsonl    # ~5 paras (test)
    examples/data/demo_test_hn.jsonl            # ~5 hn (test)

Usage:
    python examples/build_demo_data.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "cache" / "crag_repeat_v2"
DST = ROOT / "examples" / "data"
DST.mkdir(parents=True, exist_ok=True)

# Pick one source qid per domain so the demo spans all five CRAG domains.
DOMAINS = ["movie", "finance", "music", "sports", "open"]
PER_DOMAIN = 1  # 1 source qid per domain → 5 source qids total
PER_QID_PARAS = 1
PER_QID_HN = 1


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def pick_one_per_domain(rows: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for r in rows:
        d = r.get("meta", {}).get("domain") or r.get("domain")
        if d in DOMAINS and d not in seen:
            seen[d] = r
        if len(seen) == len(DOMAINS):
            break
    # Stable order: movie → finance → music → sports → open
    return [seen[d] for d in DOMAINS if d in seen]


def filter_by_src(rows: list[dict], src_qids: set[str], n: int) -> list[dict]:
    out, per_qid = [], {}
    for r in rows:
        if r.get("src_qid") in src_qids:
            per_qid.setdefault(r["src_qid"], []).append(r)
    for qid in sorted(per_qid):
        random.seed(hash(qid) & 0x7FFFFFFF)
        random.shuffle(per_qid[qid])
        out.extend(per_qid[qid][:n])
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows):>4d} rows → {path.relative_to(ROOT)}")


def main() -> None:
    print(f"Source: {SRC.relative_to(ROOT)}")
    print(f"Output: {DST.relative_to(ROOT)}")
    print()

    warmup = load_jsonl(SRC / "warmup_620.jsonl")
    src = pick_one_per_domain(warmup)
    src_qids = {r["qid"] for r in src}
    print(f"Selected {len(src)} source qids: {sorted(src_qids)}")
    write_jsonl(DST / "demo_warmup.jsonl", src)

    paras = load_jsonl(SRC / "warmup" / "calibration_paras.jsonl")
    write_jsonl(DST / "demo_calibration_paras.jsonl",
                filter_by_src(paras, src_qids, PER_QID_PARAS))

    hn = load_jsonl(SRC / "warmup" / "calibration_hn.jsonl")
    write_jsonl(DST / "demo_calibration_hn.jsonl",
                filter_by_src(hn, src_qids, PER_QID_HN))

    test_paras = load_jsonl(SRC / "test" / "test_paraphrase.jsonl")
    write_jsonl(DST / "demo_test_paraphrase.jsonl",
                filter_by_src(test_paras, src_qids, PER_QID_PARAS))

    test_hn = load_jsonl(SRC / "test" / "test_hn.jsonl")
    write_jsonl(DST / "demo_test_hn.jsonl",
                filter_by_src(test_hn, src_qids, PER_QID_HN))

    print()
    total = sum(p.stat().st_size for p in DST.glob("demo_*.jsonl"))
    print(f"Total demo data size: {total / 1024:.1f} KB")


if __name__ == "__main__":
    main()
