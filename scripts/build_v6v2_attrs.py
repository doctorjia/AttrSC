"""Stage 0: Run RuleBasedDecomposer on each warmup qid, save typed attrs.

Output: cache/crag_balanced_v2/warmup_attrs.jsonl
  Each line: {"qid": "...", "attrs": {"entity": [...], "time": [...], "numeric": [...], "geo": [...]}}
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, '/root/AttrSC')
from scripts.attr_verify import extract_attrs_from_query

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Stage 0: decompose warmup to typed attrs")
    p.add_argument("--warmup", default="cache/crag_warmup_gold.jsonl")
    p.add_argument("--out", default="cache/crag_balanced_v2/warmup_attrs.jsonl")
    p.add_argument("--limit", type=int, default=None,
                   help="Optional: process only first N warmup (for testing)")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with open(args.warmup) as fin, out_path.open("w") as fout:
        for line in fin:
            if not line.strip():
                continue
            if args.limit is not None and n >= args.limit:
                break
            d = json.loads(line)
            qid = d["qid"]
            q = d["question"]
            bag = extract_attrs_from_query(q)
            record = {
                "qid": qid,
                "attrs": {
                    "entity": bag.entity,
                    "time": bag.time,
                    "numeric": bag.numeric,
                    "geo": bag.geo,
                },
            }
            fout.write(json.dumps(record) + "\n")
            n += 1
            if n % 20 == 0:
                log.info("Stage 0: %d warmup decomposed", n)

    log.info("Stage 0 complete: %d warmup → %s", n, out_path)


if __name__ == "__main__":
    sys.exit(main())
