"""Lookup latency replay for synthetic SCALE1 cache states."""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from pathlib import Path

from attrhc.cache import AttrSC
from attrhc.cache.attrhc import LookupState
from attrhc.cache.tier2_lookup_v5 import lookup_tier2_v5
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.utils import ensure_dir

log = logging.getLogger("vldb_scale_lookup")


def read_queries(data_dir: Path, limit: int | None) -> list[str]:
    queries: list[str] = []
    for rel in ["test/test_paraphrase.jsonl", "test/test_hn.jsonl", "test/test_novel.jsonl"]:
        with (data_dir / rel).open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                q = row.get("question") or row.get("q") or ""
                if q:
                    queries.append(str(q))
                if limit is not None and len(queries) >= limit:
                    return queries
    return queries


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((len(xs) - 1) * q))))
    return xs[idx]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Replay lookup latency over a scale cache state")
    p.add_argument("--data-dir", default="cache/crag_repeat_v2")
    p.add_argument("--warmup-state", required=True)
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--out", required=True)
    p.add_argument("--enabled-checks", default="C1.1,C1.2,C1.3,C1.4,C1.6")
    args = p.parse_args()

    out_dir = Path(args.out)
    ensure_dir(out_dir)
    cache = AttrSC.load_state(args.warmup_state)
    queries = read_queries(Path(args.data_dir), args.limit)
    encoder = TextEncoder(model_name=args.text_model, batch_size=32, normalize=True)
    decomposer = RuleBasedDecomposer()
    checks = {x.strip() for x in args.enabled_checks.split(",") if x.strip()} if args.enabled_checks != "all" else None

    latencies: list[float] = []
    hits = 0
    rows = []
    for i, q in enumerate(queries):
        decomp = decomposer(q)
        q_emb = encoder.encode([q])[0]
        t0 = time.perf_counter()
        res = lookup_tier2_v5(
            cache,
            list(decomp.sub_goals),
            q_emb,
            q,
            test_content_tokens=set(decomp.content_tokens),
            enabled_checks=checks,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(ms)
        hit = res.state == LookupState.ALL
        hits += int(hit)
        rows.append({"idx": i, "query": q, "hit": hit, "latency_ms": round(ms, 3), "score": res.cos})
        if (i + 1) % 100 == 0:
            log.info("replayed %d/%d", i + 1, len(queries))

    summary = {
        "warmup_state": args.warmup_state,
        "cache_entries": len(cache.entries),
        "n_queries": len(queries),
        "hit_rate": hits / max(len(queries), 1),
        "latency_ms": {
            "mean": statistics.mean(latencies) if latencies else 0.0,
            "p50": pct(latencies, 0.50),
            "p95": pct(latencies, 0.95),
            "p99": pct(latencies, 0.99),
            "max": max(latencies) if latencies else 0.0,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "per_query.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
