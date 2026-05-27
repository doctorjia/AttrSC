# experiments/exp_motive_capacity.py
"""Motivation Experiment: Semantic cache capacity & threshold tradeoff (Claim 2).

Demonstrates that GPTCache-style semantic caching faces a hard accuracy-efficiency
tradeoff: high hit rate requires either large capacity (expensive) or low threshold
(which causes false positives that degrade answer accuracy).

Protocol (oracle LLM):
  - Warmup: insert first --warmup examples with gold answers
  - Test:   for each test query, serve cached answer on hit; else serve gold (oracle)
  - F1 measured against gold → accuracy drop comes only from cache false positives

Two sweep modes:
  --mode capacity   Fix threshold=0.85, sweep capacity ∈ [50,100,200,500,1000,2000]
                    Shows: small cache → low hit rate (inefficient)
  --mode threshold  Fix capacity=2000,  sweep threshold ∈ [0.60,0.70,0.75,0.80,0.85,0.90,0.95]
                    Shows: lowering threshold raises hit rate but kills accuracy

Usage:
    # Capacity sweep on HotpotQA:
    python -m experiments.exp_motive_capacity \\
        --dataset hotpotqa --limit 1000 --warmup 300 \\
        --mode capacity --out results/motive_capacity

    # Threshold sweep on HotpotQA:
    python -m experiments.exp_motive_capacity \\
        --dataset hotpotqa --limit 1000 --warmup 300 \\
        --mode threshold --out results/motive_threshold

    # Both datasets:
    for ds in hotpotqa popqa; do
      python -m experiments.exp_motive_capacity \\
        --dataset $ds --limit 1000 --warmup 300 \\
        --mode capacity --out results/motive_capacity_$ds
    done
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from statistics import mean

from attrhc.metrics import f1_score
from attrhc.utils import ensure_dir, set_seed
from data_pipeline.common import build_loader, take

from experiments.gptcache_wrapper import GPTCacheWrapper

log = logging.getLogger("exp_motive_capacity")

# ── Sweep configs ─────────────────────────────────────────────────────────────

CAPACITY_SWEEP = [50, 100, 200, 500, 1000, 2000]
THRESHOLD_SWEEP = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
FIXED_THRESHOLD = 0.85
FIXED_CAPACITY = 2000


# ── Core evaluation ───────────────────────────────────────────────────────────

def _eval_one(
    cache: GPTCacheWrapper,
    warmup_examples: list,
    test_examples: list,
) -> dict:
    """Warmup cache, then evaluate oracle protocol on test set.

    Returns dict with hit_rate, f1_on_hits, f1_overall, n_hits, n_misses, n_test.
    """
    cache.reset()
    for ex in warmup_examples:
        cache.insert(ex.question, ex.answers[0])

    f1_all: list[float] = []
    f1_hits: list[float] = []

    for ex in test_examples:
        gold = ex.answers  # list[str], for multi-answer datasets like PopQA
        result = cache.lookup(ex.question)
        if result is not None:
            returned, _score = result
            f = f1_score(returned, gold)
            f1_hits.append(f)
        else:
            returned = ex.answers[0]  # oracle: perfect LLM
            f = f1_score(returned, gold)
            cache.insert(ex.question, returned)  # online: write back on miss
        f1_all.append(f)

    return {
        "hit_rate": round(cache.hit_rate, 4),
        "f1_on_hits": round(mean(f1_hits), 4) if f1_hits else 0.0,
        "f1_overall": round(mean(f1_all), 4) if f1_all else 0.0,
        "n_hits": cache.hits,
        "n_misses": cache.misses,
        "n_test": len(test_examples),
    }


def run_sweep(
    dataset: str,
    limit: int,
    warmup: int,
    mode: str,
    seed: int = 42,
) -> list[dict]:
    """Run capacity or threshold sweep. Returns list of result dicts."""
    set_seed(seed)
    loader = build_loader(dataset)
    examples = list(take(loader(), limit))
    random.shuffle(examples)
    warmup_examples = examples[:warmup]
    test_examples = examples[warmup:]
    log.info(
        "Dataset=%s  total=%d  warmup=%d  test=%d",
        dataset, len(examples), len(warmup_examples), len(test_examples),
    )

    rows: list[dict] = []

    if mode == "capacity":
        for cap in CAPACITY_SWEEP:
            cache = GPTCacheWrapper(capacity=cap, threshold=FIXED_THRESHOLD)
            metrics = _eval_one(cache, warmup_examples, test_examples)
            row = {"dataset": dataset, "mode": "capacity", "capacity": cap,
                   "threshold": FIXED_THRESHOLD, **metrics}
            rows.append(row)
            log.info(
                "cap=%4d  thr=%.2f  hit=%.3f  f1_hit=%.3f  f1_all=%.3f",
                cap, FIXED_THRESHOLD, metrics["hit_rate"],
                metrics["f1_on_hits"], metrics["f1_overall"],
            )
    else:  # threshold
        for thr in THRESHOLD_SWEEP:
            cache = GPTCacheWrapper(capacity=FIXED_CAPACITY, threshold=thr)
            metrics = _eval_one(cache, warmup_examples, test_examples)
            row = {"dataset": dataset, "mode": "threshold", "capacity": FIXED_CAPACITY,
                   "threshold": thr, **metrics}
            rows.append(row)
            log.info(
                "cap=%4d  thr=%.2f  hit=%.3f  f1_hit=%.3f  f1_all=%.3f",
                FIXED_CAPACITY, thr, metrics["hit_rate"],
                metrics["f1_on_hits"], metrics["f1_overall"],
            )

    return rows


def _print_table(rows: list[dict], mode: str) -> None:
    if mode == "capacity":
        print(f"\n{'Capacity':>10} {'Threshold':>10} {'HitRate':>9} {'F1(hits)':>9} {'F1(all)':>9}")
        print("-" * 52)
        for r in rows:
            print(f"{r['capacity']:>10d} {r['threshold']:>10.2f} {r['hit_rate']:>9.3f} "
                  f"{r['f1_on_hits']:>9.3f} {r['f1_overall']:>9.3f}")
    else:
        print(f"\n{'Threshold':>10} {'Capacity':>10} {'HitRate':>9} {'F1(hits)':>9} {'F1(all)':>9}")
        print("-" * 52)
        for r in rows:
            print(f"{r['threshold']:>10.2f} {r['capacity']:>10d} {r['hit_rate']:>9.3f} "
                  f"{r['f1_on_hits']:>9.3f} {r['f1_overall']:>9.3f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Semantic cache capacity/threshold tradeoff experiment")
    p.add_argument("--dataset", required=True,
                   choices=["hotpotqa", "popqa", "timeqa", "triviaqa", "natural_questions"])
    p.add_argument("--limit", type=int, default=1000,
                   help="Total examples to load (warmup + test)")
    p.add_argument("--warmup", type=int, default=300,
                   help="Examples for cache warmup")
    p.add_argument("--mode", choices=["capacity", "threshold"], default="capacity")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/motive_capacity")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    ensure_dir(Path(args.out))

    rows = run_sweep(args.dataset, args.limit, args.warmup, args.mode, args.seed)
    _print_table(rows, args.mode)

    out_file = Path(args.out) / f"{args.dataset}_{args.mode}.json"
    out_file.write_text(json.dumps(rows, indent=2))
    log.info("Results written to %s", out_file)


if __name__ == "__main__":
    main()
