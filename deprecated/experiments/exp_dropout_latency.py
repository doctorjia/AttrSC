"""EXP-N4 — cache insert-path dropout latency sweep.

For each (capacity, eviction policy) cell, this harness:

1. Builds a pool of `pool_size` CacheEntry objects ONCE per process
   (200 warmup + (pool_size - 200) ContentDB doc titles as synthetic
   "queries"). Encoding is the bottleneck (~30s for 5500 docs on BGE-base).

2. Instantiates an AttrSC cache with the chosen `max_capacity` and
   `skyline_mode` (Pareto or LRU).

3. Pre-fills the cache to `min(capacity, pool_size - timed_inserts)`
   entries (warmup — not timed, because capacity has not been reached
   and so the dropout branch is not exercised).

4. Times `timed_inserts` sequential inserts once the cache is at
   capacity, so every insert triggers an eviction. Each insert's wall
   clock (full path: centroid + index + dropout) is recorded via
   `cache.enable_insert_timing()`.

5. Aggregates p50 / p95 / p99 / max / mean per-insert latency and writes
   a per-cell summary.json plus a master_summary.json.

Entry pool construction is amortised across all cells within one
invocation (process lifetime).

CLI:
    python -m experiments.exp_dropout_latency \\
        --capacities 200,500,1000,2000,5000 \\
        --policies pareto,lru \\
        --timed-inserts 100 \\
        --pool-size 5500 \\
        --crag-dir cache/crag_balanced \\
        --db-cache cache/crag_enriched_local.pkl \\
        --warmup-file cache/crag_warmup_gold.jsonl \\
        --text-model BAAI/bge-base-en-v1.5 \\
        --out results/exp_n4_dropout_latency

Output schema per cell `results/.../exp_n4_cap{C}_{P}/summary.json`:
    {
      "capacity": int,
      "policy": str,
      "skyline_mode_flag": str,
      "pool_size": int,
      "prefill_inserts": int,
      "timed_inserts": int,
      "evictions_triggered": int,        # = timed_inserts (steady state)
      "insert_min_ms": float,
      "insert_p50_ms": float,
      "insert_p95_ms": float,
      "insert_p99_ms": float,
      "insert_max_ms": float,
      "insert_mean_ms": float,
      "insert_stdev_ms": float,
      "total_insert_time_ms": float
    }
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from attrhc.cache import AttrSC
from attrhc.cache.entry import CacheEntry
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.retrieval import ContentDB
from attrhc.utils import ensure_dir, set_seed
from data_pipeline.common import QAExample
from scripts.run_ablations_v5 import _build_attrhc_entry_v5 as _build_attrhc_entry

log = logging.getLogger("exp_dropout_latency")


# --------------------------------------------------------------------------- #
# Entry pool construction                                                     #
# --------------------------------------------------------------------------- #

def _warmup_examples(path: Path) -> list[QAExample]:
    out: list[QAExample] = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(QAExample(
                qid=d.get("qid", f"warmup_{len(out)}"),
                question=d["question"],
                answers=d.get("answers", []),
            ))
    return out


def _build_pool(
    pool_size: int,
    db: ContentDB,
    warmup: list[QAExample],
    encoder: TextEncoder,
    decomposer: RuleBasedDecomposer,
) -> list[CacheEntry]:
    """Build `pool_size` cache entries: warmup first, then synthetic from docs."""
    entries: list[CacheEntry] = []
    # 1) Warmup (real queries with gold answers).
    for i, ex in enumerate(warmup):
        try:
            q_emb = encoder.encode([ex.question])[0].astype("float32")
            decomp = decomposer(ex.question)
            gold = ex.answers[0] if ex.answers else "(no gold)"
            entry = _build_attrhc_entry(ex.question, gold, q_emb, decomp, encoder)
            entries.append(entry)
        except Exception as exc:
            log.warning("Skip warmup %d (%s): %s", i, ex.qid, exc)

    # 2) Synthetic from ContentDB doc text (use pre-computed embeddings).
    n_synth = max(pool_size - len(entries), 0)
    ids = list(db._ids)  # internal list aligned with _matrix
    for i in range(n_synth):
        try:
            doc = db._docs[ids[i]]
            doc_text = doc.text[:512]
            q_emb = db._matrix[i].astype("float32")
            decomp = decomposer(doc_text)
            entry = _build_attrhc_entry(
                query=f"doc#{i}:{doc_text[:64]}",
                answer="(synthetic)",
                q_emb=q_emb,
                decomp=decomp,
                enc=encoder,
            )
            entries.append(entry)
        except Exception as exc:
            log.warning("Skip synth %d: %s", i, exc)
    return entries


# --------------------------------------------------------------------------- #
# Per-cell latency measurement                                                #
# --------------------------------------------------------------------------- #

def _measure_cell(
    capacity: int,
    policy: str,
    pool: list[CacheEntry],
    timed_inserts: int,
    out_dir: Path,
) -> dict:
    """Run a single (capacity, policy) cell and return the summary dict."""
    log.info("=== cell cap=%d policy=%s ===", capacity, policy)

    cache = AttrSC(max_capacity=capacity, skyline_mode=policy)
    cache.enable_insert_timing()
    cache.clear_insert_timing()

    n_pool = len(pool)
    prefill = min(capacity, n_pool - timed_inserts)
    prefill = max(prefill, 0)
    timed = min(timed_inserts, n_pool - prefill)
    if timed <= 0:
        raise RuntimeError(
            f"Pool too small for cap={capacity} timed_inserts={timed_inserts} "
            f"(n_pool={n_pool}, prefill={prefill}, timed={timed})"
        )

    # Pre-fill (untimed semantically; we still record timings but we'll slice
    # the tail to focus on the steady-state regime).
    for i in range(prefill):
        cache.insert(pool[i])

    # Steady-state timed inserts.
    t0 = time.perf_counter()
    for i in range(timed):
        idx = (prefill + i) % n_pool
        cache.insert(pool[idx])
    total_ms = (time.perf_counter() - t0) * 1000.0

    all_timings = cache.get_insert_timings()
    # Slice the last `timed` to focus on steady-state.
    insert_timings = all_timings[-timed:]
    s = sorted(insert_timings)

    def pct(p: float) -> float:
        k = max(0, min(len(s) - 1, int(round(p * (len(s) - 1)))))
        return s[k]

    summary = {
        "capacity": capacity,
        "policy": policy,
        "skyline_mode_flag": cache.skyline_mode,
        "pool_size": n_pool,
        "prefill_inserts": prefill,
        "timed_inserts": timed,
        "evictions_triggered": timed,
        "insert_min_ms": round(float(min(insert_timings)), 4),
        "insert_p50_ms": round(float(pct(0.50)), 4),
        "insert_p95_ms": round(float(pct(0.95)), 4),
        "insert_p99_ms": round(float(pct(0.99)), 4),
        "insert_max_ms": round(float(max(insert_timings)), 4),
        "insert_mean_ms": round(float(statistics.mean(insert_timings)), 4),
        "insert_stdev_ms": round(float(statistics.stdev(insert_timings)) if len(insert_timings) > 1 else 0.0, 4),
        "total_insert_time_ms": round(total_ms, 2),
    }

    log.info(
        "  p50=%.2fms  p95=%.2fms  p99=%.2fms  max=%.2fms  mean=%.2fms  total=%.0fms",
        summary["insert_p50_ms"], summary["insert_p95_ms"], summary["insert_p99_ms"],
        summary["insert_max_ms"], summary["insert_mean_ms"], total_ms,
    )

    out_path = out_dir / f"exp_n4_cap{capacity}_{policy}" / "summary.json"
    ensure_dir(out_path.parent)
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2)
    log.info("  wrote %s", out_path)
    return summary


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-N4 dropout latency sweep")
    p.add_argument("--capacities", type=str, default="200,500,1000,2000,5000",
                   help="Comma-separated capacity list")
    p.add_argument("--policies", type=str, default="pareto,lru",
                   help="Comma-separated policy list (subset of {pareto,lru,fifo,linear})")
    p.add_argument("--timed-inserts", type=int, default=100,
                   help="Number of inserts to time (each triggers dropout in steady state)")
    p.add_argument("--pool-size", type=int, default=5500,
                   help="Number of cache entries in the shared pool")
    p.add_argument("--crag-dir", type=str, default="cache/crag_balanced")
    p.add_argument("--db-cache", type=str, default="cache/crag_enriched_local.pkl")
    p.add_argument("--warmup-file", type=str, default="cache/crag_warmup_gold.jsonl")
    p.add_argument("--text-model", type=str, default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out", type=str, default="results/exp_n4_dropout_latency",
                   help="Output directory; one subdir per cell")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out)
    ensure_dir(out_dir)

    log.info("Loading ContentDB: %s", args.db_cache)
    db = ContentDB.load(args.db_cache)
    log.info("  docs: %d, dim: %d", len(db), db.dim)
    # _matrix is lazy-built on first search(); trigger it explicitly so we
    # can use pre-computed doc embeddings for synthetic entries.
    if db._matrix is None:
        log.info("  triggering lazy _matrix rebuild ...")
        db._rebuild()
    log.info("  _matrix shape: %s", db._matrix.shape)

    log.info("Loading warmup: %s", args.warmup_file)
    warmup = _warmup_examples(Path(args.warmup_file))
    log.info("  warmup examples: %d", len(warmup))

    log.info("Initialising text encoder: %s", args.text_model)
    encoder = TextEncoder(model_name=args.text_model)
    log.info("Initialising decomposer (spaCy + regex)")
    decomposer = RuleBasedDecomposer()

    t_pool = time.perf_counter()
    pool = _build_pool(args.pool_size, db, warmup, encoder, decomposer)
    log.info("Pool built: %d entries (%.1fs)", len(pool), time.perf_counter() - t_pool)

    capacities = [int(x) for x in args.capacities.split(",") if x.strip()]
    policies = [x.strip() for x in args.policies.split(",") if x.strip()]
    valid_policies = {"pareto", "lru", "fifo", "linear"}
    for pol in policies:
        if pol not in valid_policies:
            raise ValueError(f"unknown policy {pol!r}; choose from {valid_policies}")

    cells = []
    for cap in capacities:
        for pol in policies:
            summary = _measure_cell(
                capacity=cap,
                policy=pol,
                pool=pool,
                timed_inserts=args.timed_inserts,
                out_dir=out_dir,
            )
            cells.append(summary)

    master = {
        "metadata": {
            "n_cells": len(cells),
            "pool_size": len(pool),
            "timed_inserts": args.timed_inserts,
            "text_model": args.text_model,
        },
        "cells": cells,
    }
    master_path = out_dir / "master_summary.json"
    with master_path.open("w") as f:
        json.dump(master, f, indent=2)
    log.info("Wrote master summary to %s", master_path)
    log.info("=== EXP-N4 all cells done ===")


if __name__ == "__main__":
    sys.exit(main())
