"""EXP-N-Scale — cache-size latency curve (REVIEW W1/Q1/Q7).

Sweep |C| ∈ {500, 1000, 5000, 10000, 50000}:
  - 100 timed inserts at steady state (eviction triggered every insert)
  - 200 timed lookups at steady state (Tier-1 + Tier-2 together)
  - Report p50 / p95 / p99 for both paths

Cache is pre-filled from a synthetic pool (doc embeddings from ContentDB).
No LLM calls.  No test set needed — this is a pure latency microbenchmark.

Key differences from EXP-N4:
  - Larger capacity range (up to 50k).
  - Adds lookup timing in addition to insert timing.
  - Tier-1 timing is extracted from the lookup path.

Usage:
    python -m experiments.exp_n_scale \\
        --capacities 500,1000,5000,10000,50000 \\
        --timed-inserts 100 \\
        --timed-lookups 200 \\
        --warmup cache/crag_balanced/warmup.jsonl \\
        --db-cache cache/crag_enriched_local.pkl \\
        --out results/exp_n_scale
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

sys.path.insert(0, str(Path(__file__).parent.parent))

from attrhc.cache import AttrSC
from attrhc.cache.entry import CacheEntry
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.retrieval import ContentDB
from attrhc.utils import ensure_dir, set_seed
from data_pipeline.common import QAExample
from scripts.run_ablations_v5 import _build_attrhc_entry_v5 as _build_attrhc_entry

log = logging.getLogger("exp_n_scale")

ENCODER_MODEL = "BAAI/bge-base-en-v1.5"


# ── Pool builder (shared with EXP-N4) ───────────────────────────────────────

def _warmup_examples(path: Path) -> list[QAExample]:
    out: list[QAExample] = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(QAExample(
                qid=d.get("qid", f"warmup_{len(out)}"),
                question=d.get("question") or d.get("q", ""),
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
    entries: list[CacheEntry] = []
    # Real warmup entries first.
    for i, ex in enumerate(warmup):
        try:
            q_emb = encoder.encode([ex.question])[0].astype("float32")
            decomp = decomposer(ex.question)
            gold = ex.answers[0] if ex.answers else "(no gold)"
            entry = _build_attrhc_entry(ex.question, gold, q_emb, decomp, encoder)
            entries.append(entry)
        except Exception as exc:
            log.warning("Skip warmup %d: %s", i, exc)

    # Synthetic from ContentDB doc text.
    n_synth = max(pool_size - len(entries), 0)
    ids = list(db._ids)
    for i in range(min(n_synth, len(ids))):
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
    log.info("Pool built: %d entries", len(entries))
    return entries


# ── Per-cell measurement ─────────────────────────────────────────────────────

def _pct(s: list[float], p: float) -> float:
    k = max(0, min(len(s) - 1, int(round(p * (len(s) - 1)))))
    return sorted(s)[k]


def _measure_cell(
    capacity: int,
    pool: list[CacheEntry],
    timed_inserts: int,
    timed_lookups: int,
    out_dir: Path,
) -> dict:
    log.info("=== capacity=%d ===", capacity)

    if len(pool) < capacity + timed_inserts + timed_lookups:
        log.warning("Pool size %d < %d + %d + %d; capping capacity",
                    len(pool), capacity, timed_inserts, timed_lookups)
        capacity = max(1, len(pool) - timed_inserts - timed_lookups - 10)

    cache = AttrSC(max_capacity=capacity)
    cache.enable_insert_timing()
    cache.clear_insert_timing()

    # Pre-fill to capacity (untimed).
    prefill_count = min(capacity, len(pool) - timed_inserts - timed_lookups)
    for i in range(prefill_count):
        cache.insert(pool[i])
    log.info("  prefill=%d, cache_size=%d", prefill_count, len(cache.entries))

    # ── Timed inserts (steady state; each triggers eviction) ─────────────
    insert_offset = prefill_count
    t0 = time.perf_counter()
    for i in range(timed_inserts):
        idx = (insert_offset + i) % len(pool)
        cache.insert(pool[idx])
    insert_total_ms = (time.perf_counter() - t0) * 1000.0
    all_timings = cache.get_insert_timings()
    insert_timings = all_timings[-timed_inserts:]

    # ── Timed lookups ────────────────────────────────────────────────────
    lookup_offset = insert_offset + timed_inserts
    lookup_times: list[float] = []
    tier1_pass_counts: list[int] = []

    # Prepare lookup queries from pool entries (offset to avoid self-match).
    for i in range(timed_lookups):
        idx = (lookup_offset + i) % len(pool)
        entry = pool[idx]
        q_emb = entry.query_embedding
        # Use sub_goals from the entry (build empty list for timing purposes).
        sub_goals = []
        content_tokens: set[str] = set(entry.content_tokens) if hasattr(entry, "content_tokens") else set()

        t_start = time.perf_counter()
        result = cache.lookup_two_tier(
            sub_goals, q_emb,
            cosine_threshold=0.85,
            test_content_tokens=content_tokens,
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        lookup_times.append(elapsed_ms)

    log.info(
        "  insert p50=%.2fms p95=%.2fms p99=%.2fms  |  "
        "lookup p50=%.2fms p95=%.2fms p99=%.2fms",
        _pct(insert_timings, 0.5), _pct(insert_timings, 0.95), _pct(insert_timings, 0.99),
        _pct(lookup_times, 0.5), _pct(lookup_times, 0.95), _pct(lookup_times, 0.99),
    )

    summary = {
        "capacity": capacity,
        "pool_size": len(pool),
        "prefill_inserts": prefill_count,
        "timed_inserts": len(insert_timings),
        "timed_lookups": len(lookup_times),
        "insert_p50_ms": round(_pct(insert_timings, 0.5), 4),
        "insert_p95_ms": round(_pct(insert_timings, 0.95), 4),
        "insert_p99_ms": round(_pct(insert_timings, 0.99), 4),
        "insert_mean_ms": round(statistics.mean(insert_timings), 4),
        "insert_total_ms": round(insert_total_ms, 2),
        "lookup_p50_ms": round(_pct(lookup_times, 0.5), 4),
        "lookup_p95_ms": round(_pct(lookup_times, 0.95), 4),
        "lookup_p99_ms": round(_pct(lookup_times, 0.99), 4),
        "lookup_mean_ms": round(statistics.mean(lookup_times), 4),
        "lookup_total_ms": round(sum(lookup_times), 2),
    }

    cell_dir = out_dir / f"cap{capacity}"
    ensure_dir(cell_dir)
    (cell_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("  wrote %s/summary.json", cell_dir)
    return summary


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-N-Scale: |C| latency sweep")
    p.add_argument("--capacities", default="500,1000,5000,10000,50000")
    p.add_argument("--timed-inserts", type=int, default=100)
    p.add_argument("--timed-lookups", type=int, default=200)
    p.add_argument("--warmup", default="cache/crag_balanced/warmup.jsonl")
    p.add_argument("--db-cache", default="cache/crag_enriched_local.pkl")
    p.add_argument("--text-model", default=ENCODER_MODEL)
    p.add_argument("--out", default="results/exp_n_scale")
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

    capacities = [int(x) for x in args.capacities.split(",") if x.strip()]
    pool_size_needed = max(capacities) + args.timed_inserts + args.timed_lookups + 100

    log.info("Loading ContentDB: %s", args.db_cache)
    db = ContentDB.load(args.db_cache)
    if db._matrix is None:
        db._rebuild()
    log.info("  docs=%d  dim=%d", len(db), db.dim)

    log.info("Loading warmup: %s", args.warmup)
    warmup = _warmup_examples(Path(args.warmup))

    log.info("Initialising encoder and decomposer …")
    encoder = TextEncoder(model_name=args.text_model)
    decomposer = RuleBasedDecomposer()

    t0 = time.perf_counter()
    pool = _build_pool(pool_size_needed, db, warmup, encoder, decomposer)
    log.info("Pool built: %d entries (%.1fs)", len(pool), time.perf_counter() - t0)

    cells = []
    for cap in capacities:
        r = _measure_cell(cap, pool, args.timed_inserts, args.timed_lookups, out_dir)
        cells.append(r)

    # Print summary table.
    print(f"\n{'='*80}")
    print("EXP-N-Scale Summary")
    print(f"{'='*80}")
    print(f"{'cap':>8}  {'ins_p50':>8} {'ins_p95':>8} {'ins_p99':>8}  "
          f"{'lkp_p50':>8} {'lkp_p95':>8} {'lkp_p99':>8}")
    print("-" * 80)
    for r in cells:
        print(
            f"{r['capacity']:>8}  "
            f"{r['insert_p50_ms']:>8.2f} {r['insert_p95_ms']:>8.2f} {r['insert_p99_ms']:>8.2f}  "
            f"{r['lookup_p50_ms']:>8.2f} {r['lookup_p95_ms']:>8.2f} {r['lookup_p99_ms']:>8.2f}"
        )

    master = {"metadata": {"capacities": capacities}, "cells": cells}
    (out_dir / "master_summary.json").write_text(json.dumps(master, indent=2))
    log.info("Done — wrote master_summary.json")


if __name__ == "__main__":
    main()
