"""EXP-N-NoBucket — noisy extractor simulation (REVIEW W2/Q4).

Models the case where the rule-based decomposer drops typed sub-goals with
probability p (simulating extractor recall < 1.0).  The safety bound from
review_0609 W2 is (1 - r_τ)², where r_τ is the per-type recall; this
experiment provides empirical validation.

For each drop_prob ∈ {0, 0.1, 0.2}:
  - Run attrsc_static on 200 CRAG test queries.
  - Each query's typed sub-goals (Entity / Geo / Time / Numeric) are
    independently dropped with probability p.  SemanticSubGoal is never
    dropped (it acts as fallback).
  - Report hit_rate / FPR (hchn) / FPR (hn) / FPR (novel).

Usage:
    python -m experiments.exp_n_no_bucket \\
        --crag-dir cache/crag_balanced \\
        --warmup cache/crag_balanced/warmup.jsonl \\
        --drop-probs 0,0.1,0.2 \\
        --n-test 200 \\
        --seed 42 \\
        --out results/exp_n_no_bucket
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from attrhc.cache.attrhc import AttrSC
from attrhc.cache import AttrPayload
from attrhc.cache.entry import CacheEntry
from attrhc.cache.skyline.typed_skyline import _parse_iso_to_ts
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.decompose.schema import (
    AttrType, EntitySubGoal, GeoSubGoal, NumericSubGoal,
    SemanticSubGoal, SubGoal, TimeSubGoal,
)
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.utils import set_seed

log = logging.getLogger("exp_n_no_bucket")

ENCODER_MODEL = "BAAI/bge-base-en-v1.5"

# Types that can be dropped to simulate extractor noise.
_DROPPABLE = (EntitySubGoal, GeoSubGoal, TimeSubGoal, NumericSubGoal)


# ── Warmup loader + entry builder ────────────────────────────────────────────

def _build_entry(
    query: str,
    answer: str,
    q_emb: np.ndarray,
    decomp,
    enc: TextEncoder,
    confidence: float = 0.9,
) -> CacheEntry:
    entry = CacheEntry(
        query=query,
        answer=answer,
        query_embedding=q_emb,
        confidence=confidence,
        content_tokens=set(decomp.content_tokens),
    )
    for g in decomp.sub_goals:
        if isinstance(g, EntitySubGoal):
            txt = str(g.value or "")
            if txt:
                emb = enc.encode([txt])[0].astype("float32")
                entry.add_attribute(g.type, AttrPayload(value=g.value, embedding=emb, raw_text=txt))
        elif isinstance(g, TimeSubGoal):
            ts0 = _parse_iso_to_ts(g.start)
            ts1 = _parse_iso_to_ts(g.end)
            if ts0 is None:
                ts0 = ts1
            if ts0 is not None:
                entry.add_attribute(
                    AttrType.TIME,
                    AttrPayload(
                        value=(ts0, ts1 if ts1 is not None else ts0),
                        embedding=np.zeros(1, dtype=np.float32),
                        raw_text=f"{g.start}..{g.end}",
                    ),
                )
        elif isinstance(g, NumericSubGoal):
            entry.add_attribute(
                AttrType.NUMERIC,
                AttrPayload(
                    value=g.value,
                    embedding=np.zeros(1, dtype=np.float32),
                    raw_text=str(g.value),
                ),
            )
        elif isinstance(g, GeoSubGoal):
            name = g.name or ""
            if name:
                emb = enc.encode([name])[0].astype("float32")
                entry.add_attribute(AttrType.GEO, AttrPayload(value=name, embedding=emb, raw_text=name))
    return entry


def _load_warmup(path: str, enc: TextEncoder, decomp: RuleBasedDecomposer) -> AttrSC:
    cache = AttrSC(max_capacity=500)
    rows: list[tuple[str, str]] = []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            q = ex.get("question") or ex.get("q", "")
            a = (ex.get("answers") or [""])[0] or ex.get("answer", "")
            if q:
                rows.append((q, a))
    queries = [r[0] for r in rows]
    all_embs = enc.encode(queries)
    for (q, a), q_emb in zip(rows, all_embs):
        d = decomp(q)
        entry = _build_entry(q, a, q_emb, d, enc)
        cache.insert(entry)
    return cache


# ── Noisy sub-goal drop ───────────────────────────────────────────────────────

def _drop_subgoals(sub_goals: list[SubGoal], drop_prob: float, rng: random.Random) -> list[SubGoal]:
    """Randomly drop typed sub-goals with probability p; never drop SemanticSubGoal."""
    if drop_prob <= 0.0:
        return sub_goals
    kept = []
    for g in sub_goals:
        if isinstance(g, _DROPPABLE) and rng.random() < drop_prob:
            continue  # simulate extractor miss
        kept.append(g)
    return kept


# ── Stratum evaluation ───────────────────────────────────────────────────────

def _eval_stratum(
    label: str,
    path: Path,
    q_field: str,
    cache: AttrSC,
    enc: TextEncoder,
    decomp: RuleBasedDecomposer,
    drop_prob: float,
    n_test: int,
    rng: random.Random,
) -> dict:
    if not path.exists():
        log.warning("Skipping missing: %s", path)
        return {}
    rows = []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            q = ex.get(q_field) or ex.get("question") or ex.get("q", "")
            if q:
                rows.append(q)
    rows = rows[:n_test]
    if not rows:
        return {}
    all_embs = enc.encode(rows)
    hits = 0
    t0 = time.time()
    for q, q_emb in zip(rows, all_embs):
        d = decomp(q)
        noisy_subgoals = _drop_subgoals(d.sub_goals, drop_prob, rng)
        result = cache.lookup_two_tier(
            noisy_subgoals, q_emb,
            cosine_threshold=0.85,
            test_content_tokens=set(d.content_tokens),
        )
        if result.state.value == "all":
            hits += 1
    elapsed = time.time() - t0
    hit_rate = hits / len(rows)
    log.info("  [%s] n=%d  hits=%d  hit_rate=%.3f  (%.1fs)", label, len(rows), hits, hit_rate, elapsed)
    return {"n": len(rows), "hits": hits, "hit_rate": round(hit_rate, 4)}


# ── EHR computation ───────────────────────────────────────────────────────────

def _compute_ehr(results: dict) -> float:
    para = results.get("paraphrase", {})
    hn = results.get("hard_neg", {})
    novel = results.get("novel", {})
    hchn = results.get("high_cos_hn", {})
    para_hits = para.get("hits", 0)
    total_hits = para_hits + hn.get("hits", 0) + novel.get("hits", 0) + hchn.get("hits", 0)
    n_total = para.get("n", 0) + hn.get("n", 0) + novel.get("n", 0) + hchn.get("n", 0)
    return (2 * para_hits - total_hits) / n_total if n_total else 0.0


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-N-NoBucket: noisy extractor simulation")
    p.add_argument("--crag-dir", default="cache/crag_balanced")
    p.add_argument("--warmup", default="cache/crag_balanced/warmup.jsonl")
    p.add_argument("--drop-probs", default="0,0.1,0.2")
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/exp_n_no_bucket")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    drop_probs = [float(x) for x in args.drop_probs.split(",") if x.strip()]
    crag_dir = Path(args.crag_dir)

    log.info("Loading encoder …")
    enc = TextEncoder(model_name=ENCODER_MODEL)
    decomp = RuleBasedDecomposer()

    log.info("Loading warmup cache …")
    cache = _load_warmup(args.warmup, enc, decomp)
    log.info("  %d entries", len(cache.entries))

    # Stratum file paths (crag_balanced_v2 for para/hn/novel; crag_balanced for hchn).
    v2_dir = Path("cache/crag_balanced_v2/test")

    def _find(fname: str) -> Path:
        for candidate in [v2_dir / fname, crag_dir / "test" / fname, crag_dir / fname]:
            if candidate.exists():
                return candidate
        return v2_dir / fname  # will be missing → skipped

    strata = [
        ("paraphrase",  _find("test_paraphrase.jsonl"), "q",        False),
        ("hard_neg",    _find("test_hn.jsonl"),          "q",        True),
        ("novel",       _find("test_novel.jsonl"),       "question", True),
        ("high_cos_hn", crag_dir / "v7_test.jsonl",     "question", True),
    ]

    all_results = []
    for drop_prob in drop_probs:
        rng = random.Random(args.seed)
        log.info("\n── drop_prob=%.1f ──", drop_prob)
        results = {}
        for label, path, q_field, _ in strata:
            r = _eval_stratum(label, path, q_field, cache, enc, decomp, drop_prob, args.n_test, rng)
            if r:
                results[label] = r
        ehr = _compute_ehr(results)
        para_hr = results.get("paraphrase", {}).get("hit_rate", 0.0)
        hchn_fp = results.get("high_cos_hn", {}).get("hit_rate", 0.0)
        hn_fp = results.get("hard_neg", {}).get("hit_rate", 0.0)
        log.info("  EHR=%+.4f  para=%.3f  hchn_FP=%.3f  hn_FP=%.3f", ehr, para_hr, hchn_fp, hn_fp)
        cell = {
            "drop_prob": drop_prob,
            "ehr": round(ehr, 4),
            "para_hit_rate": round(para_hr, 4),
            "hchn_fp_rate": round(hchn_fp, 4),
            "hn_fp_rate": round(hn_fp, 4),
            "detail": results,
        }
        all_results.append(cell)

    # Summary table.
    print(f"\n{'='*60}")
    print("EXP-N-NoBucket Summary")
    print(f"{'='*60}")
    print(f"{'drop_prob':>10}  {'EHR':>8} {'para':>6} {'hchn_FP':>8} {'hn_FP':>7}")
    print("-" * 45)
    for r in all_results:
        print(f"{r['drop_prob']:>10.1f}  {r['ehr']:>+8.4f} {r['para_hit_rate']:>6.3f} "
              f"{r['hchn_fp_rate']:>8.3f} {r['hn_fp_rate']:>7.3f}")

    summary = {"drop_probs": drop_probs, "n_test": args.n_test, "seed": args.seed, "cells": all_results}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Done → %s/summary.json", out_dir)


if __name__ == "__main__":
    main()
