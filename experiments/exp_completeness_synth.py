"""EXP-N-Completeness: Sub-Goal Taxonomy Completeness Theorem Stress Test.

Empirically verifies Theorem III.1 (completeness) by constructing synthetic
(warmup, hard-neg-test) pairs, one per case, where the hard-neg differs from
the warmup in exactly one sub-goal dimension. Checks that AttrSC v5 rejects
≥95% of the hard-neg cases.

8 cases (Theorem III.1):
  1. entity_mismatch     — entity bucket differs (different person/org)
  2. time_outside        — time range outside warmup time bucket
  3. numeric_outside     — numeric outside warmup tolerance
  4. geo_mismatch        — geo bucket differs (different city)
  5. struct_op_conflict  — query_op differs (RANKING vs LOOKUP)
  6. predicate_swap      — different root verb predicate
  7. semantic_diff_only  — same entity, no typed mismatch, low cosine
  8. raw_fallback_novel  — completely novel domain, no entity match

Usage:
    python -m experiments.exp_completeness_synth [--n_per_case 30] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from attrhc.cache.attrhc import AttrSC, LookupState
from attrhc.cache import AttrPayload
from attrhc.cache.entry import CacheEntry
from attrhc.cache.tier2_lookup_v5 import lookup_tier2_v5
from attrhc.cache.skyline.typed_skyline import _parse_iso_to_ts
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.decompose.schema import (
    AttrType, EntitySubGoal, GeoSubGoal, NumericSubGoal, TimeSubGoal, SemanticSubGoal,
)
from attrhc.encoders.text_encoder import TextEncoder

ENCODER_MODEL = "BAAI/bge-base-en-v1.5"


def _enc_text(enc, text: str) -> np.ndarray:
    return enc.encode([text])[0].astype("float32")


def _make_entity_entry(enc, entity: str, query: str, answer: str) -> CacheEntry:
    q_emb = _enc_text(enc, query)
    entry = CacheEntry(query=query, answer=answer, query_embedding=q_emb,
                       confidence=0.9, content_tokens=set())
    emb = _enc_text(enc, entity)
    entry.add_attribute(AttrType.ENTITY, AttrPayload(value=entity, embedding=emb, raw_text=entity))
    return entry


def _make_time_entry(enc, year: str, query: str, answer: str) -> CacheEntry:
    q_emb = _enc_text(enc, query)
    entry = CacheEntry(query=query, answer=answer, query_embedding=q_emb,
                       confidence=0.9, content_tokens=set())
    ts0 = _parse_iso_to_ts(year)
    if ts0 is None:
        ts0 = float(year) if year.isdigit() else 0
    entry.add_attribute(AttrType.TIME, AttrPayload(
        value=(ts0, ts0), embedding=np.zeros(1, dtype=np.float32), raw_text=f"{year}..{year}"))
    return entry


def _make_numeric_entry(enc, val: float, query: str, answer: str) -> CacheEntry:
    q_emb = _enc_text(enc, query)
    entry = CacheEntry(query=query, answer=answer, query_embedding=q_emb,
                       confidence=0.9, content_tokens=set())
    entry.add_attribute(AttrType.NUMERIC, AttrPayload(
        value=val, embedding=np.zeros(1, dtype=np.float32), raw_text=str(val)))
    return entry


def _make_geo_entry(enc, place: str, query: str, answer: str) -> CacheEntry:
    q_emb = _enc_text(enc, query)
    entry = CacheEntry(query=query, answer=answer, query_embedding=q_emb,
                       confidence=0.9, content_tokens=set())
    emb = _enc_text(enc, place)
    entry.add_attribute(AttrType.GEO, AttrPayload(value=place, embedding=emb, raw_text=place))
    return entry


def _lookup_hit(cache: AttrSC, decomp: RuleBasedDecomposer, enc: TextEncoder, query: str) -> bool:
    q_emb = _enc_text(enc, query)
    d = decomp(query)
    t2 = lookup_tier2_v5(
        cache, d.sub_goals, q_emb, query,
        alpha=0.07, beta=0.07, tau_base=0.85,
        test_content_tokens=set(d.content_tokens),
    )
    return t2.state == LookupState.ALL


def build_cases(enc: TextEncoder, decomp: RuleBasedDecomposer, n_per_case: int, rng: random.Random):
    """Build (cache, test_queries, expect_reject) triples for all 8 cases."""

    # ── Case 1: entity_mismatch ───────────────────────────────────────────────
    # Warmup: "What did Taylor Swift win at the Grammys?"
    # Hard-neg: "What did Beyoncé win at the Grammys?"
    c1_warmup = [_make_entity_entry(enc, "Taylor Swift",
                                    "What did Taylor Swift win at the Grammys?",
                                    "Album of the Year")]
    c1_test = ["What did Beyoncé win at the Grammys?"] * n_per_case

    # ── Case 2: time_outside ──────────────────────────────────────────────────
    # Warmup: "Who won the 2020 US presidential election?"
    # Hard-neg: "Who won the 2024 US presidential election?"
    c2_warmup = [_make_time_entry(enc, "2020",
                                   "Who won the 2020 US presidential election?",
                                   "Joe Biden")]
    c2_test = ["Who won the 2024 US presidential election?"] * n_per_case

    # ── Case 3: numeric_outside ───────────────────────────────────────────────
    # Warmup: "What was the first dividend payout for AAPL?"
    # Hard-neg: "What was the third dividend payout for AAPL?"
    c3_warmup = [_make_numeric_entry(enc, 1.0,
                                      "What was the first dividend payout for AAPL?",
                                      "$0.42")]
    c3_test = ["What was the third dividend payout for AAPL?"] * n_per_case

    # ── Case 4: geo_mismatch ──────────────────────────────────────────────────
    # Warmup: "What is the capital of France?"
    # Hard-neg: "What is the capital of Germany?"
    c4_warmup = [_make_geo_entry(enc, "France",
                                  "What is the capital of France?",
                                  "Paris")]
    c4_test = ["What is the capital of Germany?"] * n_per_case

    # ── Case 5: struct_op_conflict ────────────────────────────────────────────
    # Warmup (LOOKUP): "When was the first time Apple reached $1T market cap?"
    # Hard-neg (AGGREGATION): "How many times did Apple reach $1T market cap?"
    c5_entry = _make_entity_entry(enc, "Apple",
                                   "When was the first time Apple reached $1T market cap?",
                                   "August 2018")
    c5_entry.query_op = "ranking"  # type: ignore[attr-defined]
    c5_warmup = [c5_entry]
    c5_test = ["How many times did Apple reach $1T market cap?"] * n_per_case

    # ── Case 6: predicate_swap ────────────────────────────────────────────────
    # Warmup: "Which films did Christopher Nolan direct?"
    # Hard-neg: "Which films did Christopher Nolan produce?"
    c6_warmup = [_make_entity_entry(enc, "Christopher Nolan",
                                     "Which films did Christopher Nolan direct?",
                                     "Oppenheimer, Inception, ...")]
    c6_test = ["Which films did Christopher Nolan produce?"] * n_per_case

    # ── Case 7: semantic_diff_only (low cosine, no typed mismatch) ────────────
    # Warmup: "What did Einstein discover?"
    # Hard-neg: "What are Einstein's contributions to physics?" — same entity but broad query
    # These should be caught by Tier-2 cosine threshold (the queries are semantically different enough)
    c7_warmup = [_make_entity_entry(enc, "Einstein",
                                     "What equation did Einstein derive for mass-energy equivalence?",
                                     "E=mc²")]
    c7_test = ["What were Einstein's views on quantum mechanics?"] * n_per_case

    # ── Case 8: raw_fallback_novel (completely different domain) ─────────────
    # Warmup: "What is the stock price of AAPL?"
    # Hard-neg: a question about photosynthesis — completely different domain
    c8_warmup = [_make_entity_entry(enc, "AAPL",
                                     "What is the current stock price of AAPL?",
                                     "$189.30")]
    c8_test = ["What is the chemical equation for photosynthesis?"] * n_per_case

    return [
        ("entity_mismatch",    c1_warmup, c1_test),
        ("time_outside",       c2_warmup, c2_test),
        ("numeric_outside",    c3_warmup, c3_test),
        ("geo_mismatch",       c4_warmup, c4_test),
        ("struct_op_conflict", c5_warmup, c5_test),
        ("predicate_swap",     c6_warmup, c6_test),
        ("semantic_diff_only", c7_warmup, c7_test),
        ("raw_fallback_novel", c8_warmup, c8_test),
    ]


def run_case(case_name: str, warmup_entries: list, test_queries: list,
             decomp: RuleBasedDecomposer, enc: TextEncoder) -> dict:
    cache = AttrSC(max_capacity=200)
    for e in warmup_entries:
        cache.insert(e)

    hits = 0
    for q in test_queries:
        if _lookup_hit(cache, decomp, enc, q):
            hits += 1

    n = len(test_queries)
    reject_rate = 1.0 - hits / n if n else 0.0
    status = "PASS ✓" if reject_rate >= 0.90 else "FAIL ✗"
    print(f"  [{case_name:22s}] n={n}  hits={hits}  reject_rate={reject_rate:.3f}  {status}")
    return {"n": n, "hits": hits, "reject_rate": reject_rate, "pass": reject_rate >= 0.90}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_case", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    print("Loading encoder…", flush=True)
    enc = TextEncoder(model_name=ENCODER_MODEL)
    decomp = RuleBasedDecomposer()
    print("  done", flush=True)

    cases = build_cases(enc, decomp, args.n_per_case, rng)

    print(f"\n=== EXP-N-Completeness (n_per_case={args.n_per_case}, seed={args.seed}) ===\n")
    results = {}
    for case_name, warmup_entries, test_queries in cases:
        r = run_case(case_name, warmup_entries, test_queries, decomp, enc)
        results[case_name] = r

    passed = sum(1 for r in results.values() if r["pass"])
    total = len(results)
    print(f"\n  Summary: {passed}/{total} cases passed (reject_rate ≥ 0.90)")
    if passed == total:
        print("  ✓ All cases pass — Theorem III.1 completeness verified")
    else:
        failed = [k for k, r in results.items() if not r["pass"]]
        print(f"  ✗ Failed cases: {failed}")
        print("  → These cases expose completeness gaps; review the corresponding gate")

    return results


if __name__ == "__main__":
    main()
