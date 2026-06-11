#!/usr/bin/env python3
"""No-LLM ablation runner for v5 experiments: A12, A13, A14, P11, P12.

Measures EHR / para_hit / hchn_FP / hn_FP purely from cache lookup.
Supports:
  A12 - threshold strategy comparison (adaptive_v5 / static / adaptive-legacy)
  A13 - τ(e,q) component ablation (full / no-alpha / no-beta / no-both)
  A14 - StructuralSubGoal ablation (full[γ>0] / no-struct / no-incompat[γ=0])
  P11 - alpha sweep (0 / 0.03 / 0.05 / 0.07 / 0.10 / 0.15)
  P12 - beta  sweep (0 / 0.03 / 0.05 / 0.07 / 0.10 / 0.15)

Usage:
  python scripts/run_ablations_v5.py --ablation A12
  python scripts/run_ablations_v5.py --ablation A13
  python scripts/run_ablations_v5.py --ablation A14
  python scripts/run_ablations_v5.py --ablation P11
  python scripts/run_ablations_v5.py --ablation P12
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from attrhc.cache.attrhc import AttrHC, LookupState
from attrhc.cache import AttrPayload
from attrhc.cache.entry import CacheEntry
from attrhc.cache.tier2_lookup_v5 import lookup_tier2_v5
from attrhc.cache.skyline.typed_skyline import _parse_iso_to_ts
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.decompose.schema import (
    AttrType, EntitySubGoal, GeoSubGoal, NumericSubGoal, TimeSubGoal,
)
from attrhc.encoders.text_encoder import TextEncoder

ENCODER_MODEL = "BAAI/bge-base-en-v1.5"

WARMUP = "cache/crag_balanced/warmup.jsonl"


def _build_attrhc_entry_v5(
    query: str,
    answer: str,
    q_emb,
    decomp,
    enc: TextEncoder,
    confidence: float = 0.9,
) -> CacheEntry:
    """Build CacheEntry with full attribute buckets (entity/time/numeric/geo).

    Matches the production _build_attrhc_entry in exp_msmarco_balanced.py but
    omits v8-only fields (predicate, has_deictic, polar_tokens, answer_head).
    This is the correct warmup builder for v5 ablations.
    """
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
                entry.add_attribute(
                    g.type,
                    AttrPayload(value=g.value, embedding=emb, raw_text=txt),
                )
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
                entry.add_attribute(
                    AttrType.GEO,
                    AttrPayload(value=name, embedding=emb, raw_text=name),
                )
    return entry
PARA   = "cache/crag_balanced_v2/test/test_paraphrase.jsonl"
HN     = "cache/crag_balanced_v2/test/test_hn.jsonl"
NOVEL  = "cache/crag_balanced_v2/test/test_novel.jsonl"
HCHN   = "cache/crag_balanced/v7_test.jsonl"


def load_warmup(
    path: str,
    enc: TextEncoder,
    decomp: RuleBasedDecomposer,
    inject_query_op: bool = False,
):
    cache = AttrHC(max_capacity=500)
    rows = []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            q = ex.get("question") or ex.get("q", "")
            if "answers" in ex:
                a = (ex["answers"] or [""])[0]
            else:
                a = ex.get("answer", "")
            if q:
                rows.append((q, a))
    queries = [r[0] for r in rows]
    all_embs = enc.encode(queries)
    for (q, a), q_emb in zip(rows, all_embs):
        d = decomp(q)
        entry = _build_attrhc_entry_v5(q, a, q_emb, d, enc)
        if inject_query_op:
            from attrhc.decompose.rule_based import detect_query_op
            entry.query_op = detect_query_op(q)  # type: ignore[attr-defined]
        cache.insert(entry)
    return cache


def eval_stratum(
    label: str,
    path: str,
    qfield: str,
    should_miss: bool,
    cache: AttrHC,
    enc: TextEncoder,
    decomp: RuleBasedDecomposer,
    lookup_fn,        # callable(cache, sub_goals, q_emb, decomp_result) -> bool (hit)
) -> dict:
    if not path or not Path(path).exists():
        print(f"  [{label}] SKIP (file not found: {path})")
        return {}
    t0 = time.time()
    queries = []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            q = ex.get(qfield) or ex.get("q") or ex.get("question", "")
            if q:
                queries.append(q)
    all_embs = enc.encode(queries)
    all_decomps = [decomp(q) for q in queries]
    hits = 0
    for q, q_emb, d in zip(queries, all_embs, all_decomps):
        hit = lookup_fn(cache, d.sub_goals, q_emb, q, d)
        if hit:
            hits += 1
    total = len(queries)
    hit_rate = hits / total if total else 0.0
    elapsed = time.time() - t0
    print(f"  [{label:12s}] n={total:4d}  hits={hits:4d}  hit_rate={hit_rate:.3f}  "
          f"{'FP' if should_miss else 'TP'}_rate={hit_rate:.3f}  ({elapsed:.1f}s)")
    return {"n": total, "hits": hits, "hit_rate": hit_rate,
            "fp_rate": hit_rate if should_miss else 0.0}


def compute_ehr(results: dict) -> float:
    para  = results.get("paraphrase", {})
    hn    = results.get("hard_neg", {})
    novel = results.get("novel", {})
    hchn  = results.get("high_cos_hn", {})
    para_hits  = para.get("hits", 0)
    total_hits = para_hits + hn.get("hits", 0) + novel.get("hits", 0) + hchn.get("hits", 0)
    n_total    = para.get("n", 0) + hn.get("n", 0) + novel.get("n", 0) + hchn.get("n", 0)
    return (2 * para_hits - total_hits) / n_total if n_total else 0.0


def run_variant(
    name: str,
    cache: AttrHC,
    enc: TextEncoder,
    decomp: RuleBasedDecomposer,
    lookup_fn,
) -> dict:
    print(f"\n── {name} ──")
    strata = [
        ("paraphrase",  PARA,  "q",        False),
        ("hard_neg",    HN,    "q",        True),
        ("novel",       NOVEL, "question", True),
        ("high_cos_hn", HCHN,  "question", True),
    ]
    results = {}
    for label, path, qfield, should_miss in strata:
        r = eval_stratum(label, path, qfield, should_miss,
                         cache, enc, decomp, lookup_fn)
        if r:
            results[label] = r

    ehr = compute_ehr(results)
    para_hr = results.get("paraphrase", {}).get("hit_rate", 0.0)
    hchn_fp = results.get("high_cos_hn", {}).get("fp_rate", 0.0)
    hn_fp   = results.get("hard_neg",    {}).get("fp_rate", 0.0)
    print(f"  EHR = {ehr:+.4f}  para={para_hr:.3f}  hchn_FP={hchn_fp:.3f}  hn_FP={hn_fp:.3f}")
    return {
        "variant": name,
        "ehr": round(ehr, 4),
        "para": round(para_hr, 3),
        "hchn_fp": round(hchn_fp, 3),
        "hn_fp": round(hn_fp, 3),
        "detail": results,
    }


# ── Lookup factory helpers ────────────────────────────────────────────────────

def make_v5_lookup(alpha: float = 0.07, beta: float = 0.07,
                   tau_base: float = 0.85, tau_min: float = 0.75, tau_max: float = 0.97,
                   enabled_checks: set | None = None):
    """Adaptive v5: closed-form τ(e,q)."""
    def fn(cache, sub_goals, q_emb, query, d):
        t2 = lookup_tier2_v5(
            cache, sub_goals, q_emb, query,
            alpha=alpha, beta=beta, tau_base=tau_base,
            tau_min=tau_min, tau_max=tau_max,
            test_content_tokens=set(d.content_tokens),
            enabled_checks=enabled_checks,
        )
        return t2.state == LookupState.ALL
    return fn


def make_static_lookup(threshold: float = 0.85, enabled_checks: set | None = None):
    """Static lookup: fixed cosine threshold."""
    def fn(cache, sub_goals, q_emb, query, d):
        result = cache.lookup_two_tier(
            sub_goals, q_emb,
            cosine_threshold=threshold,
            test_content_tokens=set(d.content_tokens),
            enabled_checks=enabled_checks,
        )
        return result.state.value == "all"
    return fn


def make_legacy_lookup():
    """Legacy adaptive: uses PerEntryOnlineLearner (no fit = uses pop-prior τ)."""
    from attrhc.cache.tier2_lookup import lookup_tier2_adaptive
    from attrhc.cache.online_learner import PerEntryOnlineLearner
    learner = PerEntryOnlineLearner()

    def fn(cache, sub_goals, q_emb, query, d):
        t2 = lookup_tier2_adaptive(
            cache, sub_goals, q_emb, learner,
            test_content_tokens=set(d.content_tokens),
        )
        return t2.state == LookupState.ALL
    return fn


# ── Ablation runners ─────────────────────────────────────────────────────────

def run_A14(enc, decomp, warmup_path: str) -> list[dict]:
    """A14: StructuralSubGoal ablation (inject query_op + activate γ·Ψ_struct)."""
    # full: inject query_op + enable γ=0.06 Ψ_struct term in Tier-2
    # no-struct: no query_op injection, γ=0 (entry.query_op always "lookup")
    # no-incompat: inject query_op but γ=0 (detect but don't use in τ)
    results = []

    # no-struct (baseline — current default)
    cache_noqs = load_warmup(warmup_path, enc, decomp, inject_query_op=False)
    r = run_variant("no-struct (baseline)", cache_noqs, enc, decomp,
                    make_v5_lookup(alpha=0.07, beta=0.07))
    results.append(r)

    # no-incompat: inject query_op but γ=0 (has query_op, but τ doesn't use it)
    cache_qi = load_warmup(warmup_path, enc, decomp, inject_query_op=True)
    r = run_variant("no-incompat (query_op set, γ=0)", cache_qi, enc, decomp,
                    make_v5_lookup(alpha=0.07, beta=0.07))
    results.append(r)

    # full: inject query_op + enable γ=0.06
    def make_v5_struct_lookup():
        def fn(cache, sub_goals, q_emb, query, d):
            from attrhc.cache.tier2_lookup_v5 import lookup_tier2_v5
            t2 = lookup_tier2_v5(
                cache, sub_goals, q_emb, query,
                alpha=0.07, beta=0.07, gamma=0.06,
                tau_base=0.85, tau_min=0.75, tau_max=0.97,
                test_content_tokens=set(d.content_tokens),
            )
            return t2.state == LookupState.ALL
        return fn

    r = run_variant("full (query_op set, γ=0.06)", cache_qi, enc, decomp,
                    make_v5_struct_lookup())
    results.append(r)

    return results


def run_A12(cache, enc, decomp) -> list[dict]:
    """A12: Three-strategy comparison."""
    variants = [
        ("adaptive_v5",    make_v5_lookup(alpha=0.07, beta=0.07)),
        ("static-0.85",    make_static_lookup(0.85)),
        ("adaptive-legacy", make_legacy_lookup()),
    ]
    return [run_variant(name, cache, enc, decomp, fn) for name, fn in variants]


def run_A13(cache, enc, decomp) -> list[dict]:
    """A13: τ component ablation (α/β kill)."""
    variants = [
        ("full",     make_v5_lookup(alpha=0.07, beta=0.07)),
        ("no-alpha", make_v5_lookup(alpha=0.00, beta=0.07)),
        ("no-beta",  make_v5_lookup(alpha=0.07, beta=0.00)),
        ("no-both",  make_v5_lookup(alpha=0.00, beta=0.00)),
    ]
    return [run_variant(name, cache, enc, decomp, fn) for name, fn in variants]


def run_P11(cache, enc, decomp) -> list[dict]:
    """P11: Alpha sweep (fix beta=0.07)."""
    alphas = [0.0, 0.03, 0.05, 0.07, 0.10, 0.15]
    return [
        run_variant(f"alpha={a:.2f}", cache, enc, decomp, make_v5_lookup(alpha=a, beta=0.07))
        for a in alphas
    ]


def run_P12(cache, enc, decomp) -> list[dict]:
    """P12: Beta sweep (fix alpha=0.07)."""
    betas = [0.0, 0.03, 0.05, 0.07, 0.10, 0.15]
    return [
        run_variant(f"beta={b:.2f}", cache, enc, decomp, make_v5_lookup(alpha=0.07, beta=b))
        for b in betas
    ]


def run_P13(cache, enc, decomp) -> list[dict]:
    """P13: tau_base sweep (fix alpha=0.07, beta=0.07)."""
    bases = [0.75, 0.80, 0.85, 0.90]
    return [
        run_variant(f"tau_base={tb:.2f}", cache, enc, decomp,
                    make_v5_lookup(alpha=0.07, beta=0.07, tau_base=tb))
        for tb in bases
    ]


def run_P14(cache, enc, decomp) -> list[dict]:
    """P14: (tau_min, tau_max) clip bounds sweep."""
    bounds = [(0.70, 1.00), (0.75, 0.97), (0.80, 0.95), (0.85, 0.92)]
    return [
        run_variant(f"clip=({lo},{hi})", cache, enc, decomp,
                    make_v5_lookup(alpha=0.07, beta=0.07, tau_min=lo, tau_max=hi))
        for lo, hi in bounds
    ]


def run_A15(cache, enc, decomp) -> list[dict]:
    """A15: Predicate check C1.5 ablation.

    with-C1.5: all checks enabled (production default, C1.5 active)
    without-C1.5: all checks EXCEPT C1.5
    """
    all_checks = {"C1.1", "C1.2", "C1.3", "C1.4", "C1.5", "C1.6"}
    no_c15 = {"C1.1", "C1.2", "C1.3", "C1.4", "C1.6"}
    variants = [
        ("with-C1.5 (v5)",    make_v5_lookup(enabled_checks=all_checks)),
        ("without-C1.5 (v5)", make_v5_lookup(enabled_checks=no_c15)),
        ("with-C1.5 (static)",    make_static_lookup(enabled_checks=all_checks)),
        ("without-C1.5 (static)", make_static_lookup(enabled_checks=no_c15)),
    ]
    return [run_variant(name, cache, enc, decomp, fn) for name, fn in variants]


def run_A16(cache, enc, decomp) -> list[dict]:
    """A16: Tier-1 six-check incremental ablation.

    Cumulative check addition: start from C1.1+C1.2, then add one at a time.
    C1.5 is excluded from the cumulative path (A15 showed it is net-negative
    due to spaCy POS tagging issues); the production path uses C1.1–C1.4+C1.6.
    """
    check_sets = [
        ("C1.1+C1.2",              {"C1.1", "C1.2"}),
        ("C1.1-C1.3",              {"C1.1", "C1.2", "C1.3"}),
        ("C1.1-C1.4",              {"C1.1", "C1.2", "C1.3", "C1.4"}),
        ("C1.1-C1.4+C1.6 (prod)", {"C1.1", "C1.2", "C1.3", "C1.4", "C1.6"}),
    ]
    return [
        run_variant(name, cache, enc, decomp, make_v5_lookup(enabled_checks=checks))
        for name, checks in check_sets
    ]


def run_A17(cache, enc, decomp) -> list[dict]:
    """A17: Domain Volatility V(e) prior perturbation.

    Tests robustness of the volatility scoring function by comparing:
    - default: current _domain_volatility (financial=0.8, deictic=0.6, person=0.5...)
    - uniform-0.5: all entries get V(e)=0.5 regardless of domain
    - binary: financial→0.8, everything else→0.2
    - no-volatility: V(e)=0 (β term disabled via override)
    """
    from attrhc.cache.tier2_lookup_v5 import lookup_tier2_v5
    from attrhc.cache.tau_v5 import _domain_volatility as _dv_default

    def make_volatility_lookup(v_override=None):
        def fn(cache, sub_goals, q_emb, query, d):
            import attrhc.cache.tau_v5 as _tau_mod
            if v_override is not None:
                _orig = _tau_mod._domain_volatility
                _tau_mod._domain_volatility = lambda e: v_override(e)
            try:
                t2 = lookup_tier2_v5(
                    cache, sub_goals, q_emb, query,
                    alpha=0.07, beta=0.07,
                    tau_base=0.85, tau_min=0.75, tau_max=0.97,
                    test_content_tokens=set(d.content_tokens),
                )
                return t2.state == LookupState.ALL
            finally:
                if v_override is not None:
                    _tau_mod._domain_volatility = _orig
        return fn

    def _uniform(e): return 0.5
    def _binary(e):
        q = e.query.lower()
        from attrhc.cache.tau_v5 import _FINANCIAL_KEYWORDS
        return 0.8 if any(kw in q for kw in _FINANCIAL_KEYWORDS) else 0.2
    def _zero(e): return 0.0

    variants = [
        ("default-prior",   make_volatility_lookup(None)),
        ("uniform-0.5",     make_volatility_lookup(_uniform)),
        ("binary",          make_volatility_lookup(_binary)),
        ("no-volatility",   make_volatility_lookup(_zero)),
    ]
    return [run_variant(name, cache, enc, decomp, fn) for name, fn in variants]


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", required=True,
                    choices=["A12", "A13", "A14", "A15", "A16", "A17",
                             "P11", "P12", "P13", "P14"])
    ap.add_argument("--warmup",   default=WARMUP)
    ap.add_argument("--threshold", type=float, default=0.85)
    args = ap.parse_args()

    print(f"Loading encoder…", flush=True)
    t0 = time.time()
    enc = TextEncoder(model_name=ENCODER_MODEL)
    decomp = RuleBasedDecomposer()
    print(f"  done ({time.time()-t0:.1f}s)", flush=True)

    print("Loading warmup cache…", flush=True)
    t1 = time.time()
    cache = load_warmup(args.warmup, enc, decomp)
    print(f"  {len(cache.entries)} entries ({time.time()-t1:.1f}s)", flush=True)

    if args.ablation == "A14":
        results = run_A14(enc, decomp, args.warmup)
    else:
        fn_map = {
            "A12": run_A12, "A13": run_A13, "A15": run_A15, "A16": run_A16, "A17": run_A17,
            "P11": run_P11, "P12": run_P12, "P13": run_P13, "P14": run_P14,
        }
        results = fn_map[args.ablation](cache, enc, decomp)

    print(f"\n{'='*60}")
    print(f"=== {args.ablation} Summary ===")
    print(f"{'='*60}")
    header = f"{'Variant':<20} {'EHR':>8} {'para':>6} {'hchn_FP':>8} {'hn_FP':>6}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['variant']:<20} {r['ehr']:>+8.4f} {r['para']:>6.3f} {r['hchn_fp']:>8.3f} {r['hn_fp']:>6.3f}")

    return results


if __name__ == "__main__":
    main()
