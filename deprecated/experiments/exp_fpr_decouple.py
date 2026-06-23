"""EXP-N-FPR-Decouple — FPR_AEJ vs FPR_EM consistency check (REVIEW W7).

Goal: rule out circularity in AEJ-as-FPR-oracle.  On a 100-query uniform
sample of CRAG balanced test set, compute both:
  - FPR_AEJ : fraction of cache hits where AEJ returns (correct=False)
  - FPR_EM  : fraction of cache hits where EM(cached_answer, gold)=0

Then report Jaccard(AEJ_wrong_set, EM_wrong_set) and |FPR_AEJ − FPR_EM|.

This is purely no-LLM: the cached answer is the gold warmup answer for the
matched warmup entry; EM is compared against the *test* query's gold answer.
No generation step needed.

Systems evaluated (historical W7 setup):
  attrsc_static, attrsc_adaptive, gptcache_on, vcache_static

Usage:
    python -m deprecated.experiments.exp_fpr_decouple \\
        --crag-dir cache/crag_balanced \\
        --warmup cache/crag_balanced/warmup.jsonl \\
        --n-sample 100 \\
        --seed 42 \\
        --out results/exp_fpr_decouple

Output: results/exp_fpr_decouple/summary.json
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

from attrhc.cache.attrhc import AttrSC, LookupState
from attrhc.cache import AttrPayload
from attrhc.cache.entry import CacheEntry
from attrhc.cache.skyline.typed_skyline import _parse_iso_to_ts
from attrhc.cache.tier2_lookup_v5 import lookup_tier2_v5
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.decompose.schema import (
    AttrType, EntitySubGoal, GeoSubGoal, NumericSubGoal, TimeSubGoal,
)
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.metrics import exact_match, f1_score
from attrhc.utils import set_seed

log = logging.getLogger("exp_fpr_decouple")

ENCODER_MODEL = "BAAI/bge-base-en-v1.5"

# ── Entry builder (same as run_ablations_v5.py) ─────────────────────────────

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


# ── Warmup loader ────────────────────────────────────────────────────────────

def _load_warmup(path: str, enc: TextEncoder, decomp: RuleBasedDecomposer) -> AttrSC:
    cache = AttrSC(max_capacity=500)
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
        entry = _build_entry(q, a, q_emb, d, enc)
        cache.insert(entry)
    return cache


# ── AEJ-based FP check ───────────────────────────────────────────────────────

def _aej_is_wrong(cached_answer: str, retrieved_docs: list[str], sub_goals: list) -> bool:
    from attrhc.cache.aej import AttributeEnhancedJudge
    aej = AttributeEnhancedJudge()
    correct, _ = aej.judge(
        cached_answer=cached_answer,
        retrieved_docs=retrieved_docs,
        sub_goals=sub_goals,
    )
    return not correct


# ── Per-system lookup functions ──────────────────────────────────────────────

def _make_attrsc_static_lookup(cache: AttrSC, threshold: float = 0.85):
    def fn(sub_goals, q_emb, decomp):
        result = cache.lookup_two_tier(
            sub_goals, q_emb,
            cosine_threshold=threshold,
            test_content_tokens=set(decomp.content_tokens),
        )
        if result.state.value == "all" and result.chosen_entries:
            return result.chosen_entries[0]
        return None
    return fn


def _make_attrhc_v5_lookup(cache: AttrSC):
    def fn(sub_goals, q_emb, decomp):
        t2 = lookup_tier2_v5(
            cache, sub_goals, q_emb, "",
            alpha=0.07, beta=0.07,
            tau_base=0.85, tau_min=0.75, tau_max=0.97,
            test_content_tokens=set(decomp.content_tokens),
        )
        if t2.state == LookupState.ALL:
            return t2.entry
        return None
    return fn


def _make_gptcache_lookup(cache: AttrSC, threshold: float = 0.85):
    """GPTCache-like: pure cosine without typed hard gate."""
    def fn(sub_goals, q_emb, decomp):
        # Tier-2 only: find nearest by cosine, ignore Tier-1 typed checks.
        best_entry = None
        best_score = -1.0
        for entry in cache.entries.values():
            emb = entry.query_embedding
            if emb is None:
                continue
            cos = float(np.dot(q_emb, emb) / (np.linalg.norm(q_emb) * np.linalg.norm(emb) + 1e-9))
            if cos >= threshold and cos > best_score:
                best_score = cos
                best_entry = entry
        return best_entry
    return fn


def _make_vcache_lookup(cache: AttrSC, threshold: float = 0.85):
    """vCache-like: cosine-only, same as GPTCache for this FPR comparison."""
    return _make_gptcache_lookup(cache, threshold)


# ── Main evaluation loop ─────────────────────────────────────────────────────

def _evaluate_system(
    name: str,
    lookup_fn,
    test_examples: list[dict],
    enc: TextEncoder,
    decomp: RuleBasedDecomposer,
) -> dict:
    """Return per-system FPR stats."""
    total = len(test_examples)
    hits = 0
    aej_wrong_ids: set[int] = set()
    em_wrong_ids: set[int] = set()

    all_embs = enc.encode([ex["q"] for ex in test_examples])
    all_decomps = [decomp(ex["q"]) for ex in test_examples]

    t0 = time.time()
    for i, (ex, q_emb, d) in enumerate(zip(test_examples, all_embs, all_decomps)):
        matched_entry = lookup_fn(d.sub_goals, q_emb, d)
        if matched_entry is None:
            continue
        hits += 1

        # FPR_EM: compare cached entry answer vs test gold answers.
        gold = ex.get("answers") or []
        cached_ans = matched_entry.answer or ""
        em = exact_match(cached_ans, gold) if gold else 0.0
        if em == 0.0:
            em_wrong_ids.add(i)

        # FPR_AEJ: AEJ judge on cached answer vs (no retrieved docs, sub_goals).
        # We pass empty docs because AEJ's entity/keyword check works on the
        # cached answer vs sub_goals directly (docs are optional evidence).
        aej_wrong = _aej_is_wrong(cached_ans, [], d.sub_goals)
        if aej_wrong:
            aej_wrong_ids.add(i)

    elapsed = time.time() - t0
    fpr_aej = len(aej_wrong_ids) / hits if hits else 0.0
    fpr_em = len(em_wrong_ids) / hits if hits else 0.0

    hit_rate = hits / total if total else 0.0
    jaccard = (
        len(aej_wrong_ids & em_wrong_ids) / len(aej_wrong_ids | em_wrong_ids)
        if (aej_wrong_ids | em_wrong_ids)
        else 1.0
    )
    delta = abs(fpr_aej - fpr_em)

    log.info(
        "[%s] hits=%d/%d  FPR_AEJ=%.3f  FPR_EM=%.3f  Jaccard=%.3f  |Δ|=%.3f  (%.1fs)",
        name, hits, total, fpr_aej, fpr_em, jaccard, delta, elapsed,
    )
    return {
        "system": name,
        "n_sample": total,
        "hits": hits,
        "hit_rate": round(hit_rate, 4),
        "fpr_aej": round(fpr_aej, 4),
        "fpr_em": round(fpr_em, 4),
        "aej_wrong_n": len(aej_wrong_ids),
        "em_wrong_n": len(em_wrong_ids),
        "jaccard": round(jaccard, 4),
        "abs_delta": round(delta, 4),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-N-FPR-Decouple: FPR_AEJ vs FPR_EM")
    p.add_argument("--crag-dir", default="cache/crag_balanced")
    p.add_argument("--warmup", default="cache/crag_balanced/warmup.jsonl")
    p.add_argument("--n-sample", type=int, default=100,
                   help="Number of test queries to sample uniformly")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/exp_fpr_decouple")
    p.add_argument("--threshold", type=float, default=0.85)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading encoder …")
    enc = TextEncoder(model_name=ENCODER_MODEL)
    decomp = RuleBasedDecomposer()

    log.info("Loading warmup cache …")
    cache = _load_warmup(args.warmup, enc, decomp)
    log.info("  %d entries", len(cache.entries))

    # Load and sample test examples (paraphrase + hard_neg + novel).
    crag_dir = Path(args.crag_dir)
    v2_test_dir = Path("cache/crag_balanced_v2/test")
    test_examples: list[dict] = []
    for fname in ["test_paraphrase.jsonl", "test_hn.jsonl", "test_novel.jsonl"]:
        path = v2_test_dir / fname
        if not path.exists():
            path = crag_dir / "test" / fname
        if not path.exists():
            path = crag_dir / fname
        if not path.exists():
            log.warning("Skipping missing file: %s", path)
            continue
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                q = row.get("q") or row.get("question", "")
                if q:
                    test_examples.append({
                        "q": q,
                        "answers": row.get("answers", []),
                        "type": row.get("type", fname.replace(".jsonl", "")),
                    })

    # Also include high-cos hard negs.
    for fname in ["v7_test.jsonl"]:
        path = crag_dir / fname
        if path.exists():
            with open(path) as f:
                for line in f:
                    row = json.loads(line)
                    q = row.get("question") or row.get("q", "")
                    if q:
                        test_examples.append({
                            "q": q,
                            "answers": row.get("answers", []),
                            "type": "high_cos_hn",
                        })

    if not test_examples:
        raise RuntimeError(f"No test examples found in {crag_dir}")

    # Uniform sample.
    n = min(args.n_sample, len(test_examples))
    sampled = random.sample(test_examples, n)
    log.info("Sampled %d/%d test examples", n, len(test_examples))

    # Build per-system lookup functions.
    systems = [
        ("attrsc_static",     _make_attrsc_static_lookup(cache, args.threshold)),
        ("attrsc_adaptive",    _make_attrhc_v5_lookup(cache)),
        ("gptcache_on",       _make_gptcache_lookup(cache, args.threshold)),
        ("vcache_static",     _make_vcache_lookup(cache, args.threshold)),
    ]

    results = []
    for name, fn in systems:
        r = _evaluate_system(name, fn, sampled, enc, decomp)
        results.append(r)

    # Summary table.
    print(f"\n{'='*70}")
    print("EXP-N-FPR-Decouple Summary")
    print(f"{'='*70}")
    print(f"{'System':<22} {'hits':>5} {'HR':>6} {'FPR_AEJ':>8} {'FPR_EM':>7} {'Jaccard':>8} {'|Δ|':>6}")
    print("-" * 70)
    for r in results:
        print(
            f"{r['system']:<22} {r['hits']:>5} {r['hit_rate']:>6.3f} "
            f"{r['fpr_aej']:>8.3f} {r['fpr_em']:>7.3f} {r['jaccard']:>8.3f} {r['abs_delta']:>6.3f}"
        )

    summary = {
        "n_sample": n,
        "seed": args.seed,
        "threshold": args.threshold,
        "systems": results,
    }
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    log.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
