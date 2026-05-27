# experiments/exp_motive_fp.py
"""Motivation Experiment: Semantic cache attribute false positive analysis (Claim 3b).

For each test query, finds the best-matching cached entry by cosine similarity
(regardless of threshold). When the cached answer is wrong (F1 < 0.5), classifies
WHY it's wrong: TIME mismatch (different year/date), NUMERIC mismatch (different
count/value), ENTITY mismatch (different named entity), or SEMANTIC (no clear
attribute difference).

Key finding expected: for cosine > 0.85 pairs, TIME and NUMERIC mismatches are
the dominant cause of false positives — demonstrating that semantic similarity
cannot distinguish attribute-level differences.

Example false positive:
  Cached:  "Who won the Oscar for Best Picture in 2019?" → "Green Book"
  Test:    "Who won the Oscar for Best Picture in 2020?" → "Parasite"
  Cosine:  0.9058  →  threshold=0.85 triggers cache hit  →  wrong answer

Usage:
    python -m experiments.exp_motive_fp \\
        --dataset hotpotqa --limit 1000 --warmup 300 \\
        --threshold 0.85 --capacity 2000 \\
        --out results/motive_fp
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections import defaultdict
from pathlib import Path

from attrhc.metrics import f1_score
from attrhc.utils import ensure_dir, set_seed
from data_pipeline.common import build_loader, take

from experiments.gptcache_wrapper import GPTCacheWrapper

log = logging.getLogger("exp_motive_fp")

# cosine buckets for reporting
BUCKETS = [
    ("[0.00, 0.70)", 0.00, 0.70),
    ("[0.70, 0.80)", 0.70, 0.80),
    ("[0.80, 0.85)", 0.80, 0.85),
    ("[0.85, 0.90)", 0.85, 0.90),
    ("[0.90, 0.95)", 0.90, 0.95),
    ("[0.95, 1.00]", 0.95, 1.01),
]

_YEAR_RE = re.compile(r"\b(1[0-9]{3}|2[0-9]{3})\b")
_NUM_RE = re.compile(r"\b\d+\b")


def _get_nlp():
    import spacy
    return spacy.load("en_core_web_sm")


def classify_mismatch(q_test: str, q_cached: str, nlp) -> str:
    """Classify the dominant attribute difference between a false positive pair.

    Returns one of: "TIME", "NUMERIC", "ENTITY", "SEMANTIC".
    Priority: TIME > NUMERIC > ENTITY > SEMANTIC.
    """
    years_test = set(_YEAR_RE.findall(q_test))
    years_cached = set(_YEAR_RE.findall(q_cached))
    if years_test and years_cached and years_test != years_cached:
        return "TIME"
    if (years_test and not years_cached) or (not years_test and years_cached):
        return "TIME"

    nums_test = set(_NUM_RE.findall(q_test)) - years_test
    nums_cached = set(_NUM_RE.findall(q_cached)) - years_cached
    if nums_test and nums_cached and nums_test != nums_cached:
        return "NUMERIC"

    doc_test = nlp(q_test)
    doc_cached = nlp(q_cached)
    ents_test = {e.text.lower() for e in doc_test.ents
                 if e.label_ in {"PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "PRODUCT", "EVENT", "NORP"}}
    ents_cached = {e.text.lower() for e in doc_cached.ents
                   if e.label_ in {"PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "PRODUCT", "EVENT", "NORP"}}
    if ents_test != ents_cached and len(ents_test ^ ents_cached) >= 1:
        return "ENTITY"

    return "SEMANTIC"


def run_fp_analysis(
    dataset: str,
    limit: int,
    warmup: int,
    capacity: int,
    threshold: float,
    seed: int = 42,
    max_samples_per_bucket: int = 5,
) -> tuple[list[dict], dict]:
    """Run false positive analysis. Returns (per_query_rows, bucket_summary)."""
    set_seed(seed)
    loader = build_loader(dataset)
    examples = list(take(loader(), limit))
    random.shuffle(examples)
    warmup_examples = examples[:warmup]
    test_examples = examples[warmup:]

    nlp = _get_nlp()

    cache = GPTCacheWrapper(capacity=capacity, threshold=threshold)
    for ex in warmup_examples:
        cache.insert(ex.question, ex.answers[0])
    log.info("Cache warmed with %d entries (capacity=%d)", cache.size, capacity)

    rows: list[dict] = []
    sample_fps: dict[str, list[dict]] = defaultdict(list)  # bucket_label → sample pairs

    for ex in test_examples:
        match = cache.best_match(ex.question)
        if match is None:
            continue
        cached_answer, cosine, matched_question = match

        gold = ex.answers
        hit_f1 = f1_score(cached_answer, gold)
        would_be_hit = cosine >= threshold
        is_fp = would_be_hit and hit_f1 < 0.5

        mismatch = "N/A"
        if is_fp:
            mismatch = classify_mismatch(ex.question, matched_question, nlp)

        bucket_label = next(
            (label for label, lo, hi in BUCKETS if lo <= cosine < hi),
            "[0.95, 1.00]",
        )
        rows.append({
            "qid": ex.qid,
            "question": ex.question,
            "gold": ex.answers[0],
            "matched_question": matched_question,
            "cached_answer": cached_answer,
            "cosine": round(float(cosine), 4),
            "bucket": bucket_label,
            "would_be_hit": would_be_hit,
            "hit_f1": round(hit_f1, 4),
            "is_fp": is_fp,
            "mismatch_type": mismatch,
        })

        if is_fp and len(sample_fps[bucket_label]) < max_samples_per_bucket:
            sample_fps[bucket_label].append({
                "q_test": ex.question,
                "gold": ex.answers[0],
                "q_cached": matched_question,
                "cached_answer": cached_answer,
                "cosine": round(float(cosine), 4),
                "mismatch_type": mismatch,
            })

        if not would_be_hit:
            cache.insert(ex.question, ex.answers[0])  # online: write back on miss

    # Build bucket summary
    bucket_summary: dict[str, dict] = {}
    for label, lo, hi in BUCKETS:
        bucket_rows = [r for r in rows if r["bucket"] == label]
        would_be_hits = [r for r in bucket_rows if r["would_be_hit"]]
        fps = [r for r in bucket_rows if r["is_fp"]]
        if not would_be_hits:
            fp_rate = 0.0
            mismatch_dist: dict[str, int] = {}
        else:
            fp_rate = len(fps) / len(would_be_hits)
            mismatch_dist = defaultdict(int)
            for r in fps:
                mismatch_dist[r["mismatch_type"]] += 1
            mismatch_dist = dict(mismatch_dist)

        bucket_summary[label] = {
            "n_total": len(bucket_rows),
            "n_would_be_hit": len(would_be_hits),
            "n_fp": len(fps),
            "fp_rate": round(fp_rate, 4),
            "mismatch_dist": mismatch_dist,
            "sample_fps": sample_fps.get(label, []),
        }

    return rows, bucket_summary


def _print_fp_table(bucket_summary: dict) -> None:
    print(f"\n{'Bucket':>16} {'N_hit':>6} {'N_FP':>6} {'FP_rate':>8}  Mismatch breakdown")
    print("-" * 70)
    for label, s in bucket_summary.items():
        dist_str = "  ".join(f"{k}:{v}" for k, v in sorted(s["mismatch_dist"].items()))
        print(f"{label:>16} {s['n_would_be_hit']:>6d} {s['n_fp']:>6d} "
              f"{s['fp_rate']:>8.3f}  {dist_str or '-'}")

    print("\n── Sample false positive pairs ──")
    for label, s in bucket_summary.items():
        for pair in s["sample_fps"][:2]:
            print(f"  [{label}] cosine={pair['cosine']:.3f} type={pair['mismatch_type']}")
            print(f"    Q_test:   {pair['q_test'][:80]}")
            print(f"    Q_cached: {pair['q_cached'][:80]}")
            print(f"    cached_answer={pair['cached_answer']!r}  gold={pair['gold']!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Semantic cache attribute false positive analysis")
    p.add_argument("--dataset", required=True,
                   choices=["hotpotqa", "popqa", "timeqa", "triviaqa", "natural_questions"])
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--capacity", type=int, default=2000)
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/motive_fp")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    ensure_dir(Path(args.out))

    rows, bucket_summary = run_fp_analysis(
        dataset=args.dataset,
        limit=args.limit,
        warmup=args.warmup,
        capacity=args.capacity,
        threshold=args.threshold,
        seed=args.seed,
    )

    _print_fp_table(bucket_summary)

    base = f"{args.dataset}_cap{args.capacity}_thr{args.threshold:.2f}"
    (Path(args.out) / f"{base}_per_query.json").write_text(json.dumps(rows, indent=2))
    (Path(args.out) / f"{base}_summary.json").write_text(json.dumps(bucket_summary, indent=2))
    log.info("Results written to %s/%s_*.json", args.out, base)


if __name__ == "__main__":
    main()
