"""Generate stratified warmup + test sets from CRAG for AttrHC experiments.

Produces:
  cache/crag_balanced/warmup.jsonl     — gold-injected cache warmup questions
  cache/crag_balanced/test_no_para.jsonl — typed_hard_neg + novel strata
  (paraphrase stratum added separately by gen_crag_paraphrase.py)

Stratum design:
  warmup (default 200): simple + simple_w_condition, balanced across 5 domains
  typed_hard_neg (default 150): false_premise / simple_w_condition / comparison
                                 from same domain — no LLM needed
  novel (default 150): different domain from warmup, serves as negative control

Usage:
    python -m experiments.gen_crag_warmup \\
        --crag datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2 \\
        --out  cache/crag_balanced \\
        [--warmup 200] [--hard-neg 150] [--novel 150] [--seed 42]

    # After running gen_crag_paraphrase.py, merge paraphrases into final test.jsonl:
    python -m experiments.gen_crag_warmup --merge \\
        --no-para cache/crag_balanced/test_no_para.jsonl \\
        --para    cache/crag_balanced/paraphrases.jsonl \\
        --out     cache/crag_balanced/test.jsonl
"""
from __future__ import annotations

import argparse
import bz2
import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from attrhc.utils.io import write_jsonl

log = logging.getLogger(__name__)

WARMUP_TYPES: set[str] = {"simple", "simple_w_condition"}
HARD_NEG_TYPES: set[str] = {"false_premise", "simple_w_condition", "comparison", "aggregation"}
# Novel: question types with structurally different reasoning patterns — not paraphrases of simple
NOVEL_TYPES: set[str] = {"multi-hop", "set", "post-processing"}
DOMAINS: list[str] = ["finance", "movie", "open", "sports", "music"]


# ── Row conversion helpers ────────────────────────────────────────────────────

def _meta(row: dict) -> dict:
    return {k: row[k] for k in (
        "domain", "question_type", "static_or_dynamic", "split", "query_time"
    ) if k in row}


def _to_warmup_row(row: dict) -> dict:
    return {
        "qid": str(row["interaction_id"]),
        "question": row.get("query") or row.get("question") or "",
        "answers": [row.get("answer") or ""],
        "meta": _meta(row),
    }


def _to_test_row(
    row: dict,
    stratum: str,
    original_qid: str = "",
    hard_neg_type: str = "",
) -> dict:
    out: dict[str, Any] = {
        "qid": str(row["interaction_id"]),
        "question": row.get("query") or row.get("question") or "",
        "answers": [row.get("answer") or ""],
        "type": stratum,
        "original_qid": original_qid,
        "meta": _meta(row),
    }
    if hard_neg_type:
        out["hard_neg_type"] = hard_neg_type
    return out


def _hard_neg_type(question_type: str) -> str:
    if question_type == "false_premise":
        return "false_premise"
    if question_type == "simple_w_condition":
        return "condition_swap"
    return "comparison_neg"


# ── Main generation ────────────────────────────────────────────────────────────

def generate(args: argparse.Namespace) -> None:
    log.info("Loading CRAG rows from %s", args.crag)
    rows: list[dict] = []
    with bz2.open(args.crag, "rt", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    log.info("Loaded %d rows", len(rows))

    rng = random.Random(args.seed)

    # ── Warmup: simple + simple_w_condition, balanced by domain ──────────
    warmup_pool: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("question_type") in WARMUP_TYPES and r.get("answer"):
            warmup_pool[r["domain"]].append(r)

    per_domain = args.warmup // len(DOMAINS)
    remainder = args.warmup - per_domain * len(DOMAINS)

    warmup_rows: list[dict] = []
    for i, dom in enumerate(DOMAINS):
        pool = list(warmup_pool[dom])
        rng.shuffle(pool)
        n = per_domain + (1 if i < remainder else 0)
        warmup_rows.extend(pool[:n])

    warmup_qids = {r["interaction_id"] for r in warmup_rows}
    warmup_domains = {r["domain"] for r in warmup_rows}
    log.info("Warmup: %d questions across %d domains", len(warmup_rows), len(warmup_domains))

    # ── Typed hard negatives: same domain, not in warmup ─────────────────
    hard_neg_pool: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["interaction_id"] in warmup_qids:
            continue
        if r.get("question_type") in HARD_NEG_TYPES and r.get("answer"):
            hard_neg_pool[r["domain"]].append(r)

    per_domain_hn = args.hard_neg // len(DOMAINS)
    remainder_hn = args.hard_neg - per_domain_hn * len(DOMAINS)

    hard_neg_rows: list[dict] = []
    for i, dom in enumerate(DOMAINS):
        pool = list(hard_neg_pool[dom])
        rng.shuffle(pool)
        n = per_domain_hn + (1 if i < remainder_hn else 0)
        hard_neg_rows.extend(pool[:n])

    log.info("Typed hard neg: %d questions", len(hard_neg_rows))

    # ── Novel: structurally different question types (multi-hop/set/post-processing)
    # These require different reasoning paths, making them genuinely "novel" vs
    # warmup's simple factoid questions — regardless of domain.
    novel_pool = [
        r for r in rows
        if r["interaction_id"] not in warmup_qids
        and r.get("question_type") in NOVEL_TYPES
        and r.get("answer")
    ]
    rng.shuffle(novel_pool)
    novel_rows = novel_pool[:args.novel]
    log.info("Novel: %d questions (from %d candidates, types=%s)",
             len(novel_rows), len(novel_pool), NOVEL_TYPES)

    # ── Build output lists ────────────────────────────────────────────────
    warmup_out = [_to_warmup_row(r) for r in warmup_rows]

    test_out: list[dict] = []
    for r in hard_neg_rows:
        test_out.append(_to_test_row(
            r, "typed_hard_neg",
            hard_neg_type=_hard_neg_type(r.get("question_type", "")),
        ))
    for r in novel_rows:
        test_out.append(_to_test_row(r, "novel"))

    rng.shuffle(test_out)

    # ── Write outputs ─────────────────────────────────────────────────────
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(out_dir / "warmup.jsonl", warmup_out)
    write_jsonl(out_dir / "test_no_para.jsonl", test_out)

    log.info("Wrote warmup.jsonl (%d rows)", len(warmup_out))
    log.info("Wrote test_no_para.jsonl (%d rows: %d hard_neg + %d novel)",
             len(test_out), len(hard_neg_rows), len(novel_rows))
    log.info("Next: run gen_crag_paraphrase.py then --merge to add paraphrase stratum")

    # Print stratum summary
    hn_by_type: dict[str, int] = defaultdict(int)
    for r in hard_neg_rows:
        hn_by_type[r.get("question_type", "unknown")] += 1
    log.info("Hard neg breakdown: %s", dict(hn_by_type))


# ── Merge step (add paraphrases into final test.jsonl) ────────────────────────

def merge(args: argparse.Namespace) -> None:
    no_para = list(_read_jsonl(args.no_para))
    paras = list(_read_jsonl(args.para))

    # Paraphrases jsonl format: {qid, question, answers, original_qid, ...}
    para_rows = [
        {**r, "type": "paraphrase", "original_qid": r.get("original_qid", r.get("qid", ""))}
        for r in paras
    ]

    rng = random.Random(42)
    all_rows = no_para + para_rows
    rng.shuffle(all_rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, all_rows)

    counts = defaultdict(int)
    for r in all_rows:
        counts[r.get("type", "unknown")] += 1
    log.info("Merged test.jsonl: %d rows — %s", len(all_rows), dict(counts))


def _read_jsonl(path: str):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    p = argparse.ArgumentParser(description="Generate CRAG warmup + test sets")
    p.add_argument("--crag", default="datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2")
    p.add_argument("--out", default="cache/crag_balanced",
                   help="Output directory (generate mode) or output file (merge mode)")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--hard-neg", type=int, default=150)
    p.add_argument("--novel", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    # Merge mode flags
    p.add_argument("--merge", action="store_true",
                   help="Merge paraphrase stratum into final test.jsonl")
    p.add_argument("--no-para", help="test_no_para.jsonl path (merge mode)")
    p.add_argument("--para", help="paraphrases.jsonl path (merge mode)")

    args = p.parse_args()

    if args.merge:
        if not args.no_para or not args.para:
            p.error("--merge requires --no-para and --para")
        merge(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
