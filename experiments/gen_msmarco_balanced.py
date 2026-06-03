"""Build MS MARCO Balanced evaluation dataset.

Constructs a 500-query test set with three strata:
  - paraphrase (200): first 2 paraphrases per warmup question, reused from existing file
  - hard_negative (150): same 2-word template prefix as a warmup question, different content
  - novel (150): no 2-word template overlap with any warmup question

Warmup: 100 original MS MARCO questions (same as msmarco_repeat_100x400.jsonl).

Usage:
    python -m experiments.gen_msmarco_balanced \\
        --paraphrase-file cache/msmarco_repeat_100x400.jsonl \\
        --n-hard-neg 150 --n-novel 150 \\
        --out-dir cache/msmarco_balanced
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections import defaultdict
from pathlib import Path

from data_pipeline.common import QAExample, build_loader

log = logging.getLogger("gen_msmarco_balanced")


def _tmpl(question: str, n: int = 2) -> str:
    """First n lowercased, punctuation-stripped words of question."""
    words = re.sub(r"[^\w\s]", " ", question.lower()).split()
    return " ".join(words[:n])


def _load_warmup_and_paraphrases(
    paraphrase_file: str,
) -> tuple[dict[str, dict], dict[str, list[tuple[int, str]]]]:
    """Return (warmup_by_qid, paras_by_qid).

    warmup_by_qid:  qid → {"question": str, "answers": list[str]}
    paras_by_qid:   qid → sorted list of (para_idx, paraphrase_text)
    """
    warmup_by_qid: dict[str, dict] = {}
    paras_by_qid: dict[str, list] = defaultdict(list)

    with open(paraphrase_file) as f:
        for line in f:
            r = json.loads(line)
            qid = r["original_qid"]
            if qid not in warmup_by_qid:
                warmup_by_qid[qid] = {
                    "question": r["original_question"],
                    "answers": r["answers"],
                }
            paras_by_qid[qid].append((r["para_idx"], r["paraphrase"]))

    for qid in paras_by_qid:
        paras_by_qid[qid].sort(key=lambda x: x[0])

    return warmup_by_qid, dict(paras_by_qid)


def _scan_candidates(
    warmup_qid_set: set[str],
    warmup_tmpls: set[str],
    split: str = "validation",
    max_scan: int = 5000,
) -> tuple[list[QAExample], list[QAExample]]:
    """Scan MS MARCO for hard_neg and novel candidates.

    Returns (hard_neg_pool, novel_pool).
    """
    loader = build_loader("msmarco")
    hard_neg_pool: list[QAExample] = []
    novel_pool: list[QAExample] = []
    scanned = 0

    for ex in loader(split=split):
        if scanned >= max_scan:
            break
        scanned += 1

        if ex.qid in warmup_qid_set:
            continue
        if not ex.answers:
            continue

        t = _tmpl(ex.question)
        if t in warmup_tmpls:
            hard_neg_pool.append(ex)
        else:
            novel_pool.append(ex)

    log.info(
        "Scanned %d candidates: hard_neg_pool=%d novel_pool=%d",
        scanned, len(hard_neg_pool), len(novel_pool),
    )
    return hard_neg_pool, novel_pool


def build_dataset(
    paraphrase_file: str,
    n_paraphrase_per_q: int = 2,
    n_hard_neg: int = 150,
    n_novel: int = 150,
    split: str = "validation",
    seed: int = 42,
    out_dir: str = "cache/msmarco_balanced",
    max_scan: int = 5000,
) -> None:
    random.seed(seed)

    warmup_by_qid, paras_by_qid = _load_warmup_and_paraphrases(paraphrase_file)
    warmup_qids = list(warmup_by_qid.keys())
    warmup_qid_set = set(warmup_qids)
    warmup_tmpls = {_tmpl(warmup_by_qid[q]["question"]) for q in warmup_qids}

    log.info(
        "Warmup: %d questions, %d distinct 2-word templates",
        len(warmup_qids), len(warmup_tmpls),
    )

    hard_neg_pool, novel_pool = _scan_candidates(
        warmup_qid_set, warmup_tmpls, split=split, max_scan=max_scan
    )

    if len(hard_neg_pool) < n_hard_neg:
        log.warning(
            "Hard neg pool only has %d examples (needed %d). Using all available.",
            len(hard_neg_pool), n_hard_neg,
        )
    if len(novel_pool) < n_novel:
        log.warning(
            "Novel pool only has %d examples (needed %d). Using all available.",
            len(novel_pool), n_novel,
        )

    hard_negs = random.sample(hard_neg_pool, min(n_hard_neg, len(hard_neg_pool)))
    novels = random.sample(novel_pool, min(n_novel, len(novel_pool)))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Write warmup
    with (out / "warmup.jsonl").open("w") as f:
        for qid in warmup_qids:
            w = warmup_by_qid[qid]
            f.write(json.dumps({
                "qid": qid,
                "question": w["question"],
                "answers": w["answers"],
            }, ensure_ascii=False) + "\n")
    log.info("Wrote %d warmup entries to %s/warmup.jsonl", len(warmup_qids), out)

    # Write test
    n_para = n_hn = n_nov = 0
    with (out / "test.jsonl").open("w") as f:
        # Paraphrase stratum
        for qid in warmup_qids:
            paras = paras_by_qid.get(qid, [])
            for idx, (_, para_text) in enumerate(paras[:n_paraphrase_per_q]):
                f.write(json.dumps({
                    "qid": f"{qid}_para_{idx}",
                    "question": para_text,
                    "answers": warmup_by_qid[qid]["answers"],
                    "type": "paraphrase",
                    "original_qid": qid,
                }, ensure_ascii=False) + "\n")
                n_para += 1

        # Hard negative stratum
        for ex in hard_negs:
            f.write(json.dumps({
                "qid": f"{ex.qid}_hn",
                "question": ex.question,
                "answers": ex.answers,
                "type": "hard_negative",
                "original_qid": ex.qid,
                "template": _tmpl(ex.question),
            }, ensure_ascii=False) + "\n")
            n_hn += 1

        # Novel stratum
        for ex in novels:
            f.write(json.dumps({
                "qid": f"{ex.qid}_nov",
                "question": ex.question,
                "answers": ex.answers,
                "type": "novel",
                "original_qid": ex.qid,
            }, ensure_ascii=False) + "\n")
            n_nov += 1

    total = n_para + n_hn + n_nov
    log.info(
        "Wrote test.jsonl: %d paraphrase + %d hard_neg + %d novel = %d total",
        n_para, n_hn, n_nov, total,
    )
    log.info("Output dir: %s", out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build MS MARCO Balanced dataset")
    p.add_argument("--paraphrase-file", default="cache/msmarco_repeat_100x400.jsonl")
    p.add_argument("--split", default="validation")
    p.add_argument("--n-paraphrase-per-q", type=int, default=2,
                   help="Paraphrases to take per warmup question (default 2 → 200 total)")
    p.add_argument("--n-hard-neg", type=int, default=150)
    p.add_argument("--n-novel", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-scan", type=int, default=5000,
                   help="Max MS MARCO rows to scan for candidates")
    p.add_argument("--out-dir", default="cache/msmarco_balanced")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    build_dataset(
        paraphrase_file=args.paraphrase_file,
        n_paraphrase_per_q=args.n_paraphrase_per_q,
        n_hard_neg=args.n_hard_neg,
        n_novel=args.n_novel,
        split=args.split,
        seed=args.seed,
        out_dir=args.out_dir,
        max_scan=args.max_scan,
    )


if __name__ == "__main__":
    main()
