"""Materialize the primary local MS MARCO cache-evaluation dataset.

Questions, answers, and passages are read from Hugging Face
``microsoft/ms_marco``. The paraphrase file is produced by
``scripts.generate_msmarco_paraphrases``.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections import defaultdict
from pathlib import Path

from data_pipeline.load_msmarco import HF_CONFIG, load_msmarco

log = logging.getLogger("prepare_msmarco")


def _template(question: str, words: int = 2) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", question.lower()).split()[:words])


def _load_paraphrases(path: Path) -> tuple[dict[str, dict], dict[str, list[tuple[int, str]]]]:
    warmup: dict[str, dict] = {}
    paraphrases: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            qid = str(row["original_qid"])
            warmup.setdefault(qid, {
                "question": row["original_question"],
                "answers": row["answers"],
                "contexts": row.get("contexts", []),
            })
            paraphrases[qid].append((int(row["para_idx"]), row["paraphrase"]))
    for rows in paraphrases.values():
        rows.sort(key=lambda item: item[0])
    return warmup, dict(paraphrases)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the local MS MARCO workload")
    parser.add_argument("--paraphrase-file", default="cache/ms_marco/paraphrases.jsonl")
    parser.add_argument("--hf-cache-dir", default="cache/ms_marco/huggingface")
    parser.add_argument("--config", default=HF_CONFIG)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--n-paraphrase-per-q", type=int, default=2)
    parser.add_argument("--n-hard-neg", type=int, default=150)
    parser.add_argument("--n-novel", type=int, default=150)
    parser.add_argument("--max-scan", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="cache/ms_marco")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    paraphrase_path = Path(args.paraphrase_file)
    if not paraphrase_path.is_file():
        raise FileNotFoundError(
            f"Missing {paraphrase_path}; run python -m scripts.generate_msmarco_paraphrases first"
        )

    randomizer = random.Random(args.seed)
    warmup, paraphrases = _load_paraphrases(paraphrase_path)
    warmup_qids = set(warmup)
    warmup_templates = {_template(row["question"]) for row in warmup.values()}

    hard_negative_pool = []
    novel_pool = []
    for scanned, example in enumerate(load_msmarco(
        path=args.hf_cache_dir,
        split=args.split,
        config=args.config,
    ), start=1):
        if scanned > args.max_scan:
            break
        if example.qid in warmup_qids or not example.answers:
            continue
        target = hard_negative_pool if _template(example.question) in warmup_templates else novel_pool
        target.append(example)

    if len(hard_negative_pool) < args.n_hard_neg or len(novel_pool) < args.n_novel:
        raise RuntimeError(
            "Insufficient MS MARCO candidates; increase --max-scan "
            f"(hard negatives={len(hard_negative_pool)}, novel={len(novel_pool)})"
        )

    hard_negatives = randomizer.sample(hard_negative_pool, args.n_hard_neg)
    novels = randomizer.sample(novel_pool, args.n_novel)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)

    with (output / "warmup.jsonl").open("w") as sink:
        for qid, row in warmup.items():
            sink.write(json.dumps({"qid": qid, **row}, ensure_ascii=False) + "\n")

    with (output / "test.jsonl").open("w") as sink:
        for qid, source in warmup.items():
            for para_index, (_, question) in enumerate(
                paraphrases.get(qid, [])[: args.n_paraphrase_per_q]
            ):
                sink.write(json.dumps({
                    "qid": f"{qid}_para_{para_index}",
                    "question": question,
                    "answers": source["answers"],
                    "contexts": source["contexts"],
                    "type": "paraphrase",
                    "original_qid": qid,
                }, ensure_ascii=False) + "\n")
        for example in hard_negatives:
            sink.write(json.dumps({
                "qid": f"{example.qid}_hn",
                "question": example.question,
                "answers": example.answers,
                "contexts": example.contexts,
                "type": "hard_negative",
                "original_qid": example.qid,
                "template": _template(example.question),
            }, ensure_ascii=False) + "\n")
        for example in novels:
            sink.write(json.dumps({
                "qid": f"{example.qid}_nov",
                "question": example.question,
                "answers": example.answers,
                "contexts": example.contexts,
                "type": "novel",
                "original_qid": example.qid,
            }, ensure_ascii=False) + "\n")

    log.info("Wrote %s and %s", output / "warmup.jsonl", output / "test.jsonl")


if __name__ == "__main__":
    main()
