"""Generate paraphrases of CRAG warmup questions for the paraphrase test stratum.

Reads warmup.jsonl, generates n_per_question paraphrases per question via LLM,
writes paraphrases.jsonl in the format expected by gen_crag_warmup --merge.

Resumable: skips questions already fully generated on disk.

Usage:
    python -m experiments.gen_crag_paraphrase \
        --warmup cache/crag_balanced/warmup.jsonl \
        --out    cache/crag_balanced/paraphrases.jsonl \
        [--n-per-question 2] [--batch-size 10] \
        [--model gpt-4.1-mini] [--api-key-env OPENAI_API_KEY]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from attrhc.llm.openai_compat import OpenAICompat
from attrhc.utils.io import write_jsonl

log = logging.getLogger(__name__)

_PARA_SYSTEM = (
    "You are a question paraphrasing assistant. "
    "Rewrite the given question in different words while preserving its exact meaning. "
    "CRITICAL RULES: "
    "(1) All named entities — person names, organization names, place names, product names, "
    "and abbreviations — must appear EXACTLY as written in the original question. "
    "Do NOT expand abbreviations, do NOT rephrase proper nouns, do NOT add articles or modifiers. "
    "(2) Only rephrase the question structure and common words. "
    "Output ONLY the paraphrased questions, one per line, with no numbering, bullets, or extra text."
)

_PARA_TMPL = (
    "Original question: {question}\n\n"
    "Write {n} different paraphrases of this question. "
    "Each must ask for exactly the same information.\n"
    "Output exactly {n} lines, one paraphrase per line, no numbering or bullets."
)


def _generate_batch(llm: OpenAICompat, question: str, n: int) -> list[str]:
    prompt = _PARA_TMPL.format(question=question, n=n)
    resp = llm.generate(prompt, system=_PARA_SYSTEM, temperature=0.9, max_new_tokens=n * 40)
    lines = [ln.strip() for ln in resp.text.strip().splitlines() if ln.strip()]
    return lines[:n]


def _load_existing(path: Path) -> dict[str, int]:
    """Return {original_qid: count_already_written}."""
    counts: dict[str, int] = {}
    if not path.exists():
        return counts
    with path.open() as f:
        for line in f:
            try:
                obj = json.loads(line)
                qid = obj["original_qid"]
                counts[qid] = counts.get(qid, 0) + 1
            except Exception:
                continue
    return counts


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    warmup = [json.loads(l) for l in open(args.warmup)]
    log.info("Loaded %d warmup questions from %s", len(warmup), args.warmup)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_existing(out_path)
    already = sum(done.values())
    log.info("Already on disk: %d paraphrases across %d questions", already, len(done))

    llm = OpenAICompat(
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        temperature=0.9,
        max_new_tokens=args.batch_size * 40,
    )

    with out_path.open("a") as fout:
        for idx, row in enumerate(warmup):
            qid = row["qid"]
            already_n = done.get(qid, 0)
            need = args.n_per_question - already_n
            if need <= 0:
                log.info("[%d/%d] %s — already done", idx + 1, len(warmup), qid)
                continue

            log.info("[%d/%d] %s: %s", idx + 1, len(warmup), qid, row["question"][:70])

            remaining = need
            para_idx = already_n
            while remaining > 0:
                n_this = min(args.batch_size, remaining)
                paras: list[str] = []
                for attempt in range(3):
                    try:
                        paras = _generate_batch(llm, row["question"], n_this)
                        break
                    except Exception as exc:
                        log.warning("  attempt %d failed: %s", attempt + 1, exc)
                        time.sleep(2 ** attempt)

                for para in paras:
                    record = {
                        "qid": f"{qid}_para{para_idx}",
                        "question": para,
                        "answers": row["answers"],
                        "original_qid": qid,
                        "para_idx": para_idx,
                        "meta": row.get("meta", {}),
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    para_idx += 1

                remaining -= len(paras)
                fout.flush()

            log.info("  → wrote %d paraphrases", para_idx - already_n)

    final = _load_existing(out_path)
    total = sum(final.values())
    log.info("Done. %s: %d paraphrases across %d questions", out_path, total, len(final))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate CRAG warmup paraphrases")
    p.add_argument("--warmup",         default="cache/crag_balanced/warmup.jsonl")
    p.add_argument("--out",            default="cache/crag_balanced/paraphrases.jsonl")
    p.add_argument("--n-per-question", type=int, default=2,
                   help="Paraphrases per warmup question (200 * 2 = 400 total)")
    p.add_argument("--batch-size",     type=int, default=10,
                   help="Paraphrases per LLM call")
    p.add_argument("--model",          default="gpt-4.1-mini")
    p.add_argument("--base-url",       default="https://api.openai.com/v1")
    p.add_argument("--api-key-env",    default="OPENAI_API_KEY")
    main(p.parse_args())
