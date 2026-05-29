"""Generate 400 paraphrases per question for the first 100 MS MARCO questions.

Saves to cache/msmarco_repeat_100x400.jsonl.
Resumable: on restart, skips questions whose paraphrases are already on disk.

Usage:
    python -m experiments.gen_msmarco_repeat \
        --backend openai_compat --model gpt-4.1-mini \
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \
        --n-questions 100 --n-paraphrases 400 --batch-size 20 \
        --out cache/msmarco_repeat_100x400.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from attrhc.llm.openai_compat import OpenAICompat
from attrhc.utils import ensure_dir
from data_pipeline.common import build_loader, take

log = logging.getLogger("gen_msmarco_repeat")

_PARA_SYSTEM = (
    "You are a question paraphrasing assistant. "
    "Rewrite the given question in different words while preserving its exact meaning. "
    "Output ONLY the paraphrased questions, one per line, with no numbering, bullets, or extra text."
)

_PARA_TMPL = """\
Original question: {question}

Write {n} different paraphrases of this question. Each paraphrase must ask for the same information.
Output exactly {n} lines, one paraphrase per line, no numbering or bullets."""


def _generate_batch(llm: OpenAICompat, question: str, n: int) -> list[str]:
    """Generate n paraphrases in one LLM call. Returns list of stripped non-empty strings."""
    prompt = _PARA_TMPL.format(question=question, n=n)
    resp = llm.generate(prompt, system=_PARA_SYSTEM, temperature=0.9, max_new_tokens=n * 30)
    lines = [ln.strip() for ln in resp.text.strip().splitlines() if ln.strip()]
    return lines[:n]  # cap at n in case model outputs more


def _load_existing(path: Path) -> dict[str, set[int]]:
    """Returns {original_qid: set_of_para_indices} already written to disk."""
    done: dict[str, set[int]] = {}
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            try:
                obj = json.loads(line)
                qid = obj["original_qid"]
                done.setdefault(qid, set()).add(obj["para_idx"])
            except Exception:
                continue
    return done


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate MS MARCO paraphrase subset")
    p.add_argument("--n-questions",   type=int, default=100)
    p.add_argument("--n-paraphrases", type=int, default=400)
    p.add_argument("--batch-size",    type=int, default=20,
                   help="Paraphrases per LLM call (default 20)")
    p.add_argument("--split",         default="validation")
    p.add_argument("--out",           default="cache/msmarco_repeat_100x400.jsonl")

    p.add_argument("--backend",     default="openai_compat")
    p.add_argument("--model",       default="gpt-4.1-mini")
    p.add_argument("--base-url",    default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    out_path = Path(args.out)
    ensure_dir(out_path.parent)

    llm = OpenAICompat(
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        temperature=0.9,
        max_new_tokens=args.batch_size * 30,
    )

    loader = build_loader("msmarco")
    questions = take(loader(split=args.split), args.n_questions)
    log.info("Loaded %d MS MARCO questions", len(questions))

    # Load already-generated paraphrases (for resumption)
    done = _load_existing(out_path)
    total_existing = sum(len(v) for v in done.values())
    log.info("Already on disk: %d paraphrases across %d questions", total_existing, len(done))

    n_batches = args.n_paraphrases // args.batch_size
    target = args.n_paraphrases

    with out_path.open("a") as fout:
        for q_idx, ex in enumerate(questions):
            already_done = done.get(ex.qid, set())
            if len(already_done) >= target:
                log.info("[%d/%d] %s — already complete (%d paraphrases)",
                         q_idx + 1, len(questions), ex.qid, len(already_done))
                continue

            log.info("[%d/%d] Generating paraphrases for: %s",
                     q_idx + 1, len(questions), ex.question[:70])

            para_idx = 0
            for batch_i in range(n_batches):
                # Check how many we still need
                n_this_batch = min(args.batch_size, target - para_idx)
                if n_this_batch <= 0:
                    break

                # Skip batch if all indices in this batch are already done
                batch_indices = set(range(para_idx, para_idx + n_this_batch))
                if batch_indices.issubset(already_done):
                    para_idx += n_this_batch
                    continue

                paraphrases = []
                for attempt in range(3):
                    try:
                        paraphrases = _generate_batch(llm, ex.question, n_this_batch)
                        break
                    except Exception as exc:
                        log.warning("Attempt %d failed: %s", attempt + 1, exc)
                        time.sleep(2 ** attempt)

                for j, para in enumerate(paraphrases):
                    idx = para_idx + j
                    if idx in already_done:
                        continue
                    record = {
                        "original_qid": ex.qid,
                        "original_question": ex.question,
                        "answers": ex.answers,
                        "para_idx": idx,
                        "paraphrase": para,
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")

                para_idx += n_this_batch
                fout.flush()

            total_for_q = len(already_done) + para_idx
            log.info("  → %d paraphrases written (total for this question: %d)",
                     para_idx, total_for_q)

    # Final count
    done2 = _load_existing(out_path)
    total = sum(len(v) for v in done2.values())
    log.info("Done. %s contains %d paraphrases across %d questions.",
             out_path, total, len(done2))


if __name__ == "__main__":
    main()
