"""Generate meaning-preserving paraphrases for the primary MS MARCO workload.

The source questions, answers, and passages come from Hugging Face dataset
``microsoft/ms_marco`` (configuration ``v2.1``). Output is resumable JSONL.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from attrhc.llm.openai_compat import OpenAICompat
from data_pipeline.load_msmarco import HF_CONFIG, load_msmarco

log = logging.getLogger("generate_msmarco_paraphrases")

_SYSTEM = (
    "Rewrite the question while preserving its exact meaning. Preserve every "
    "named entity, date, number, unit, location, and requested relation. Output "
    "only the rewritten questions, one per line, with no numbering."
)


def _load_done(path: Path) -> dict[str, set[int]]:
    done: dict[str, set[int]] = {}
    if not path.exists():
        return done
    with path.open() as source:
        for line in source:
            try:
                row = json.loads(line)
                done.setdefault(str(row["original_qid"]), set()).add(int(row["para_idx"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return done


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate MS MARCO paraphrases")
    parser.add_argument("--hf-cache-dir", default="cache/ms_marco/huggingface")
    parser.add_argument("--config", default=HF_CONFIG)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--n-questions", type=int, default=100)
    parser.add_argument("--n-paraphrases", type=int, default=2)
    parser.add_argument("--out", default="cache/ms_marco/paraphrases.jsonl")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    examples = []
    for example in load_msmarco(
        path=args.hf_cache_dir,
        split=args.split,
        config=args.config,
    ):
        if example.answers:
            examples.append(example)
        if len(examples) >= args.n_questions:
            break

    done = _load_done(output)
    llm = OpenAICompat(
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        temperature=0.9,
        max_new_tokens=max(64, args.n_paraphrases * 40),
        seed=args.seed,
    )

    with output.open("a") as sink:
        for index, example in enumerate(examples, start=1):
            completed = done.get(example.qid, set())
            if len(completed) >= args.n_paraphrases:
                continue
            prompt = (
                f"Original question: {example.question}\n\n"
                f"Write exactly {args.n_paraphrases} different paraphrases."
            )
            lines: list[str] = []
            for attempt in range(3):
                try:
                    response = llm.generate(prompt, system=_SYSTEM)
                    lines = [line.strip() for line in response.text.splitlines() if line.strip()]
                    break
                except Exception as exc:
                    log.warning("Attempt %d failed for %s: %s", attempt + 1, example.qid, exc)
                    time.sleep(2**attempt)

            for para_index, paraphrase in enumerate(lines[: args.n_paraphrases]):
                if para_index in completed:
                    continue
                sink.write(json.dumps({
                    "original_qid": example.qid,
                    "original_question": example.question,
                    "answers": example.answers,
                    "contexts": example.contexts,
                    "para_idx": para_index,
                    "paraphrase": paraphrase,
                }, ensure_ascii=False) + "\n")
            sink.flush()
            log.info("[%d/%d] %s", index, len(examples), example.qid)


if __name__ == "__main__":
    main()
