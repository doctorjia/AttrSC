"""Cache VLDB decompositions for EXT1 extractor sensitivity.

This script materializes query decompositions for rule, LLM, hybrid, and
noisy-drop extractor variants.  The resulting JSONL is intended as a reusable
artifact for EXT1 offline replay and for a later exp_v7_main decomposer-cache
integration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any, Iterable

from attrhc.config import LLMConfig
from attrhc.decompose import Decomposer
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.llm.base import build_llm

log = logging.getLogger("cache_vldb_decompositions")

TYPED_DROP_TYPES = {"entity", "geo", "time", "numeric"}


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def iter_queries(data_dir: Path, include: set[str]) -> Iterable[dict[str, Any]]:
    files = []
    if "warmup" in include:
        files.append(("warmup", "original", data_dir / "warmup_620.jsonl"))
        files.append(("warmup_calibration", "paraphrase", data_dir / "warmup" / "calibration_paras.jsonl"))
        files.append(("warmup_calibration", "hard_neg", data_dir / "warmup" / "calibration_hn.jsonl"))
    if "test" in include:
        files.append(("test", "paraphrase", data_dir / "test" / "test_paraphrase.jsonl"))
        files.append(("test", "hard_neg", data_dir / "test" / "test_hn.jsonl"))
        files.append(("test", "novel", data_dir / "test" / "test_novel.jsonl"))

    for split, kind, path in files:
        for row in read_jsonl(path):
            question = str(row.get("question") or row.get("q") or "")
            if not question:
                continue
            src_qid = str(row.get("src_qid") or row.get("qid") or row.get("doc_id") or "")
            yield {
                "row_id": f"{split}:{kind}:{src_qid}:{_sha(question)}",
                "split": split,
                "type": kind,
                "src_qid": src_qid,
                "question": question,
                "source_file": str(path),
            }


def parse_include(value: str) -> set[str]:
    if value == "all":
        return {"warmup", "test"}
    out = {v.strip() for v in value.split(",") if v.strip()}
    allowed = {"warmup", "test"}
    unknown = out - allowed
    if unknown:
        raise ValueError(f"Unknown --include values: {sorted(unknown)}")
    return out


def has_typed_goals(decomp) -> bool:
    for goal in decomp.sub_goals:
        if getattr(getattr(goal, "type", None), "value", "") in TYPED_DROP_TYPES:
            return True
    return False


def dump_decomp(decomp, *, drop_prob: float, rng: random.Random) -> tuple[list[dict], int]:
    out: list[dict] = []
    dropped = 0
    for goal in decomp.sub_goals:
        goal_type = getattr(getattr(goal, "type", None), "value", "")
        if drop_prob > 0 and goal_type in TYPED_DROP_TYPES and rng.random() < drop_prob:
            dropped += 1
            continue
        out.append(goal.model_dump(mode="json"))
    return out, dropped


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Cache VLDB decompositions for EXT1")
    p.add_argument("--data-dir", default="cache/crag_repeat_v2")
    p.add_argument("--out", required=True)
    p.add_argument("--extractor", choices=["rule", "llm", "hybrid", "noisy-drop"], default="rule")
    p.add_argument("--include", default="all", help="all, warmup, test")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--drop-prob", type=float, default=0.0,
                   help="Typed sub-goal drop probability for noisy-drop")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    args = p.parse_args()

    include = parse_include(args.include)
    queries = list(iter_queries(Path(args.data_dir), include))
    if args.limit is not None:
        queries = queries[:args.limit]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rule = RuleBasedDecomposer()
    llm_decomposer = None
    if args.extractor in {"llm", "hybrid"}:
        llm = build_llm(LLMConfig(
            backend=args.backend,
            model_id=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            seed=args.seed,
        ))
        llm_decomposer = Decomposer(llm=llm)

    rng = random.Random(args.seed)
    n_llm = n_rule = n_dropped = 0
    with out_path.open("w") as out_f:
        for i, row in enumerate(queries, 1):
            question = str(row["question"])
            if args.extractor == "llm":
                decomp = llm_decomposer(question)
                source = "llm"
                n_llm += 1
            else:
                decomp = rule(question)
                source = "rule"
                n_rule += 1
                if args.extractor == "hybrid" and not has_typed_goals(decomp):
                    decomp = llm_decomposer(question)
                    source = "llm_fallback"
                    n_llm += 1
            drop_prob = args.drop_prob if args.extractor == "noisy-drop" else 0.0
            sub_goals, dropped = dump_decomp(decomp, drop_prob=drop_prob, rng=rng)
            n_dropped += dropped
            out_f.write(json.dumps({
                **row,
                "extractor": args.extractor,
                "decomp_source": source,
                "drop_prob": drop_prob,
                "dropped_subgoals": dropped,
                "sub_goals": sub_goals,
                "content_tokens": sorted(getattr(decomp, "content_tokens", []) or []),
                "raw_query": getattr(decomp, "raw_query", question) or question,
            }, ensure_ascii=False) + "\n")
            if i % 500 == 0:
                log.info("processed %d/%d rows", i, len(queries))

    log.info(
        "Wrote %d decompositions to %s (rule=%d llm=%d dropped_subgoals=%d)",
        len(queries), out_path, n_rule, n_llm, n_dropped,
    )


if __name__ == "__main__":
    main()
