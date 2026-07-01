"""Generate GPT warmup answers for INJ1 LLM-based injection.

This script replaces gold warmup-answer injection with generated answer text.
It reads the same VLDB warmup/calibration rows used by the gold builder,
retrieves evidence from ContentDB, calls the answer LLM, and writes JSONL rows
that `scripts.build_attrsc_warmup_state --answer-overrides` can consume.

Examples
--------
  python -m scripts.generate_vldb_llm_warmup_answers \
    --data-dir cache/crag_repeat_v2 \
    --db-cache cache/crag_repeat_v2/content_db.pkl \
    --out cache/crag_repeat_v2/warmup_llm/gpt-4.1-mini/all_answers.jsonl

  python -m scripts.build_attrsc_warmup_state \
    --warmup-base cache/crag_repeat_v2/warmup_620.jsonl \
    --calib-paras cache/crag_repeat_v2/warmup/calibration_paras.jsonl \
    --calib-hn cache/crag_repeat_v2/warmup/calibration_hn.jsonl \
    --capacity 620 \
    --answer-overrides cache/crag_repeat_v2/warmup_llm/gpt-4.1-mini/all_answers.jsonl \
    --missing-override error \
    --out cache/attrsc_warmup_v5_cap620_llm_full.pkl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Iterable

from attrhc.config import LLMConfig
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.evaluator import Evaluator
from attrhc.llm.base import build_llm
from attrhc.metrics import exact_match, f1_score
from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL
from attrhc.retrieval import ContentDB, DenseRetriever

log = logging.getLogger("generate_vldb_llm_warmup_answers")


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def row_id(kind: str, src_qid: str, question: str) -> str:
    return f"{kind}:{src_qid}:{_sha(question)}"


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rid = row.get("row_id")
            if rid:
                ids.add(str(rid))
    return ids


def iter_rows(data_dir: Path, include: set[str]) -> Iterable[dict[str, Any]]:
    if "original" in include:
        for row in read_jsonl(data_dir / "warmup_620.jsonl"):
            qid = str(row["qid"])
            question = str(row["question"])
            answers = row.get("answers") or [""]
            gold = str(answers[0] if answers else "")
            yield {
                "row_id": row_id("original", qid, question),
                "type": "original",
                "src_qid": qid,
                "question": question,
                "gold_answer": gold,
                "domain": (row.get("meta") or {}).get("domain", ""),
            }

    if "paraphrase" in include:
        for row in read_jsonl(data_dir / "warmup" / "calibration_paras.jsonl"):
            src_qid = str(row.get("src_qid") or "")
            question = str(row.get("q") or "")
            yield {
                "row_id": row_id("paraphrase", src_qid, question),
                "type": "paraphrase",
                "src_qid": src_qid,
                "question": question,
                "q": question,
                "gold_answer": str(row.get("a") or ""),
            }

    if "hard_neg" in include:
        for row in read_jsonl(data_dir / "warmup" / "calibration_hn.jsonl"):
            src_qid = str(row.get("src_qid") or "")
            question = str(row.get("q") or "")
            yield {
                "row_id": row_id("hard_neg", src_qid, question),
                "type": "hard_neg",
                "src_qid": src_qid,
                "question": question,
                "q": question,
                "gold_answer": str(row.get("a") or ""),
                "swap_type": row.get("swap_type", ""),
            }


def parse_include(value: str) -> set[str]:
    if value == "all":
        return {"original", "paraphrase", "hard_neg"}
    if value == "calibration":
        return {"paraphrase", "hard_neg"}
    out = {v.strip() for v in value.split(",") if v.strip()}
    allowed = {"original", "paraphrase", "hard_neg"}
    unknown = out - allowed
    if unknown:
        raise ValueError(f"Unknown --include values: {sorted(unknown)}")
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Generate VLDB LLM warmup-answer overrides")
    p.add_argument("--data-dir", default="cache/crag_repeat_v2")
    p.add_argument("--db-cache", default="cache/crag_repeat_v2/content_db.pkl")
    p.add_argument("--out", required=True)
    p.add_argument("--include", default="all",
                   help="all, calibration, or comma-separated original,paraphrase,hard_neg")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--evaluate-asr", action="store_true",
                   help="Call the evaluator LLM for ASR; this adds one judge call per row")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing_ids(out_path) if args.resume else set()

    include = parse_include(args.include)
    rows = list(iter_rows(Path(args.data_dir), include))
    if args.limit is not None:
        rows = rows[:args.limit]
    log.info("Loaded %d candidate rows include=%s existing=%d", len(rows), sorted(include), len(existing))

    log.info("Loading ContentDB: %s", args.db_cache)
    db = ContentDB.load(args.db_cache)
    encoder = TextEncoder(model_name=args.text_model, batch_size=32, normalize=True)
    retriever = DenseRetriever(db=db, encoder=encoder)
    llm = build_llm(LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        seed=args.seed,
    ))
    decomposer = RuleBasedDecomposer()
    evaluator = Evaluator(llm) if args.evaluate_asr else None

    done = skipped = 0
    with out_path.open("a") as out_f:
        for i, row in enumerate(rows, 1):
            rid = str(row["row_id"])
            if rid in existing:
                skipped += 1
                continue
            question = str(row["question"])
            gold = str(row.get("gold_answer") or "")
            t0 = time.time()
            docs = retriever.retrieve(question, top_k=args.top_k)
            evidence = "\n".join(f"[{j}] {doc.text}" for j, (doc, _) in enumerate(docs))
            resp = llm.generate(
                GEN_USER_TMPL.format(query=question, evidence=evidence or "(none)"),
                system=GEN_SYSTEM,
            )
            answer = resp.text.strip()
            usage = resp.usage or {}
            out_row = {
                **row,
                "llm_answer": answer,
                "em": exact_match(answer, [gold]),
                "f1": f1_score(answer, [gold]),
                "top_k": args.top_k,
                "model": args.model,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
                "evidence_doc_ids": [doc.doc_id for doc, _ in docs],
            }
            if evaluator is not None:
                decomp = decomposer(question)
                report = evaluator.evaluate(question, decomp, answer, [doc.text for doc, _ in docs])
                eval_usage = evaluator._last_usage or {}
                out_row.update({
                    "asr": report.asr.asr,
                    "hcvr": report.asr.hcvr,
                    "asr_overall": report.asr.overall,
                    "eval_prompt_tokens": eval_usage.get("prompt_tokens", 0),
                    "eval_completion_tokens": eval_usage.get("completion_tokens", 0),
                })
            out_f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            out_f.flush()
            done += 1
            if done % 25 == 0:
                log.info("generated %d/%d rows (skipped=%d)", done, len(rows), skipped)

    log.info("Done: generated=%d skipped=%d out=%s", done, skipped, out_path)


if __name__ == "__main__":
    main()
