"""Stages 2+3: Generate warmup + test queries via gpt-5.5 with attribute
constraints; verify post-hoc via RuleBasedDecomposer.

This is the main v6-v2 data generator. Modes:
  warmup_paraphrase:  10/warmup × 200 = 2000 calls
  warmup_hn:           2/warmup × 200 =  400 calls
  test_paraphrase:    2/warmup × 200 =  400 calls
  test_hn:            2/warmup × 200 =  400 calls
  test_novel:         1/warmup × 200 =  200 calls (uses ContentDB)
  Total: 3400 calls
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/root/AttrHC')
from attrhc.config import LLMConfig
from attrhc.llm.base import build_llm
from attrhc.retrieval.content_db import ContentDB
from scripts.attr_verify import (
    AttrBag, extract_attrs_from_query, verify_attrs, verify_excluded,
)
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)


# ── Prompt templates ─────────────────────────────────────────────────────

_PARAPHRASE_SYSTEM = (
    "You rewrite questions to use different wording while preserving the "
    "exact same answer. You MUST keep all required keywords verbatim."
)

_PARAPHRASE_USER_TMPL = """\
Given this Q&A pair:
  Q: {q}
  A: {a}

You MUST include all of these keywords verbatim in the rewritten question:
  {must_contain}

Generate exactly {n} paraphrases that:
1. Keep the EXACT same answer "{a}"
2. Use different wording (synonyms, sentence restructuring)
3. Do NOT change entities, dates, numbers, or locations
4. Do NOT omit or paraphrase any of the required keywords above

Output format: one paraphrase per line, just the question text.

Paraphrases:"""


_HN_SYSTEM = (
    "You create high-similarity variant questions whose correct answer is "
    "DIFFERENT from the input. You MUST omit a specified attribute and "
    "keep the others."
)

_HN_USER_TMPL = """\
Given this Q&A pair:
  Q: {q}
  A: {a}

You MUST produce a question that:
1. Has high semantic similarity with the original Q (same general topic and intent)
2. Does NOT mention the following attribute(s): {must_not_contain}
3. DOES mention all the other attributes from the original: {must_contain}
4. Asks about a DIFFERENT specific fact (so the answer is different from "{a}")
5. Use a different but reasonable value for the omitted attribute (use your
   own knowledge to pick a sensible alternative — e.g. for stock tickers
   HOFV, you might pick AAPL, DBX, ABCB, etc.)

Generate exactly {n} variants.

Output format: one variant per line as "Q: <variant> | A: <correct answer>"

Variants:"""


_NOVEL_SYSTEM = (
    "You generate a factual Q+A pair where the answer is found verbatim or "
    "near-verbatim in the given document. The question must clearly be "
    "about a fact in the document."
)

_NOVEL_USER_TMPL = """\
Given this document:
\"\"\"
{doc}
\"\"\"

Generate exactly {n} factual Q+A pair(s) where:
1. The answer can be found VERBATIM or near-verbatim in the document above
2. The question is clearly answered by the document
3. The Q+A pair is factually specific (entity, date, number, location, etc.)

Output format: one per line as "Q: <novel question> | A: <answer from doc>"

Variants:"""


# ── Cosine helpers ────────────────────────────────────────────────────────

_embedder: SentenceTransformer | None = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")
    return _embedder


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = a / (np.linalg.norm(a) + 1e-9)
    nb = b / (np.linalg.norm(b) + 1e-9)
    return float(na @ nb)


# ── Parsers ───────────────────────────────────────────────────────────────

def _parse_paraphrases(text: str, n: int) -> list[str]:
    out: list[str] = []
    for line in text.strip().splitlines():
        s = line.strip()
        if not s or s.lower().startswith(("paraphrase", "output", "variants")):
            continue
        if s.startswith(("- ", "* ", "• ")):
            s = s[2:].strip()
        if s:
            out.append(s)
        if len(out) >= n:
            break
    return out[:n]


def _parse_qa_pairs(text: str, n: int) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in text.strip().splitlines():
        s = line.strip()
        if not s or s.lower().startswith(("variant", "output", "q+a", "q+a pair")):
            continue
        # Format: "Q: <q> | A: <a>"
        if "|" in s:
            qa = s.split("|", 1)
            q_part = qa[0].strip()
            a_part = qa[1].strip() if len(qa) > 1 else ""
            for prefix in ("Q:", "q:"):
                if q_part.startswith(prefix):
                    q_part = q_part[len(prefix):].strip()
                    break
            for prefix in ("A:", "a:"):
                if a_part.startswith(prefix):
                    a_part = a_part[len(prefix):].strip()
                    break
            if q_part:
                out.append((q_part, a_part))
        else:
            # Bare question; no answer (skip — hn/novel need answers)
            continue
        if len(out) >= n:
            break
    return out[:n]


# ── Main entry ────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Stages 2+3: v6-v2 data generator")
    p.add_argument("--warmup", default="cache/crag_warmup_gold.jsonl")
    p.add_argument("--attrs", default="cache/crag_balanced_v2/warmup_attrs.jsonl")
    p.add_argument("--content-db", default="cache/crag_balanced_v2/content_db.pkl")
    p.add_argument("--out-dir", default="cache/crag_balanced_v2")
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--rpm", type=int, default=30)
    p.add_argument("--sleep-s", type=float, default=2.0)
    p.add_argument("--n-warmup", type=int, default=None,
                   help="Optional: process first N warmup (for pilot)")
    p.add_argument("--skip-warmup-paraphrase", action="store_true")
    p.add_argument("--skip-warmup-hn", action="store_true")
    p.add_argument("--skip-test-paraphrase", action="store_true")
    p.add_argument("--skip-test-hn", action="store_true")
    p.add_argument("--skip-test-novel", action="store_true")
    p.add_argument("--n-warmup-paraphrase", type=int, default=10)
    p.add_argument("--n-warmup-hn", type=int, default=2)
    p.add_argument("--n-test-paraphrase", type=int, default=2)
    p.add_argument("--n-test-hn", type=int, default=2)
    p.add_argument("--n-test-novel", type=int, default=1)
    args = p.parse_args()

    sleep_s = args.sleep_s
    api_key = os.environ.get("OPENAI_API_KEY")
    llm = build_llm(LLMConfig(model_id=args.model, api_key_env=("OPENAI_API_KEY" if api_key else None)))

    # Load warmup + attrs
    warmup: list[dict] = []
    with open(args.warmup) as f:
        for line in f:
            if line.strip():
                warmup.append(json.loads(line))
    if args.n_warmup is not None:
        warmup = warmup[:args.n_warmup]

    attrs_map: dict[str, AttrBag] = {}
    with open(args.attrs) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                attrs_map[d["qid"]] = AttrBag(**d["attrs"])

    # Pre-encode warmup Q's (used for cos_to_src)
    log.info("Pre-encoding %d warmup Q's with BGE...", len(warmup))
    enc = _get_embedder()
    warmup_qs = [w["question"] for w in warmup]
    warmup_embs = enc.encode(warmup_qs, show_progress_bar=True, batch_size=32)
    warmup_embs = np.asarray(warmup_embs, dtype=np.float32)
    log.info("Pre-encoded.")

    # Load ContentDB for novel
    log.info("Loading ContentDB from %s", args.content_db)
    db = ContentDB.load(args.content_db)
    doc_list = list(db._docs.values())
    log.info("ContentDB has %d docs", len(doc_list))
    doc_embs = np.stack([d.embedding for d in doc_list])

    # Output paths
    warmup_dir = Path(args.out_dir) / "warmup"
    test_dir = Path(args.out_dir) / "test"
    audit_dir = Path(args.out_dir) / "audit"
    warmup_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    # Stats accumulator
    summary: dict[str, dict] = {}

    # ── Mode dispatch ─────────────────────────────────────────────────
    if not args.skip_warmup_paraphrase:
        summary["warmup_paraphrase"] = _run_paraphrase(
            llm, warmup, attrs_map, warmup_embs, enc,
            warmup_dir / "calibration_paras.jsonl",
            audit_dir / "paraphrase_audit.json",
            n_per_warmup=args.n_warmup_paraphrase,
            sleep_s=sleep_s,
        )
    if not args.skip_warmup_hn:
        summary["warmup_hn"] = _run_hn(
            llm, warmup, attrs_map, warmup_embs, enc,
            warmup_dir / "calibration_hn.jsonl",
            audit_dir / "hn_audit.json",
            n_per_warmup=args.n_warmup_hn,
            sleep_s=sleep_s,
        )
    if not args.skip_test_paraphrase:
        summary["test_paraphrase"] = _run_paraphrase(
            llm, warmup, attrs_map, warmup_embs, enc,
            test_dir / "test_paraphrase.jsonl",
            audit_dir / "paraphrase_audit.json",
            n_per_warmup=args.n_test_paraphrase,
            sleep_s=sleep_s,
            mode_tag="test",
        )
    if not args.skip_test_hn:
        summary["test_hn"] = _run_hn(
            llm, warmup, attrs_map, warmup_embs, enc,
            test_dir / "test_hn.jsonl",
            audit_dir / "hn_audit.json",
            n_per_warmup=args.n_test_hn,
            sleep_s=sleep_s,
            mode_tag="test",
        )
    if not args.skip_test_novel:
        summary["test_novel"] = _run_novel(
            llm, db, doc_list, doc_embs, enc,
            test_dir / "test_novel.jsonl",
            audit_dir / "novel_audit.json",
            n_total=args.n_test_novel,
            sleep_s=sleep_s,
        )

    # Save summary
    summary_path = Path(args.out_dir) / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Saved summary → %s", summary_path)
    log.info("=== Pipeline complete ===")


# ── Mode runners (filled in subsequent tasks) ────────────────────────────

def _run_paraphrase(llm, warmup, attrs_map, warmup_embs, enc,
                    out_path, audit_path, *, n_per_warmup, sleep_s,
                    mode_tag="warmup"):
    raise NotImplementedError("filled in Task 5")


def _run_hn(llm, warmup, attrs_map, warmup_embs, enc,
            out_path, audit_path, *, n_per_warmup, sleep_s,
            mode_tag="warmup"):
    raise NotImplementedError("filled in Task 6")


def _run_novel(llm, db, doc_list, doc_embs, enc,
               out_path, audit_path, *, n_total, sleep_s):
    raise NotImplementedError("filled in Task 7")


if __name__ == "__main__":
    sys.exit(main())
