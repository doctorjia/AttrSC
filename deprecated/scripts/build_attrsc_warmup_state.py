"""Build & persist AttrSC warmup state for the CRAG Repeat v2 / VLDB dataset.

Runs the gold-warmup injection once (decompose → encode → build entry → insert
→ fit per-entry + population learners) and saves the resulting cache+learner
state to a single pickle. Subsequent experiments can load the state with
`AttrSC.load_state(path)` and skip the warmup-injection cost (~5-10 min).

Pipeline:
  1. Load 620 original qids (from warmup_620.jsonl)
  2. Load 5,390 calibration paras + 941 calibration hn (from gen_v6v2_data.py output)
  3. Build a fresh AttrSC (capacity=620, sim_threshold=0.85) + PerEntryOnlineLearner
  4. Inject all 6,951 entries via _inject_warmup_with_calibration (originals-first
     → paras → hn, with learner observations fed for each derived entry)
  5. Save the populated cache+learner to attrsc_warmup_v5_cap620.pkl

Usage:
    python -m scripts.build_attrsc_warmup_state \\
        --warmup-base  cache/crag_repeat_v2/warmup_620.jsonl \\
        --calib-paras  cache/crag_repeat_v2/warmup/calibration_paras.jsonl \\
        --calib-hn     cache/crag_repeat_v2/warmup/calibration_hn.jsonl \\
        --capacity     620 \\
        --out          cache/attrsc_warmup_v5_cap620.pkl
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Literal

sys.path.insert(0, '/root/AttrSC')

from attrhc.cache.attrhc import AttrSC
from attrhc.cache.online_learner import PerEntryOnlineLearner
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.text_encoder import TextEncoder
from experiments.exp_msmarco_balanced import _inject_warmup_with_calibration

log = logging.getLogger(__name__)

WarmupKind = Literal["original", "paraphrase", "hard_neg"]
OverrideKey = tuple[WarmupKind, str, str]


def _norm_question(text: str) -> str:
    return " ".join((text or "").split())


def _override_key(kind: WarmupKind, src_qid: str, question: str) -> OverrideKey:
    return (kind, src_qid, _norm_question(question))


def _load_answer_overrides(
    paths: list[Path],
    field: str,
    *,
    min_score_field: str | None = None,
    min_score: float | None = None,
) -> dict[OverrideKey, str | None]:
    """Load generated-answer overrides keyed by (type, src_qid, question).

    Expected rows are produced by `scripts.generate_vldb_llm_warmup_answers`,
    but the loader is deliberately schema-tolerant:

      {"type": "original", "src_qid": "...", "question": "...", "llm_answer": "..."}
      {"type": "paraphrase", "src_qid": "...", "q": "...", "llm_answer": "..."}
      {"type": "hard_neg", "src_qid": "...", "q": "...", "llm_answer": "..."}
    """
    overrides: dict[OverrideKey, str | None] = {}
    for path in paths:
        with path.open() as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_kind = str(row.get("type") or row.get("mode") or "").strip()
                if raw_kind == "hn":
                    raw_kind = "hard_neg"
                if raw_kind not in {"original", "paraphrase", "hard_neg"}:
                    raise ValueError(
                        f"{path}:{i + 1}: override row missing valid type: {raw_kind!r}"
                    )
                src_qid = str(row.get("src_qid") or row.get("qid") or "").strip()
                question = str(row.get("question") or row.get("q") or row.get("src_q") or "").strip()
                if not src_qid or not question:
                    raise ValueError(
                        f"{path}:{i + 1}: override row missing src_qid/qid or question/q"
                    )
                key = _override_key(raw_kind, src_qid, question)
                if min_score_field and min_score is not None:
                    score = row.get(min_score_field)
                    if score is None or float(score) < min_score:
                        overrides[key] = None
                        continue
                answer = str(row.get(field) or "").strip()
                if answer:
                    overrides[key] = answer
    return overrides


def _load_warmup_set(
    base_path: Path,
    paras_path: Path | None,
    hn_path: Path | None,
    dedup: bool = True,
    *,
    answer_overrides: dict[OverrideKey, str | None] | None = None,
    missing_override: Literal["error", "keep_gold", "skip"] = "keep_gold",
) -> list[dict]:
    """Merge warmup base + calibration paras + hn into a single list in the
    format expected by `_inject_warmup_with_calibration`.

    Schema mapping:
      base:  {qid, question, answers: [str], meta: {domain, ...}}
             → {qid, question, answer, type='original', priority='original', src_qid=qid, domain}
      paras: {src_qid, q, a, ...}
             → {qid=synth, question=q, answer=a, type='paraphrase', priority='derived', src_qid}
      hn:    {src_qid, q, a, swap_type, ...}
             → {qid=synth, question=q, answer=a, type='hard_neg', priority='derived', src_qid, swap_type}

    `dedup=True` (default) drops duplicate (src_qid, question) pairs in paras/hn.
    """
    out: list[dict] = []
    seen_para: set[tuple[str, str]] = set()
    seen_hn: set[tuple[str, str]] = set()
    answer_overrides = answer_overrides or {}

    def resolve_answer(kind: WarmupKind, src_qid: str, question: str, gold: str) -> str | None:
        override = answer_overrides.get(_override_key(kind, src_qid, question))
        if override is not None:
            return override
        if _override_key(kind, src_qid, question) in answer_overrides:
            return None
        if not answer_overrides:
            return gold
        if missing_override == "keep_gold":
            return gold
        if missing_override == "skip":
            return None
        raise KeyError(
            f"missing generated-answer override for type={kind} src_qid={src_qid} "
            f"question={question!r}"
        )

    # 1. Originals — one per qid
    with open(base_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            qid = r["qid"]
            q = r["question"]
            answers = r.get("answers") or [""]
            gold = answers[0] if answers else ""
            a = resolve_answer("original", qid, q, gold)
            if not q or not a:
                continue
            out.append({
                "qid": qid,
                "question": q,
                "answer": a,
                "type": "original",
                "priority": "original",
                "src_qid": qid,
                "domain": r.get("meta", {}).get("domain", ""),
            })

    # 2. Calibration paras
    if paras_path is not None:
        with open(paras_path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                qid = r.get("src_qid", "")
                q = r.get("q", "")
                gold = r.get("a", "")
                a = resolve_answer("paraphrase", qid, q, gold)
                if not q or not a or not qid:
                    continue
                key = (qid, q)
                if dedup and key in seen_para:
                    continue
                seen_para.add(key)
                out.append({
                    "qid": f"para_{qid}_{len(out)}",
                    "question": q,
                    "answer": a,
                    "type": "paraphrase",
                    "priority": "derived",
                    "src_qid": qid,
                })

    # 3. Calibration hn
    if hn_path is not None:
        with open(hn_path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                qid = r.get("src_qid", "")
                q = r.get("q", "")
                gold = r.get("a", "")
                a = resolve_answer("hard_neg", qid, q, gold)
                if not q or not a or not qid:
                    continue
                key = (qid, q)
                if dedup and key in seen_hn:
                    continue
                seen_hn.add(key)
                out.append({
                    "qid": f"hn_{qid}_{len(out)}",
                    "question": q,
                    "answer": a,
                    "type": "hard_neg",
                    "priority": "derived",
                    "src_qid": qid,
                    "swap_type": r.get("swap_type", ""),
                })

    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Build & persist AttrSC warmup state")
    p.add_argument("--warmup-base", required=True,
                   help="warmup_620.jsonl (originals)")
    p.add_argument("--calib-paras", default=None,
                   help="warmup/calibration_paras.jsonl")
    p.add_argument("--calib-hn", default=None,
                   help="warmup/calibration_hn.jsonl")
    p.add_argument("--original-only", action="store_true",
                   help="Inject only original warmup rows; do not insert calibration paras/hn")
    p.add_argument("--capacity", type=int, default=620)
    p.add_argument("--sim-threshold", type=float, default=0.85)
    p.add_argument("--out", required=True,
                   help="Output pickle path")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--no-dedup", action="store_true",
                   help="Skip dedup of (src_qid, q) pairs (default: dedup)")
    p.add_argument("--answer-overrides", nargs="*", default=[],
                   help="Generated-answer JSONL files used to replace gold warmup answers")
    p.add_argument("--answer-field", default="llm_answer",
                   help="Field name in --answer-overrides containing replacement answer text")
    p.add_argument("--min-override-score-field", default=None,
                   help="Optional score field; override rows below threshold are skipped")
    p.add_argument("--min-override-score", type=float, default=None,
                   help="Minimum score for --min-override-score-field")
    p.add_argument("--missing-override", choices=["error", "keep_gold", "skip"],
                   default="keep_gold",
                   help="Behavior when --answer-overrides lacks a warmup row")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load
    if not args.original_only and (not args.calib_paras or not args.calib_hn):
        raise SystemExit("--calib-paras/--calib-hn are required unless --original-only is set")

    log.info("Loading warmup set (base=%s, paras=%s, hn=%s, original_only=%s)...",
             args.warmup_base, args.calib_paras, args.calib_hn, args.original_only)
    answer_overrides = _load_answer_overrides(
        [Path(p) for p in args.answer_overrides],
        args.answer_field,
        min_score_field=args.min_override_score_field,
        min_score=args.min_override_score,
    ) if args.answer_overrides else {}
    if answer_overrides:
        log.info("Loaded %d generated-answer overrides from %d file(s)",
                 len(answer_overrides), len(args.answer_overrides))

    warmup_set = _load_warmup_set(
        Path(args.warmup_base),
        None if args.original_only else Path(args.calib_paras),
        None if args.original_only else Path(args.calib_hn),
        dedup=not args.no_dedup,
        answer_overrides=answer_overrides,
        missing_override=args.missing_override,
    )
    n_orig = sum(1 for e in warmup_set if e["type"] == "original")
    n_para = sum(1 for e in warmup_set if e["type"] == "paraphrase")
    n_hn = sum(1 for e in warmup_set if e["type"] == "hard_neg")
    log.info("Warmup set: %d rows (originals=%d, paras=%d, hn=%d)",
             len(warmup_set), n_orig, n_para, n_hn)

    # Encoder + decomposer
    log.info("Loading encoder: %s", args.text_model)
    text_enc = TextEncoder(model_name=args.text_model, batch_size=32, normalize=True)
    log.info("Loading decomposer (spaCy)...")
    decomposer = RuleBasedDecomposer()

    # Cache + learner
    log.info("Building AttrSC (capacity=%d, sim_threshold=%.2f) + PerEntryOnlineLearner",
             args.capacity, args.sim_threshold)
    cache = AttrSC(max_capacity=args.capacity, sim_threshold=args.sim_threshold)
    learner = PerEntryOnlineLearner()

    # Inject
    log.info("Injecting %d warmup entries (this is the slow part)...", len(warmup_set))
    t0 = time.perf_counter()
    _inject_warmup_with_calibration(
        cache, decomposer, text_enc, warmup_set, learner
    )
    elapsed = time.perf_counter() - t0
    log.info("Warmup injection done in %.1fs: cache.size=%d, learner.fit complete",
             elapsed, len(cache.entries))

    # Save
    log.info("Persisting state to %s", out_path)
    cache.save_state(out_path)
    log.info("State saved. Subsequent experiments: --warmup-state %s", out_path)

    # Smoke report
    n_with_obs = sum(1 for e in cache.entries.values()
                     if getattr(e, "learner_observations", None))
    log.info("Smoke: %d entries (cap=%d), %d with learner observations, "
             "%d lookup counts, %d insert timings",
             len(cache.entries), cache.max_capacity, n_with_obs,
             cache._lookup_count, len(cache._insert_timings_ms))


if __name__ == "__main__":
    sys.exit(main())
