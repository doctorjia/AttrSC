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

sys.path.insert(0, '/root/AttrSC')

from attrhc.cache.attrhc import AttrSC
from attrhc.cache.online_learner import PerEntryOnlineLearner
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.text_encoder import TextEncoder
from experiments.exp_msmarco_balanced import _inject_warmup_with_calibration

log = logging.getLogger(__name__)


def _load_warmup_set(
    base_path: Path, paras_path: Path, hn_path: Path, dedup: bool = True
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

    # 1. Originals — one per qid
    with open(base_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            qid = r["qid"]
            q = r["question"]
            answers = r.get("answers") or [""]
            a = answers[0] if answers else ""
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
    with open(paras_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            qid = r.get("src_qid", "")
            q = r.get("q", "")
            a = r.get("a", "")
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
    with open(hn_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            qid = r.get("src_qid", "")
            q = r.get("q", "")
            a = r.get("a", "")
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
    p.add_argument("--calib-paras", required=True,
                   help="warmup/calibration_paras.jsonl")
    p.add_argument("--calib-hn", required=True,
                   help="warmup/calibration_hn.jsonl")
    p.add_argument("--capacity", type=int, default=620)
    p.add_argument("--sim-threshold", type=float, default=0.85)
    p.add_argument("--out", required=True,
                   help="Output pickle path")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--no-dedup", action="store_true",
                   help="Skip dedup of (src_qid, q) pairs (default: dedup)")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load
    log.info("Loading warmup set (base=%s, paras=%s, hn=%s)...",
             args.warmup_base, args.calib_paras, args.calib_hn)
    warmup_set = _load_warmup_set(
        Path(args.warmup_base),
        Path(args.calib_paras),
        Path(args.calib_hn),
        dedup=not args.no_dedup,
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
