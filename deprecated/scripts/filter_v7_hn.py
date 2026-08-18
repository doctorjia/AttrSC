"""Filter v7-main hn candidates by BGE cosine.

Reads cache/crag_balanced/v7_candidates.jsonl (produced by
gen_v7_hn.py) and the original warmup, computes BGE cosine
between each warmup_q and hn_q, and writes a filtered JSONL with
cosine > threshold.

Also produces a distribution report (min/median/p25/p75/max + histogram
bins) so we can decide if the filtered set is "high enough" cosine.

Tier classification (per plan §3):
  high_cos:  cos > 0.92
  mid_cos:   0.85 < cos ≤ 0.92
  low_cos:   cos ≤ 0.85 (dropped, equivalent to existing CRAG hn)

CLI:
    python -m scripts.filter_v7_hn \\
        --candidates  cache/crag_balanced/v7_candidates.jsonl \\
        --warmup      cache/crag_balanced/warmup.jsonl \\
        --out         cache/crag_balanced/v7_test.jsonl \\
        --threshold   0.85 \\
        --text-model  BAAI/bge-base-en-v1.5
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from pathlib import Path

import numpy as np

from attrhc.encoders.text_encoder import TextEncoder

log = logging.getLogger("filter_v7_hn")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    p = argparse.ArgumentParser(description="Filter hn candidates by BGE cosine")
    p.add_argument("--candidates", default="cache/crag_balanced/v7_candidates.jsonl")
    p.add_argument("--warmup", default="cache/crag_balanced/warmup.jsonl")
    p.add_argument("--out", default="cache/crag_balanced/v7_test.jsonl")
    p.add_argument("--threshold", type=float, default=0.85,
                   help="Min cosine to keep")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--report-out", default=None,
                   help="Optional: write distribution report JSON to this path")
    args = p.parse_args()

    # ── Load candidates ────────────────────────────────────────────────────
    cands = []
    with open(args.candidates) as f:
        for line in f:
            if not line.strip():
                continue
            cands.append(json.loads(line))
    log.info("Loaded %d candidates from %s", len(cands), args.candidates)

    # ── Load warmup (for src_q → src_a sanity) ─────────────────────────────
    warmup = {}
    with open(args.warmup) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            warmup[d.get("qid", "")] = d
    log.info("Loaded %d warmup entries", len(warmup))

    # ── Init encoder ───────────────────────────────────────────────────────
    log.info("Loading BGE encoder: %s", args.text_model)
    encoder = TextEncoder(model_name=args.text_model)

    # ── Batch encode unique queries ────────────────────────────────────────
    # Need: each src_q once + each hn_q once
    src_qs = [c["src_q"] for c in cands]
    hn_qs = [c["hn_q"] for c in cands]
    log.info("Encoding %d src + %d hn queries (may have duplicates) ...",
             len(src_qs), len(hn_qs))

    # Use the encoder's internal batching (encode() takes a list)
    src_embs = encoder.encode(src_qs)
    hn_embs = encoder.encode(hn_qs)

    # ── Compute cosine for each candidate ──────────────────────────────────
    cosines: list[float] = []
    keep_mask: list[bool] = []
    for i, c in enumerate(cands):
        cos = _cosine(src_embs[i], hn_embs[i])
        c["cosine"] = cos
        cosines.append(cos)
        keep_mask.append(cos > args.threshold)

    n_keep = sum(keep_mask)
    log.info("Kept %d/%d candidates (cosine > %.2f)", n_keep, len(cands), args.threshold)

    # ── Distribution report ────────────────────────────────────────────────
    if n_keep > 0:
        kept_cos = [c for c, k in zip(cosines, keep_mask) if k]
        report = {
            "n_candidates": len(cands),
            "n_kept": n_keep,
            "threshold": args.threshold,
            "kept_distribution": {
                "min": round(min(kept_cos), 4),
                "p25": round(float(np.percentile(kept_cos, 25)), 4),
                "median": round(statistics.median(kept_cos), 4),
                "p75": round(float(np.percentile(kept_cos, 75)), 4),
                "max": round(max(kept_cos), 4),
                "mean": round(statistics.mean(kept_cos), 4),
            },
            "histogram": {
                "[0.85, 0.88)": sum(1 for c in kept_cos if 0.85 <= c < 0.88),
                "[0.88, 0.91)": sum(1 for c in kept_cos if 0.88 <= c < 0.91),
                "[0.91, 0.94)": sum(1 for c in kept_cos if 0.91 <= c < 0.94),
                "[0.94, 0.97)": sum(1 for c in kept_cos if 0.94 <= c < 0.97),
                "[0.97, 1.00]": sum(1 for c in kept_cos if 0.97 <= c <= 1.00),
            },
        }
        # Tier counts
        report["tier_counts"] = {
            "high_cos (>0.92)": sum(1 for c in kept_cos if c > 0.92),
            "mid_cos (0.85-0.92]": sum(1 for c in kept_cos if 0.85 < c <= 0.92),
        }
        log.info("Distribution (kept): %s", json.dumps(report, indent=2))
    else:
        report = {"n_candidates": len(cands), "n_kept": 0, "threshold": args.threshold}
        log.warning("No candidates kept!")

    # ── Sanity: how does hn cosine compare to typical paraphrase cosine? ───
    # We don't have paraphrases here, but a quick reference: the v6 main
    # table shows paraphrase hit_rate = 0.985, suggesting paraphrase cosine
    # is well above threshold. A typical hn cosine in CRAG balanced is < 0.70.
    # The v7_test set should land in a NEW range.
    log.info("Sample cosines (first 5): %s",
             [round(c, 3) for c in cosines[:5]])

    # ── Write filtered JSONL ───────────────────────────────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for c, k in zip(cands, keep_mask):
            if not k:
                continue
            # Attach cosine to record for downstream use
            row = {
                "qid": f"{c['src_qid']}__hn",
                "src_qid": c["src_qid"],
                "question": c["hn_q"],
                "answers": [c["hn_a"]],
                "type": "high_cos_hn",
                "cosine": round(c["cosine"], 4),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.info("Wrote %d high-cos hn entries to %s", n_keep, out_path)

    if args.report_out:
        Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_out, "w") as f:
            json.dump(report, f, indent=2)
        log.info("Wrote report to %s", args.report_out)


if __name__ == "__main__":
    sys.exit(main())
