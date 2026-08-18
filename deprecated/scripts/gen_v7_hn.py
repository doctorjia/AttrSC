"""Generate v7-main high-cosine typed_hard_neg candidates via LLM.

For each warmup Q&A pair, asks gpt-4.1-mini to produce 1-2 query variants
that:
  1. Are about the SAME general topic (high semantic similarity)
  2. Ask about a DIFFERENT specific fact (year/number/geo/entity swap)
  3. Have a DIFFERENT correct answer from the original

Output: cache/crag_balanced/v7_candidates.jsonl
    {"src_qid", "src_q", "src_a", "hn_q", "hn_a", "src": "llm"}

The next stage (filter_v7_hn.py) computes BGE cosine and keeps
only those with cos > threshold (default 0.85).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

log = logging.getLogger("gen_v7_hn")


_SYSTEM = (
    "You are a careful question-rewriting assistant. You create "
    "high-similarity variants of input questions that test a semantic "
    "cache's typed-attribute hard gate."
)

_USER_TMPL = """\
Given this Q&A pair:
  Q: {q}
  A: {a}

Generate exactly {n_variants} variant questions that:
1. Are about the SAME general topic (so they have high semantic similarity with the original)
2. Ask about a DIFFERENT specific fact (different year, number, location, entity, or other typed attribute)
3. The correct answer to each variant must be different from "{a}"
4. Use similar vocabulary and sentence structure (avoid trivially low cosine)

Output format: one variant per line as "Q: <variant> | A: <correct answer>"

Variants:"""


def _parse_variants(text: str, n_expected: int) -> list[tuple[str, str]]:
    """Parse LLM output into (q, a) pairs. Be tolerant of formatting noise."""
    out: list[tuple[str, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Strip leading numbering like "1.", "1)", "Variant 1:"
        for prefix in ("1.", "2.", "3.", "1)", "2)", "3)", "Variant 1:", "Variant 2:"):
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
                break
        if "|" in line:
            left, right = line.split("|", 1)
            q = left.strip()
            a = right.strip()
            for p in ("Q:", "Q =", "Question:"):
                if q.startswith(p):
                    q = q[len(p):].strip()
            for p in ("A:", "A =", "Answer:"):
                if a.startswith(p):
                    a = a[len(p):].strip()
            if q and a:
                out.append((q, a))
    if len(out) < n_expected:
        log.warning("Only parsed %d/%d variants from line: %s", len(out), n_expected, text[:200])
    return out[:n_expected]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    p = argparse.ArgumentParser(description="Generate high-cos hn candidates via LLM")
    p.add_argument("--warmup", default="cache/crag_balanced/warmup.jsonl",
                   help="Warmup JSONL with qid/question/answers")
    p.add_argument("--out", default="cache/crag_balanced/v7_candidates.jsonl",
                   help="Output JSONL of candidates")
    p.add_argument("--n-variants", type=int, default=2,
                   help="Number of hn variants per warmup query (default 2)")
    p.add_argument("--n-warmup", type=int, default=None,
                   help="Optional: only process first N warmup (for testing)")
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--rpm", type=int, default=60,
                   help="Per-minute rate limit (sleep 60/rpm sec between calls)")
    args = p.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        log.error("Env var %s is not set", args.api_key_env)
        sys.exit(1)

    # ── Build LLM client (reuse experiments.common.build_llm) ─────────────
    from attrhc.config import LLMConfig
    from attrhc.llm.base import build_llm
    llm = build_llm(LLMConfig(
        backend=args.backend, model_id=args.model,
        base_url=args.base_url, api_key_env=args.api_key_env,
        seed=42,
    ))

    # ── Load warmup ─────────────────────────────────────────────────────────
    warmup = []
    with open(args.warmup) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            warmup.append(d)
    if args.n_warmup is not None:
        warmup = warmup[: args.n_warmup]
    log.info("Loaded %d warmup examples", len(warmup))

    # ── Resume from existing file if present ───────────────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_qids: set[str] = set()
    if out_path.exists():
        with out_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                done_qids.add(d["src_qid"])
        log.info("Resume: %d already done, %d remaining", len(done_qids), len(warmup) - len(done_qids))

    sleep_s = 60.0 / max(args.rpm, 1)
    n_done_this_run = 0
    n_skipped = 0
    n_failed = 0
    f_out = out_path.open("a", buffering=1)  # line-buffered

    for i, ex in enumerate(warmup):
        qid = ex.get("qid", f"warmup_{i}")
        if qid in done_qids:
            n_skipped += 1
            continue
        q = ex["question"]
        a = ex.get("answers", [""])[0] if ex.get("answers") else ""

        prompt = _USER_TMPL.format(q=q, a=a, n_variants=args.n_variants)
        try:
            resp = llm.generate(prompt, system=_SYSTEM)
            text = resp.text.strip()
        except Exception as exc:
            log.warning("[%s] LLM call failed: %s", qid, exc)
            n_failed += 1
            time.sleep(sleep_s)
            continue

        variants = _parse_variants(text, args.n_variants)
        for hn_q, hn_a in variants:
            f_out.write(json.dumps({
                "src_qid": qid,
                "src_q": q,
                "src_a": a,
                "hn_q": hn_q,
                "hn_a": hn_a,
                "src": "llm",
            }) + "\n")
        n_done_this_run += 1
        if (n_done_this_run + n_skipped) % 10 == 0:
            log.info("progress: %d/%d done, %d skipped, %d failed",
                     n_done_this_run, len(warmup) - n_skipped, n_skipped, n_failed)
        time.sleep(sleep_s)

    f_out.close()
    log.info("=== Done: %d new candidates, %d skipped, %d failed ===",
             n_done_this_run, n_skipped, n_failed)


if __name__ == "__main__":
    sys.exit(main())
