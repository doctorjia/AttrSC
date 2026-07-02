"""Generate enhanced CRAG hard negatives v2 — three strategies for a true threshold dilemma.

Problem with v1 hard negatives:
  max-cos(hard_neg, warmup) = 0.847, mean = 0.613
  → 0% of hard_neg reach threshold=0.85 → FP=0 for ALL systems → no differentiation

Goal: hard_neg distribution overlaps with paraphrase range (mean=0.948, min=0.827)
so that a fixed threshold cannot simultaneously keep FP low and recall high.

Strategy A — semantic_neighbor (CRAG mining, cos ∈ [0.78, 0.87)):
  Embed all CRAG questions; for each non-warmup question find max-cos vs warmup pool.
  Keep those with cos ∈ [0.78, 0.87) AND F1(answers) ≤ 0.1.
  These are topically related questions with genuinely different answers.

Strategy B — entity_swap (LLM-generated, cos ≥ 0.87):
  For each warmup question, LLM generates a variant replacing ONE key entity with a
  different entity of the same type (different person, team, company, movie, etc.).
  Entity-only changes yield cos ≈ 0.88–0.97.  CRAG-mined pairs supplement if available.

Strategy C — temporal_swap (LLM-generated, cos ≥ 0.88):
  For warmup questions about time-varying facts, LLM generates a variant with a
  different year/period.  Year-only changes yield cos ≈ 0.93–0.98, overlapping
  deeply with the paraphrase range — the strongest test of the threshold dilemma.
  Requires OpenAI-compatible LLM API.

Output (per --out directory):
  warmup.jsonl         — copy of input warmup (unchanged)
  test_no_para.jsonl   — 450 hard_neg (A+B+C) + 150 novel = 600 rows
  After running gen_crag_paraphrase.py and --merge:
  test.jsonl           — 400 para + 450 hard_neg + 150 novel = 1000 rows

Usage:
    # Main generation (A+B from CRAG, C from LLM)
    python -m experiments.gen_crag_hardneg_v2 \\
        --crag    datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2 \\
        --warmup  cache/crag_balanced/warmup.jsonl \\
        --out     cache/crag_balanced_v2 \\
        [--text-model BAAI/bge-base-en-v1.5] \\
        [--model gpt-4.1-mini] [--api-key-env OPENAI_API_KEY] \\
        [--n-each 150] [--seed 42] [--skip-C]

    # Merge paraphrases (run gen_crag_paraphrase.py first)
    python -m experiments.gen_crag_hardneg_v2 --merge \\
        --no-para cache/crag_balanced_v2/test_no_para.jsonl \\
        --para    cache/crag_balanced_v2/paraphrases.jsonl \\
        --out     cache/crag_balanced_v2/test.jsonl
"""
from __future__ import annotations

import argparse
import bz2
import json
import logging
import os
import random
import shutil
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from attrhc.utils.io import write_jsonl

log = logging.getLogger(__name__)

DOMAINS: list[str] = ["finance", "movie", "open", "sports", "music"]

# Cosine ranges for each strategy
_COS_A_LOW,  _COS_A_HIGH  = 0.78, 0.87   # semantic neighbors (CRAG mining)
_COS_B_MIN                = 0.87          # entity-swap (LLM), CRAG supplement >= 0.87
_COS_C_MIN                = 0.88          # temporal swap (LLM) minimum

# Answer-overlap threshold to consider answers "different"
_MAX_F1_DIFF = 0.15

# Novel question types (unchanged from v1)
_NOVEL_TYPES = {"multi-hop", "set", "post-processing"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def _f1(pred: str, gold: str) -> float:
    p_toks = set(_normalize_answer(pred).split())
    g_toks = set(_normalize_answer(gold).split())
    if not p_toks or not g_toks:
        return 0.0
    common = len(p_toks & g_toks)
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec  = common / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def _meta(row: dict) -> dict:
    return {k: row[k] for k in (
        "domain", "question_type", "static_or_dynamic", "split", "query_time"
    ) if k in row}


def _to_hardneg_row(
    crag_row: dict,
    stratum: str,
    hard_neg_type: str,
    original_qid: str,
    cos_to_warmup: float,
    extra: dict | None = None,
) -> dict:
    out: dict[str, Any] = {
        "qid":          str(crag_row.get("interaction_id", crag_row.get("qid", ""))),
        "question":     crag_row.get("query") or crag_row.get("question") or "",
        "answers":      [str(crag_row.get("answer") or "")],
        "type":         stratum,
        "original_qid": original_qid,
        "hard_neg_type": hard_neg_type,
        "cos_to_warmup": round(cos_to_warmup, 4),
        "meta":         _meta(crag_row) if "domain" in crag_row else {},
    }
    if extra:
        out.update(extra)
    return out


def _balance_by_domain(
    candidates: list[dict],
    n: int,
    rng: random.Random,
    domain_key: str = "domain",
) -> list[dict]:
    """Pick up to n candidates, balanced across domains."""
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for c in candidates:
        dom = c.get("row", c).get("meta", {}).get(domain_key) or c.get("row", c).get("domain", "unknown")
        by_domain[dom].append(c)

    per_domain = max(1, n // len(DOMAINS))
    selected: list[dict] = []
    for dom in DOMAINS:
        pool = by_domain.get(dom, [])
        # already sorted by cos descending; take top per_domain
        selected.extend(pool[:per_domain])

    # top-up with remaining candidates if short
    selected_set = {id(x) for x in selected}
    remainder = [c for c in candidates if id(c) not in selected_set]
    rng.shuffle(remainder)
    while len(selected) < n and remainder:
        selected.append(remainder.pop(0))

    rng.shuffle(selected)
    return selected[:n]


# ── Embedding ─────────────────────────────────────────────────────────────────

def _embed_batch(texts: list[str], model_name: str, batch_size: int = 64) -> np.ndarray:
    """Encode texts with sentence-transformers; returns (N, dim) float32 array."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    embs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 200,
    )
    return np.asarray(embs, dtype=np.float32)


# ── Strategy A: CRAG semantic-neighbor mining ─────────────────────────────────

def mine_strategy_a(
    crag_rows: list[dict],
    warmup_rows: list[dict],
    warmup_embs: np.ndarray,
    crag_embs: np.ndarray,
    warmup_qids: set,
    n: int,
    rng: random.Random,
) -> list[dict]:
    """Mine Strategy A candidates from CRAG: cos ∈ [_COS_A_LOW, _COS_A_HIGH)."""
    log.info("Mining Strategy A (cos [%.2f, %.2f)) from %d CRAG rows ...",
             _COS_A_LOW, _COS_A_HIGH, len(crag_rows))

    candidates: list[dict] = []
    batch = 256
    for start in range(0, len(crag_rows), batch):
        batch_embs = crag_embs[start:start + batch]
        cos_mat    = batch_embs @ warmup_embs.T          # (B, n_warmup)
        max_cos    = cos_mat.max(axis=1)
        best_idx   = cos_mat.argmax(axis=1)

        for row, mc, bi in zip(crag_rows[start:start + batch], max_cos, best_idx):
            qid = str(row.get("interaction_id", ""))
            if qid in warmup_qids or mc < _COS_A_LOW or mc >= _COS_A_HIGH:
                continue
            best_warmup = warmup_rows[bi]
            crag_ans   = str(row.get("answer") or "")
            warmup_ans = best_warmup["answers"][0] if best_warmup.get("answers") else ""
            if _f1(crag_ans, warmup_ans) > _MAX_F1_DIFF:
                continue
            candidates.append({
                "row": _to_hardneg_row(
                    row, "typed_hard_neg", "semantic_neighbor",
                    original_qid=best_warmup["qid"], cos_to_warmup=float(mc),
                ),
                "cos": float(mc),
            })

    candidates.sort(key=lambda x: -x["cos"])
    rows = _select_balanced_rows([c["row"] for c in candidates], n, rng)
    log.info("Strategy A: %d raw candidates → %d selected  cos mean=%.3f  max=%.3f",
             len(candidates), len(rows),
             np.mean([r["cos_to_warmup"] for r in rows]) if rows else 0,
             max((r["cos_to_warmup"] for r in rows), default=0))
    return rows


def _select_balanced_rows(
    rows: list[dict],
    n: int,
    rng: random.Random,
) -> list[dict]:
    """Balance formatted hard-neg rows across domains, keeping highest-cos first."""
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        dom = r.get("meta", {}).get("domain", "unknown")
        by_domain[dom].append(r)

    per_domain = max(1, n // len(DOMAINS))
    selected: list[dict] = []
    seen_qids: set[str] = set()

    for dom in DOMAINS:
        pool = by_domain.get(dom, [])
        count = 0
        for r in pool:
            if r["qid"] not in seen_qids and count < per_domain:
                selected.append(r)
                seen_qids.add(r["qid"])
                count += 1

    # top-up
    for r in rows:
        if len(selected) >= n:
            break
        if r["qid"] not in seen_qids:
            selected.append(r)
            seen_qids.add(r["qid"])

    rng.shuffle(selected)
    return selected[:n]


# ── Strategy B: LLM entity-swap ──────────────────────────────────────────────

_ENTITY_SWAP_SYSTEM = """\
You are a question variant generator for an NLP research dataset.
Given a factual question about a specific entity (person, team, company, movie, song, etc.),
generate variant questions by swapping ONE key entity for a DIFFERENT entity of the SAME TYPE.

Rules:
1. Keep the question template (structure, phrasing) IDENTICAL — change ONLY the key entity.
2. Replace the entity with a well-known different entity (same type, different answer).
3. Each variant MUST have a DIFFERENT answer than the original.
4. Also generate the expected answer to each variant.
5. Choose entities you are confident about. If uncertain, write "unknown" as answer.

Output format — exactly N lines, each:
QUESTION: <variant question> | ANSWER: <expected answer>

No numbering, no extra text.\
"""

_ENTITY_SWAP_TMPL = """\
Original question: {question}
Original answer: {answer}

Generate {n} variants by swapping the key entity for a different entity of the same type.
Keep question structure identical. Each variant must have a DIFFERENT answer.
Output {n} lines: QUESTION: <variant> | ANSWER: <answer>\
"""


def generate_strategy_b(
    warmup_rows: list[dict],
    warmup_embs: np.ndarray,
    text_model: str,
    llm,
    n_target: int,
    out_checkpoint: Path,
    rng: random.Random,
    crag_supplement: list[dict] | None = None,
) -> list[dict]:
    """Generate entity-swap hard negatives (Strategy B) via LLM.

    Supplements with high-cos CRAG-mined pairs (cos >= _COS_B_MIN) if provided.
    """
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer(text_model)

    done_rows: list[dict] = []
    done_qids: set[str] = set()
    if out_checkpoint.exists():
        for line in out_checkpoint.read_text().splitlines():
            try:
                r = json.loads(line)
                done_rows.append(r)
                done_qids.add(r.get("source_qid", ""))
            except Exception:
                pass
        log.info("Strategy B checkpoint: %d entity-swap rows already generated", len(done_rows))

    # Start with any CRAG-mined high-cos pairs
    if crag_supplement:
        for r in crag_supplement:
            if r.get("cos_to_warmup", 0) >= _COS_B_MIN:
                done_rows.append(r)

    n_per_q = max(2, (n_target * 3) // max(len(warmup_rows), 1) + 1)

    with out_checkpoint.open("a") as ckpt_f:
        for warmup_row in warmup_rows:
            if len(done_rows) >= n_target * 3:
                break
            qid = warmup_row["qid"]
            if qid in done_qids:
                continue

            question = warmup_row["question"]
            answer   = warmup_row["answers"][0] if warmup_row.get("answers") else ""

            try:
                prompt = _ENTITY_SWAP_TMPL.format(question=question, answer=answer, n=n_per_q)
                resp = llm.generate(prompt, system=_ENTITY_SWAP_SYSTEM, temperature=0.85,
                                    max_new_tokens=n_per_q * 60)
                variants = _parse_temporal_variants(resp.text)   # same parsing logic
            except Exception as exc:
                log.warning("LLM error (B) for qid=%s: %s", qid, exc)
                time.sleep(1)
                continue

            if not variants:
                done_qids.add(qid)
                continue

            v_questions = [v[0] for v in variants]
            v_embs = st_model.encode(v_questions, normalize_embeddings=True,
                                     show_progress_bar=False)
            wu_idx = next((i for i, r in enumerate(warmup_rows) if r["qid"] == qid), None)
            if wu_idx is None:
                continue
            wu_emb = warmup_embs[wu_idx]

            for (v_q, v_a), v_emb in zip(variants, v_embs):
                cos = float(wu_emb @ v_emb)
                if cos < _COS_B_MIN:
                    continue
                if _f1(v_a, answer) > _MAX_F1_DIFF and v_a.lower() != "unknown":
                    continue
                if _f1(v_q, question) > 0.85:
                    continue

                raw: dict[str, Any] = {
                    "interaction_id": f"B_{qid}_{len(done_rows)}",
                    "query": v_q,
                    "answer": v_a,
                    "domain": warmup_row.get("meta", {}).get("domain", ""),
                    "question_type": "entity_swap",
                    "static_or_dynamic": warmup_row.get("meta", {}).get("static_or_dynamic", ""),
                    "split": 0,
                    "query_time": "",
                }
                row = _to_hardneg_row(
                    raw, "typed_hard_neg", "entity_swap",
                    original_qid=qid, cos_to_warmup=cos,
                    extra={"source": "llm_generated"},
                )
                row["source_qid"] = qid
                done_rows.append(row)
                ckpt_f.write(json.dumps(row, ensure_ascii=False) + "\n")

            done_qids.add(qid)

    done_rows.sort(key=lambda r: -r.get("cos_to_warmup", 0))
    selected = _select_balanced_rows(done_rows, n_target, rng)

    log.info("Strategy B selected: %d  cos mean=%.3f  min=%.3f  max=%.3f",
             len(selected),
             np.mean([r["cos_to_warmup"] for r in selected]) if selected else 0,
             min((r["cos_to_warmup"] for r in selected), default=0),
             max((r["cos_to_warmup"] for r in selected), default=0))
    return selected


# ── Strategy C: LLM temporal swap ─────────────────────────────────────────────

_TEMPORAL_SYSTEM = """\
You are a question variant generator for an NLP research dataset.
Given a question about a fact that may vary by year or time period, generate VARIANT questions
by changing only the time reference (year, season, quarter, date range, etc.).

Rules:
1. Change ONLY the time reference to a different period (e.g., 2023 → 2021, or add a year if missing).
2. Keep ALL entity names and the question structure EXACTLY as in the original.
3. Each variant MUST logically have a DIFFERENT answer than the original (choose a period where
   the answer is known to differ, not a trivially same-answer period).
4. Also generate the expected answer to each variant (provide your best factual answer;
   if uncertain write "unknown").
5. If the question has NO natural time dimension, generate a variant that swaps the key entity
   or condition for something that gives a different answer (keep structure identical).

Output format — exactly N lines, each:
QUESTION: <variant question> | ANSWER: <expected answer>

No numbering, no extra text.\
"""

_TEMPORAL_TMPL = """\
Original question: {question}
Original answer: {answer}

Generate {n} variants with different time references (or entity swaps if no time reference).
Each variant must have a DIFFERENT answer than the original.
Output {n} lines in format: QUESTION: <variant> | ANSWER: <answer>\
"""


def _parse_temporal_variants(text: str) -> list[tuple[str, str]]:
    """Parse LLM output into (question, answer) pairs."""
    results = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        # Remove leading numbering like "1. " or "1) "
        line = re.sub(r"^\d+[.)]\s*", "", line)
        if "QUESTION:" in line and "ANSWER:" in line:
            q_part = line.split("QUESTION:")[1].split("|")[0].strip()
            a_part = line.split("ANSWER:")[1].strip() if "ANSWER:" in line else ""
            if q_part:
                results.append((q_part, a_part))
    return results


def _candidate_warmup_for_C(warmup_rows: list[dict]) -> list[dict]:
    """Select warmup questions suitable for temporal swap."""
    year_pat = re.compile(r"\b(20\d{2}|19\d{2})\b")
    scored: list[tuple[int, dict]] = []
    for r in warmup_rows:
        q = r.get("question", "")
        score = 0
        if year_pat.search(q):
            score += 3                          # explicit year → best candidates
        qt = r.get("meta", {}).get("question_type", "")
        sd = r.get("meta", {}).get("static_or_dynamic", "")
        if qt == "simple_w_condition":
            score += 2
        if sd in ("dynamic", "slow-changing"):
            score += 2
        if score > 0:
            scored.append((score, r))
    # Sort by score desc, then shuffle within same score
    scored.sort(key=lambda x: -x[0])
    return [r for _, r in scored]


def generate_strategy_c(
    warmup_rows: list[dict],
    warmup_embs: np.ndarray,
    text_model: str,
    llm,
    n_target: int,
    out_checkpoint: Path,
    rng: random.Random,
) -> list[dict]:
    """Generate LLM temporal-swap hard negatives for Strategy C.

    Uses a checkpoint file to support resume.
    Returns list of formatted hard-neg rows.
    """
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer(text_model)

    candidates = _candidate_warmup_for_C(warmup_rows)
    warmup_by_qid = {r["qid"]: r for r in warmup_rows}
    log.info("Strategy C: %d warmup questions suitable for temporal swap", len(candidates))

    # Load checkpoint
    done_rows: list[dict] = []
    done_qids: set[str] = set()
    if out_checkpoint.exists():
        for line in out_checkpoint.read_text().splitlines():
            try:
                r = json.loads(line)
                done_rows.append(r)
                done_qids.add(r.get("source_qid", ""))
            except Exception:
                pass
        log.info("Strategy C checkpoint: %d variants already generated", len(done_rows))

    n_per_q = max(2, (n_target * 3) // max(len(candidates), 1) + 2)  # overshoot × 3 for filtering

    with out_checkpoint.open("a") as ckpt_f:
        for warmup_row in candidates:
            if len(done_rows) >= n_target * 3:
                break  # enough raw material
            qid = warmup_row["qid"]
            if qid in done_qids:
                continue

            question = warmup_row["question"]
            answer   = warmup_row["answers"][0] if warmup_row.get("answers") else ""

            try:
                prompt = _TEMPORAL_TMPL.format(question=question, answer=answer, n=n_per_q)
                resp = llm.generate(prompt, system=_TEMPORAL_SYSTEM, temperature=0.8,
                                    max_new_tokens=n_per_q * 60)
                variants = _parse_temporal_variants(resp.text)
            except Exception as exc:
                log.warning("LLM error for qid=%s: %s", qid, exc)
                time.sleep(1)
                continue

            if not variants:
                log.debug("No variants parsed for qid=%s", qid)
                done_qids.add(qid)
                continue

            # Embed variants, filter by cos >= _COS_C_MIN
            v_questions = [v[0] for v in variants]
            v_embs = st_model.encode(v_questions, normalize_embeddings=True, show_progress_bar=False)
            # cos vs the specific warmup entry
            wu_idx = next((i for i, r in enumerate(warmup_rows) if r["qid"] == qid), None)
            if wu_idx is None:
                continue
            wu_emb = warmup_embs[wu_idx]

            for (v_q, v_a), v_emb in zip(variants, v_embs):
                cos = float(wu_emb @ v_emb)
                if cos < _COS_C_MIN:
                    continue
                # Must be different answer from warmup
                if _f1(v_a, answer) > _MAX_F1_DIFF and v_a.lower() != "unknown":
                    continue
                # Must not duplicate original question
                if _f1(v_q, question) > 0.85:
                    continue

                raw: dict[str, Any] = {
                    "interaction_id": f"C_{qid}_{len(done_rows)}",
                    "query": v_q,
                    "answer": v_a,
                    "domain": warmup_row.get("meta", {}).get("domain", ""),
                    "question_type": "temporal_swap",
                    "static_or_dynamic": "dynamic",
                    "split": 0,
                    "query_time": "",
                }
                row = _to_hardneg_row(
                    raw, "typed_hard_neg", "temporal_swap",
                    original_qid=qid,
                    cos_to_warmup=cos,
                    extra={"source": "llm_generated"},
                )
                row["source_qid"] = qid  # for checkpoint dedup
                done_rows.append(row)
                ckpt_f.write(json.dumps(row, ensure_ascii=False) + "\n")

            done_qids.add(qid)
            log.debug("qid=%s → %d variants above cos=%.2f", qid,
                      sum(1 for r in done_rows if r.get("source_qid") == qid), _COS_C_MIN)

    # Sort by cos desc, select n_target with domain balance
    done_rows.sort(key=lambda r: -r.get("cos_to_warmup", 0))
    selected = _select_balanced_rows(done_rows, n_target, rng)

    log.info("Strategy C selected: %d  cos mean=%.3f  min=%.3f  max=%.3f",
             len(selected),
             np.mean([r["cos_to_warmup"] for r in selected]) if selected else 0,
             min((r["cos_to_warmup"] for r in selected), default=0),
             max((r["cos_to_warmup"] for r in selected), default=0))
    return selected


# ── Novel selection (same as v1) ──────────────────────────────────────────────

def select_novel(
    crag_rows: list[dict],
    warmup_qids: set,
    n: int,
    rng: random.Random,
) -> list[dict]:
    pool = [
        r for r in crag_rows
        if str(r.get("interaction_id", "")) not in warmup_qids
        and r.get("question_type") in _NOVEL_TYPES
        and r.get("answer")
    ]
    rng.shuffle(pool)
    pool = pool[:n]
    return [
        {
            "qid":          str(r["interaction_id"]),
            "question":     r.get("query") or r.get("question") or "",
            "answers":      [str(r.get("answer") or "")],
            "type":         "novel",
            "original_qid": "",
            "meta":         _meta(r),
        }
        for r in pool
    ]


# ── Main generation ────────────────────────────────────────────────────────────

def generate(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load inputs
    log.info("Loading warmup from %s", args.warmup)
    warmup_rows = [json.loads(l) for l in open(args.warmup)]
    log.info("Loaded %d warmup questions", len(warmup_rows))

    log.info("Loading CRAG bz2 from %s", args.crag)
    crag_rows: list[dict] = []
    with bz2.open(args.crag, "rt", encoding="utf-8") as f:
        for line in f:
            crag_rows.append(json.loads(line))
    log.info("Loaded %d CRAG rows", len(crag_rows))

    warmup_qids = {r["qid"] for r in warmup_rows}
    rng = random.Random(args.seed)

    # Embed warmup questions
    log.info("Embedding %d warmup questions with %s ...", len(warmup_rows), args.text_model)
    warmup_embs = _embed_batch([r["question"] for r in warmup_rows], args.text_model)

    # Embed all CRAG questions (needed for A+B)
    log.info("Embedding %d CRAG questions (one-time cost ~30s) ...", len(crag_rows))
    crag_texts = [r.get("query") or r.get("question") or "" for r in crag_rows]
    crag_embs  = _embed_batch(crag_texts, args.text_model)

    # Strategy A: CRAG semantic-neighbor mining (no LLM)
    rows_a = mine_strategy_a(
        crag_rows, warmup_rows, warmup_embs, crag_embs, warmup_qids,
        n=args.n_each, rng=rng,
    )
    if len(rows_a) < args.n_each:
        log.warning("Strategy A: only %d/%d candidates — try lowering --n-each",
                    len(rows_a), args.n_each)

    # Strategy B + C: LLM-based (entity-swap and temporal-swap)
    rows_b: list[dict] = []
    rows_c: list[dict] = []
    llm = None

    # B also uses LLM; always attempt to build llm if key is present
    if True:
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            log.warning("%s not set — skipping Strategy B and C", args.api_key_env)
        else:
            import os as _os
            _os.environ.setdefault(args.api_key_env, api_key)
            from attrhc.llm.openai_compat import OpenAICompat
            llm = OpenAICompat(
                model_id=args.model,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
            )

    if llm is not None:
        # Mine any high-cos CRAG pairs as supplement for B
        crag_supplement_b: list[dict] = []
        batch = 256
        for start in range(0, len(crag_rows), batch):
            batch_embs = crag_embs[start:start + batch]
            cos_mat = batch_embs @ warmup_embs.T
            max_cos = cos_mat.max(axis=1)
            best_idx = cos_mat.argmax(axis=1)
            for row, mc, bi in zip(crag_rows[start:start + batch], max_cos, best_idx):
                qid = str(row.get("interaction_id", ""))
                if qid in warmup_qids or mc < _COS_B_MIN:
                    continue
                best_warmup = warmup_rows[bi]
                crag_ans   = str(row.get("answer") or "")
                warmup_ans = best_warmup["answers"][0] if best_warmup.get("answers") else ""
                if _f1(crag_ans, warmup_ans) <= _MAX_F1_DIFF:
                    crag_supplement_b.append(_to_hardneg_row(
                        row, "typed_hard_neg", "entity_swap",
                        original_qid=best_warmup["qid"], cos_to_warmup=float(mc),
                    ))
        log.info("Strategy B CRAG supplement: %d pairs (cos >= %.2f)", len(crag_supplement_b), _COS_B_MIN)

        rows_b = generate_strategy_b(
            warmup_rows, warmup_embs, args.text_model, llm,
            n_target=args.n_each,
            out_checkpoint=out_dir / "strategy_b_checkpoint.jsonl",
            rng=rng,
            crag_supplement=crag_supplement_b,
        )
        if len(rows_b) < args.n_each:
            log.warning("Strategy B: only %d/%d variants met cos >= %.2f",
                        len(rows_b), args.n_each, _COS_B_MIN)

        if not args.skip_C:
            rows_c = generate_strategy_c(
                warmup_rows, warmup_embs, args.text_model, llm,
                n_target=args.n_each,
                out_checkpoint=out_dir / "strategy_c_checkpoint.jsonl",
                rng=rng,
            )
            if len(rows_c) < args.n_each:
                log.warning("Strategy C: only %d/%d variants met cos >= %.2f",
                            len(rows_c), args.n_each, _COS_C_MIN)
    elif args.skip_C:
        log.info("Strategy B and C skipped (no LLM key or --skip-C)")
    else:
        log.info("Strategy C skipped (--skip-C)")

    # Novel
    rows_novel = select_novel(crag_rows, warmup_qids, n=args.novel, rng=rng)
    log.info("Novel: %d rows", len(rows_novel))

    # Assemble test_no_para.jsonl
    test_rows: list[dict] = rows_a + rows_b + rows_c + rows_novel
    rng.shuffle(test_rows)

    # Save
    shutil.copy(args.warmup, out_dir / "warmup.jsonl")
    write_jsonl(out_dir / "test_no_para.jsonl", test_rows)

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in test_rows:
        counts[r["type"]][r.get("hard_neg_type", r["type"])] += 1

    log.info("Wrote test_no_para.jsonl (%d rows)", len(test_rows))
    log.info("Breakdown: %s", {t: dict(v) for t, v in counts.items()})

    # Print cos distribution summary
    _print_cos_summary("A semantic_neighbor", rows_a)
    _print_cos_summary("B entity_swap",       rows_b)
    _print_cos_summary("C temporal_swap",     rows_c)

    log.info("Next: run gen_crag_paraphrase.py then --merge to add paraphrase stratum")


def _print_cos_summary(name: str, rows: list[dict]) -> None:
    if not rows:
        log.info("  %s: 0 rows", name)
        return
    cos = [r["cos_to_warmup"] for r in rows]
    log.info(
        "  %s: n=%d  mean=%.3f  p25=%.3f  p50=%.3f  p75=%.3f  max=%.3f",
        name, len(cos),
        np.mean(cos), np.percentile(cos, 25), np.percentile(cos, 50),
        np.percentile(cos, 75), np.max(cos),
    )


# ── Merge step ────────────────────────────────────────────────────────────────

def merge(args: argparse.Namespace) -> None:
    no_para = [json.loads(l) for l in open(args.no_para) if l.strip()]
    paras   = [json.loads(l) for l in open(args.para)    if l.strip()]

    para_rows = [
        {**r, "type": "paraphrase",
         "original_qid": r.get("original_qid", r.get("qid", ""))}
        for r in paras
    ]

    rng = random.Random(42)
    all_rows = no_para + para_rows
    rng.shuffle(all_rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, all_rows)

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in all_rows:
        counts[r.get("type", "?")][r.get("hard_neg_type", "-")] += 1

    log.info("Merged test.jsonl: %d rows", len(all_rows))
    for t, sub in sorted(counts.items()):
        log.info("  %-20s %s", t, dict(sub))


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    p = argparse.ArgumentParser(
        description="Generate enhanced CRAG hard negatives v2 (3 strategies)"
    )
    p.add_argument("--crag",        default="datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2")
    p.add_argument("--warmup",      default="cache/crag_balanced/warmup.jsonl")
    p.add_argument("--out",         default="cache/crag_balanced_v2")
    p.add_argument("--text-model",  default="BAAI/bge-base-en-v1.5")
    p.add_argument("--model",       default="gpt-4.1-mini",
                   help="LLM model for Strategy C")
    p.add_argument("--base-url",    default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--n-each",      type=int, default=150,
                   help="Target count per strategy (A, B, C)")
    p.add_argument("--novel",       type=int, default=150)
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--skip-C",      action="store_true",
                   help="Skip Strategy C (LLM temporal swap)")
    # Merge mode
    p.add_argument("--merge",    action="store_true")
    p.add_argument("--no-para",  help="test_no_para.jsonl path (merge mode)")
    p.add_argument("--para",     help="paraphrases.jsonl path (merge mode)")

    args = p.parse_args()

    if args.merge:
        if not args.no_para or not args.para:
            p.error("--merge requires --no-para and --para")
        merge(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
