"""Feasibility Experiment: TypedSubmodular vs PlainRAG Retrieval Coverage.

Validates the core hypothesis: greedy submodular coverage over typed candidate
pools retrieves more gold evidence than plain dense retrieval for
multi-constraint questions.

Compares:
  PlainRAG       – SkylineRetriever.retrieve_with_seed (dense cosine)
  TypedSubmodular – TypedSubmodularRetriever.retrieve_submodular
                    (Phase 1 typed pool + Phase 2 greedy Δf + Phase 3 D_miss)

Both methods use the same enriched ContentDB (entity_embs / time_ranges /
numeric_vals / geo_embs extracted by DocEnricher).

Sub-goals are extracted from the question text via spaCy NER — no LLM calls.
This isolates retrieval improvements from decomposition quality.

Metrics (per stratum, n_dims grouping):
  gold_recall@K  = |retrieved ∩ gold_docs| / |gold_docs|
  all_covered@K  = 1 if all gold docs retrieved

Usage:
    python -m experiments.exp_typed_submodular \\
        --limit 2000 \\
        --per-stratum 100 \\
        --top-k-list 3 5 10 20 \\
        --encoder-type openai --embedding-model text-embedding-3-small \\
        --out results/exp_typed_submodular
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import FrozenSet

import numpy as np

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.decompose.schema import (
    AttrType,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SubGoal,
    TimeSubGoal,
)
from attrhc.retrieval.typed_submodular import TypedSubmodularRetriever
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import QAExample, build_loader, take
from experiments.common import build_pipeline, seed_db_from_examples
from deprecated.experiments.exp_motivation import (
    STRATA_ORDER,
    N_DIMS,
    label_constraints,
    stratum_label,
)

log = logging.getLogger("exp_typed_submodular")


# ── Date parsing helper ───────────────────────────────────────────────────────

def _date_text_to_iso(text: str) -> tuple[str | None, str | None]:
    """Convert a spaCy DATE/TIME entity string to (start_iso, end_iso)."""
    text = text.strip()

    # Pure 4-digit year: "2020"
    if re.fullmatch(r"\d{4}", text):
        y = int(text)
        return f"{y}-01-01", f"{y}-12-31"

    # Decade: "1990s", "the 1990s"
    m = re.search(r"\b(\d{4})s\b", text)
    if m:
        y = int(m.group(1))
        return f"{y}-01-01", f"{y + 9}-12-31"

    # Try dateutil for richer expressions
    try:
        from dateutil import parser as dp
        from datetime import datetime
        dt = dp.parse(text, default=datetime(1970, 1, 1))
        iso = dt.strftime("%Y-%m-%d")
        return iso, iso
    except Exception:
        pass

    # Fallback: extract first 4-digit year
    ym = re.search(r"\b(\d{4})\b", text)
    if ym:
        y = int(ym.group(1))
        return f"{y}-01-01", f"{y}-12-31"

    return None, None


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

_ENTITY_LABELS = {"PERSON", "ORG", "PRODUCT", "EVENT", "WORK_OF_ART", "NORP", "FAC"}
_GEO_LABELS = {"GPE", "LOC"}
_TIME_LABELS = {"DATE", "TIME"}
_NUM_LABELS = {"MONEY", "QUANTITY", "PERCENT", "CARDINAL"}


# ── Sub-goal extraction from spaCy NER ───────────────────────────────────────

def question_to_subgoals(question: str, nlp) -> list[SubGoal]:
    """Extract typed SubGoal objects from a question using spaCy NER.

    No LLM calls.  Values come directly from named entity recognition.
    Sub-goals with duplicate surface text are deduplicated.
    """
    doc = nlp(question)
    sub_goals: list[SubGoal] = []
    seen: set[str] = set()

    for ent in doc.ents:
        text = ent.text.strip()
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        label = ent.label_

        if label in _ENTITY_LABELS:
            sub_goals.append(EntitySubGoal(type=AttrType.ENTITY, value=text))
        elif label in _GEO_LABELS:
            sub_goals.append(GeoSubGoal(name=text))
        elif label in _TIME_LABELS:
            start_iso, end_iso = _date_text_to_iso(text)
            if start_iso:
                sub_goals.append(TimeSubGoal(start=start_iso, end=end_iso or start_iso))
        elif label in _NUM_LABELS:
            # Skip pure-year cardinals (already captured by DATE)
            if re.fullmatch(r"\d{4}", text):
                continue
            m = _NUM_RE.search(text)
            if m:
                try:
                    sub_goals.append(NumericSubGoal(value=float(m.group())))
                except ValueError:
                    pass

    return sub_goals


def encode_subgoals(
    sub_goals: list[SubGoal],
    text_enc,
    text_dim: int,
) -> dict[int, np.ndarray]:
    """Encode sub-goals using text encoder.

    TIME / NUMERIC phi functions use structured values (ISO timestamps,
    float value), not the embedding — so we pass a zero vector for them.
    ENTITY / GEO phi uses cosine over the embedding, so we encode those.
    """
    out: dict[int, np.ndarray] = {}
    text_items: list[tuple[int, str]] = []

    for i, sg in enumerate(sub_goals):
        if isinstance(sg, EntitySubGoal):
            val = str(sg.value or "")
            if val:
                text_items.append((i, val))
            else:
                out[i] = np.zeros(text_dim, dtype=np.float32)
        elif isinstance(sg, GeoSubGoal):
            if sg.name:
                text_items.append((i, sg.name))
            else:
                out[i] = np.zeros(text_dim, dtype=np.float32)
        else:
            # TIME, NUMERIC: phi doesn't use embedding; zero is fine
            out[i] = np.zeros(text_dim, dtype=np.float32)

    if text_items:
        indices, texts = zip(*text_items)
        embs = text_enc.encode(list(texts))
        for idx, emb in zip(indices, embs):
            out[idx] = np.asarray(emb, dtype=np.float32)

    return out


# ── Gold title helpers ────────────────────────────────────────────────────────

def passage_title(text: str) -> str:
    idx = text.find(": ")
    return text[:idx].strip() if idx > 0 else text[:60].strip()


# ── Per-example coverage computation ─────────────────────────────────────────

def run_single(
    ex: QAExample,
    plain_retriever,
    typed_retriever: TypedSubmodularRetriever,
    text_enc,
    text_dim: int,
    nlp,
    top_k_list: list[int],
) -> dict:
    """Run PlainRAG, ScoreSum, and TypedSubmodular for one example at all K values."""
    max_k = max(top_k_list)
    gold_titles = set(ex.gold_doc_ids)

    # ── PlainRAG ────────────────────────────────────────────────────────────
    plain_hits = plain_retriever.retrieve_with_seed(ex.question, seed_ids=[], top_k=max_k)
    plain_titles = [passage_title(d.text) for d, _ in plain_hits]

    # ── Shared typed sub-goals (reused by ScoreSum and TypedSubmodular) ─────
    q_emb = np.asarray(text_enc.encode([ex.question])[0], dtype=np.float32)
    sub_goals = question_to_subgoals(ex.question, nlp)
    sg_embs = encode_subgoals(sub_goals, text_enc, text_dim)

    # ── ScoreSum: pointwise Σ_k phi(d, D_k) aggregation ────────────────────
    scoresum_hits = typed_retriever.retrieve_scoresum(
        sub_goals=sub_goals,
        sg_embeddings=sg_embs,
        query_emb=q_emb,
        budget=max_k,
    )
    scoresum_titles = [passage_title(d.text) for d, _ in scoresum_hits]

    # ── TypedSubmodular: greedy set-wise coverage ───────────────────────────
    typed_hits = typed_retriever.retrieve_submodular(
        sub_goals=sub_goals,
        sg_embeddings=sg_embs,
        query_emb=q_emb,
        budget=max_k,
    )
    typed_titles = [passage_title(d.text) for d, _ in typed_hits]

    row: dict = {
        "qid": ex.qid,
        "question": ex.question,
        "gold_titles": list(gold_titles),
        "n_gold": len(gold_titles),
        "n_subgoals": len(sub_goals),
        "subgoal_types": [type(sg).__name__ for sg in sub_goals],
    }

    for k in top_k_list:
        plain_k      = set(plain_titles[:k])
        scoresum_k   = set(scoresum_titles[:k])
        typed_k      = set(typed_titles[:k])
        n_g = max(1, len(gold_titles))

        row[f"plain_recall@{k}"]     = round(len(plain_k    & gold_titles) / n_g, 4)
        row[f"scoresum_recall@{k}"]  = round(len(scoresum_k & gold_titles) / n_g, 4)
        row[f"typed_recall@{k}"]     = round(len(typed_k    & gold_titles) / n_g, 4)
        row[f"plain_all@{k}"]        = int(len(plain_k    & gold_titles) == len(gold_titles))
        row[f"scoresum_all@{k}"]     = int(len(scoresum_k & gold_titles) == len(gold_titles))
        row[f"typed_all@{k}"]        = int(len(typed_k    & gold_titles) == len(gold_titles))

    return row


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=2000)
    p.add_argument("--per-stratum", type=int, default=100)
    p.add_argument("--min-stratum", type=int, default=20)
    p.add_argument("--top-k-list", type=int, nargs="+", default=[3, 5, 10, 20])
    p.add_argument("--seed", type=int, default=42)
    # Encoder
    p.add_argument("--encoder-type", default="openai", choices=["local", "openai"])
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    # TypedSubmodular hyperparams
    p.add_argument("--phase1-per-dim", type=int, default=20)
    p.add_argument("--plain-pool-n", type=int, default=30)
    p.add_argument("--coverage-threshold", type=float, default=0.6)
    # Output
    p.add_argument("--out", default="results/exp_typed_submodular")
    return p.parse_args()


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)

    import spacy
    log.info("Loading spaCy...")
    nlp = spacy.load("en_core_web_sm")

    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
        embedding_model=args.embedding_model,
    )
    llm_cfg = LLMConfig(
        backend="openai_compat",
        model_id="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key_env=args.embedding_api_key_env,
    )

    log.info("Building pipeline (enrich_docs=True for typed phi scores)...")
    bundle = build_pipeline(encoder_cfg, CacheConfig(max_capacity=0), llm_cfg, enrich_docs=True)
    text_enc = bundle.text_enc
    plain_retriever = bundle.retriever  # SkylineRetriever (PlainRAG path)

    # Infer embedding dim
    if hasattr(text_enc, "dim"):
        text_dim = int(text_enc.dim)
    else:
        text_dim = encoder_cfg.text_dim

    typed_retriever = TypedSubmodularRetriever(
        db=bundle.db,
        encoder=text_enc,
        coverage_threshold=args.coverage_threshold,
        phase1_per_dim=args.phase1_per_dim,
        plain_pool_n=args.plain_pool_n,
    )

    # ── Load & stratify ──────────────────────────────────────────────────────
    log.info("Loading HotpotQA (limit=%d)...", args.limit)
    loader = build_loader("hotpotqa")
    all_exs = take(loader(limit=args.limit), args.limit)

    log.info("Annotating constraint dimensions...")
    strata: dict[str, list[QAExample]] = defaultdict(list)
    for ex in all_exs:
        if not ex.gold_doc_ids:
            continue
        dims = label_constraints(ex.question, nlp)
        sl = stratum_label(dims)
        strata[sl].append(ex)

    log.info("Stratum sizes (with gold docs):")
    for sl in STRATA_ORDER:
        log.info("  %-24s %d", sl, len(strata.get(sl, [])))

    rng = np.random.default_rng(args.seed)
    selected: list[tuple[QAExample, str]] = []
    for sl in STRATA_ORDER:
        pool = strata.get(sl, [])
        if len(pool) < args.min_stratum:
            continue
        n_take = min(len(pool), args.per_stratum)
        idx = rng.choice(len(pool), n_take, replace=False)
        for i in idx:
            selected.append((pool[i], sl))

    log.info("Total examples selected: %d", len(selected))

    # ── Seed ContentDB with enriched docs ───────────────────────────────────
    log.info("Seeding ContentDB with enriched contexts (DocEnricher active)...")
    seed_db_from_examples(bundle.db, text_enc, [ex for ex, _ in selected], enricher=bundle.enricher)
    log.info("ContentDB: %d docs", len(bundle.db._docs))

    # ── Run coverage comparison ───────────────────────────────────────────────
    rows: list[dict] = []
    for i, (ex, sl) in enumerate(selected):
        row = run_single(ex, plain_retriever, typed_retriever, text_enc, text_dim, nlp, args.top_k_list)
        row["stratum"] = sl
        row["n_dims"] = N_DIMS.get(sl, 0)
        rows.append(row)

        if (i + 1) % 50 == 0:
            log.info("[%d/%d] stratum=%s", i + 1, len(selected), sl)

    # ── Aggregate ─────────────────────────────────────────────────────────────
    def agg(subset: list[dict], k: int) -> dict:
        if not subset:
            return {}
        n = len(subset)
        return {
            "n": n,
            f"plain_recall@{k}":    round(sum(r[f"plain_recall@{k}"]    for r in subset) / n, 4),
            f"scoresum_recall@{k}": round(sum(r[f"scoresum_recall@{k}"] for r in subset) / n, 4),
            f"typed_recall@{k}":    round(sum(r[f"typed_recall@{k}"]    for r in subset) / n, 4),
            f"plain_all@{k}":       round(sum(r[f"plain_all@{k}"]       for r in subset) / n, 4),
            f"scoresum_all@{k}":    round(sum(r[f"scoresum_all@{k}"]    for r in subset) / n, 4),
            f"typed_all@{k}":       round(sum(r[f"typed_all@{k}"]       for r in subset) / n, 4),
        }

    stratum_summary: dict = {}
    for sl in STRATA_ORDER:
        sl_rows = [r for r in rows if r["stratum"] == sl]
        if not sl_rows:
            continue
        entry: dict = {"n_dims": N_DIMS.get(sl, 0)}
        for k in args.top_k_list:
            entry.update(agg(sl_rows, k))
        stratum_summary[sl] = entry

    ndim_summary: dict = {}
    for nd in [1, 2, 3, 4]:
        nd_rows = [r for r in rows if r["n_dims"] == nd]
        if not nd_rows:
            continue
        entry = {}
        for k in args.top_k_list:
            entry.update(agg(nd_rows, k))
        ndim_summary[nd] = entry

    summary = {
        "n_total": len(rows),
        "top_k_list": args.top_k_list,
        "stratum_summary": stratum_summary,
        "ndim_summary": {str(k): v for k, v in ndim_summary.items()},
        "config": vars(args),
    }

    out_dir = ensure_dir(Path(args.out))
    write_jsonl(out_dir / "per_query.jsonl", rows)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ── Print comparison table ────────────────────────────────────────────────
    print(f"\n{'='*130}")
    print(f"TypedSubmodular vs ScoreSum vs PlainRAG  |  {len(rows)} queries  |  HotpotQA")
    print(f"{'='*130}")

    for k_focus in args.top_k_list:
        print(f"\n--- gold_recall@{k_focus} ---")
        header = (f"{'stratum':<24} {'n':>5}"
                  f"  {'plain':>8}  {'scoresum':>8}  {'submod':>8}"
                  f"  {'Δss':>7}  {'Δsm':>7}"
                  f"  {'pl_all':>7}  {'ss_all':>7}  {'sm_all':>7}")
        print(header)
        print("-" * len(header))
        for sl in STRATA_ORDER:
            if sl not in stratum_summary:
                continue
            s = stratum_summary[sl]
            pr  = s[f"plain_recall@{k_focus}"]
            sr  = s[f"scoresum_recall@{k_focus}"]
            tr  = s[f"typed_recall@{k_focus}"]
            pa  = s[f"plain_all@{k_focus}"]
            sa  = s[f"scoresum_all@{k_focus}"]
            ta  = s[f"typed_all@{k_focus}"]
            print(
                f"{sl:<24} {s['n']:>5}"
                f"  {pr:>8.3f}  {sr:>8.3f}  {tr:>8.3f}"
                f"  {sr-pr:>+7.3f}  {tr-pr:>+7.3f}"
                f"  {pa:>7.3f}  {sa:>7.3f}  {ta:>7.3f}"
            )

    print(f"\n--- Grouped by n_dims (recall) ---")
    for k_focus in args.top_k_list:
        print(f"\n  @{k_focus}:")
        for nd in [1, 2, 3, 4]:
            g = ndim_summary.get(nd)
            if not g:
                continue
            pr = g[f"plain_recall@{k_focus}"]
            sr = g[f"scoresum_recall@{k_focus}"]
            tr = g[f"typed_recall@{k_focus}"]
            pa = g[f"plain_all@{k_focus}"]
            sa = g[f"scoresum_all@{k_focus}"]
            ta = g[f"typed_all@{k_focus}"]
            print(
                f"    n_dims={nd}  n={g['n']}  "
                f"plain={pr:.3f}  scoresum={sr:.3f}({sr-pr:+.3f})  "
                f"submod={tr:.3f}({tr-pr:+.3f})  "
                f"| all: plain={pa:.3f}  ss={sa:.3f}  sm={ta:.3f}"
            )

    log.info("Results written to %s", out_dir)


if __name__ == "__main__":
    main()
