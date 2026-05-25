"""Motivation Experiment: Single-dimension RAG vs PlainRAG on multi-constraint questions.

Hypothesis: Single-dimension sensitive RAG methods (TimeRAG, EntityRAG, NumericRAG)
perform WORSE than PlainRAG on multi-constraint questions because they only
optimize retrieval for one constraint dimension and miss the others.

Methods (retrieval strategy differs; generation uses the same gpt-4o-mini prompt):
  PlainRAG   -- dense retrieval on full question
  TimeRAG    -- dense retrieval on TIME expressions only (date/year/period)
  EntityRAG  -- dense retrieval on named entities only (person/org/work)
  NumericRAG -- dense retrieval on numeric expressions only (cardinal/quantity)

Strata (by constraint dimensions present in question, annotated with spaCy):
  ENTITY_only, TIME_only, NUMERIC_only
  ENTITY+TIME, ENTITY+GEO, ENTITY+NUMERIC
  3dim (ENTITY+GEO+TIME, ENTITY+NUM+TIME)
  4dim (ALL_4)

Usage:
    python -m experiments.exp_motivation \\
        --limit 2000 \\
        --per-stratum 100 \\
        --top-k 5 \\
        --backend openai_compat --model gpt-4o-mini \\
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --encoder-type openai --embedding-model text-embedding-3-small \\
        --out results/exp_motivation
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import FrozenSet

import numpy as np

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import f1_score, exact_match
from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import QAExample, build_loader, take
from experiments.common import build_pipeline, seed_db_from_examples

log = logging.getLogger("exp_motivation")


# ── Constraint annotation ──────────────────────────────────────────────────────

_NUMERIC_TRIGGERS = re.compile(
    r"\b(how many|how much|how long|how old|how far|how tall|"
    r"what number|what percentage|what proportion|what fraction|"
    r"how often|how frequently|what year|what age|what score)\b",
    re.IGNORECASE,
)
_TIME_WORDS = re.compile(
    r"\b(when|before|after|during|since|until|between|"
    r"at the time|in \d{4}|in the \d{4}s|century|decade|era|period|"
    r"founded|born|died|established|created|year)\b",
    re.IGNORECASE,
)


def _get_nlp():
    import spacy
    return spacy.load("en_core_web_sm")


_nlp = None


def label_constraints(question: str, nlp) -> FrozenSet[str]:
    dims: set[str] = set()
    doc = nlp(question)
    ent_labels = {e.label_ for e in doc.ents}

    if ent_labels & {"DATE", "TIME"}:
        dims.add("TIME")
    elif _TIME_WORDS.search(question):
        dims.add("TIME")

    if _NUMERIC_TRIGGERS.search(question):
        dims.add("NUMERIC")
    elif ent_labels & {"CARDINAL", "QUANTITY", "PERCENT", "MONEY", "ORDINAL"}:
        non_date = [
            e for e in doc.ents
            if e.label_ in ("CARDINAL", "QUANTITY", "PERCENT", "MONEY", "ORDINAL")
            and not re.match(r"^\d{4}$", e.text)
        ]
        if non_date:
            dims.add("NUMERIC")

    if ent_labels & {"GPE", "LOC", "FAC"}:
        dims.add("GEO")
    elif any(w in question.lower() for w in ["where", "which country", "which city", "located"]):
        dims.add("GEO")

    if ent_labels & {"PERSON", "ORG", "WORK_OF_ART", "PRODUCT", "EVENT", "NORP", "LAW"}:
        dims.add("ENTITY")
    elif any(w in question.lower() for w in ["who", "whose", "whom"]):
        dims.add("ENTITY")

    return frozenset(dims)


def stratum_label(dims: FrozenSet[str]) -> str:
    """Map a dimension set to a canonical stratum name."""
    s = frozenset(dims)
    known = {
        frozenset({"ENTITY"}): "ENTITY_only",
        frozenset({"TIME"}): "TIME_only",
        frozenset({"NUMERIC"}): "NUMERIC_only",
        frozenset({"GEO"}): "GEO_only",
        frozenset({"ENTITY", "TIME"}): "ENTITY+TIME",
        frozenset({"ENTITY", "GEO"}): "ENTITY+GEO",
        frozenset({"ENTITY", "NUMERIC"}): "ENTITY+NUMERIC",
        frozenset({"ENTITY", "GEO", "TIME"}): "ENTITY+GEO+TIME",
        frozenset({"ENTITY", "NUMERIC", "TIME"}): "ENTITY+NUM+TIME",
        frozenset({"ENTITY", "GEO", "NUMERIC", "TIME"}): "ALL_4",
    }
    return known.get(s, "+".join(sorted(s)) if s else "NONE")


# Ordered strata for display
STRATA_ORDER = [
    "ENTITY_only", "TIME_only", "NUMERIC_only", "GEO_only",
    "ENTITY+TIME", "ENTITY+GEO", "ENTITY+NUMERIC",
    "ENTITY+GEO+TIME", "ENTITY+NUM+TIME", "ALL_4",
]

N_DIMS = {
    "ENTITY_only": 1, "TIME_only": 1, "NUMERIC_only": 1, "GEO_only": 1,
    "ENTITY+TIME": 2, "ENTITY+GEO": 2, "ENTITY+NUMERIC": 2,
    "ENTITY+GEO+TIME": 3, "ENTITY+NUM+TIME": 3, "ALL_4": 4,
}


# ── Query dimension extraction for single-dim retrieval ────────────────────────

def extract_time_query(question: str, nlp) -> str:
    """Extract temporal expressions from question for time-only retrieval."""
    doc = nlp(question)
    time_ents = [e.text for e in doc.ents if e.label_ in ("DATE", "TIME")]
    time_words = _TIME_WORDS.findall(question)
    parts = time_ents + list(dict.fromkeys(time_words))
    return " ".join(parts[:6]).strip() or question


def extract_entity_query(question: str, nlp) -> str:
    """Extract named entities from question for entity-only retrieval."""
    doc = nlp(question)
    ents = [
        e.text for e in doc.ents
        if e.label_ in ("PERSON", "ORG", "WORK_OF_ART", "PRODUCT", "EVENT", "NORP",
                         "LAW", "GPE", "LOC", "FAC")
    ]
    return " ".join(list(dict.fromkeys(ents))[:8]).strip() or question


def extract_numeric_query(question: str, nlp) -> str:
    """Extract numeric expressions from question for numeric-only retrieval."""
    doc = nlp(question)
    num_ents = [e.text for e in doc.ents if e.label_ in ("CARDINAL", "QUANTITY", "PERCENT", "MONEY", "ORDINAL")]
    trigger = _NUMERIC_TRIGGERS.search(question)
    parts = ([trigger.group(0)] if trigger else []) + num_ents
    return " ".join(parts[:6]).strip() or question


# ── RAG method runner ─────────────────────────────────────────────────────────

@dataclass
class MethodResult:
    method: str
    answer: str
    f1: float
    em: float
    retrieval_query: str
    latency_ms: float


def run_method(
    method: str,
    question: str,
    nlp,
    retriever,
    gen_llm,
    top_k: int,
) -> MethodResult:
    t0 = time.time()

    if method == "PlainRAG":
        retr_query = question
    elif method == "TimeRAG":
        retr_query = extract_time_query(question, nlp)
    elif method == "EntityRAG":
        retr_query = extract_entity_query(question, nlp)
    elif method == "NumericRAG":
        retr_query = extract_numeric_query(question, nlp)
    else:
        raise ValueError(f"Unknown method: {method}")

    hits = retriever.retrieve_with_seed(retr_query, seed_ids=[], top_k=top_k)
    evidence = [d.text for d, _ in hits]

    prompt = GEN_USER_TMPL.format(
        query=question,
        cached="(none)",
        evidence="\n".join(f"[{i}] {s}" for i, s in enumerate(evidence)),
    )
    resp = gen_llm.generate(prompt, system=GEN_SYSTEM)
    answer = resp.text.strip()
    latency_ms = (time.time() - t0) * 1000.0

    return MethodResult(
        method=method,
        answer=answer,
        f1=0.0,
        em=0.0,
        retrieval_query=retr_query[:120],
        latency_ms=latency_ms,
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="hotpotqa",
                   choices=["hotpotqa", "timeqa"])
    p.add_argument("--limit", type=int, default=2000,
                   help="Max examples to load for stratification pool")
    p.add_argument("--per-stratum", type=int, default=100,
                   help="Max examples to evaluate per stratum (all if fewer available)")
    p.add_argument("--min-stratum", type=int, default=20,
                   help="Skip strata with fewer than this many examples")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--encoder-type", default="openai", choices=["local", "openai"])
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    p.add_argument("--methods", nargs="+",
                   default=["PlainRAG", "TimeRAG", "EntityRAG", "NumericRAG"])
    p.add_argument("--out", default="results/exp_motivation")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)

    global _nlp
    log.info("Loading spaCy model...")
    import spacy
    _nlp = spacy.load("en_core_web_sm")

    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
        embedding_model=args.embedding_model,
    )
    cache_cfg = CacheConfig(max_capacity=0)
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )

    log.info("Building pipeline...")
    bundle = build_pipeline(encoder_cfg, cache_cfg, llm_cfg)
    bundle.pipeline.write_back = False
    retriever = bundle.retriever
    gen_llm = bundle.pipeline.gen_llm

    # ── Load & annotate examples ──────────────────────────────────────────────
    log.info("Loading %s (limit=%d)...", args.dataset, args.limit)
    loader = build_loader(args.dataset)
    all_examples = take(loader(limit=args.limit), args.limit)
    log.info("Loaded %d examples", len(all_examples))

    log.info("Annotating constraint dimensions...")
    annotated: list[tuple[QAExample, str]] = []  # (example, stratum)
    for ex in all_examples:
        dims = label_constraints(ex.question, _nlp)
        sl = stratum_label(dims)
        annotated.append((ex, sl))

    # Stratify
    strata: dict[str, list[QAExample]] = defaultdict(list)
    for ex, sl in annotated:
        strata[sl].append(ex)

    log.info("Stratum sizes:")
    for sl in STRATA_ORDER:
        n = len(strata.get(sl, []))
        log.info("  %-24s %d", sl, n)

    # Sample per stratum
    rng = np.random.default_rng(args.seed)
    selected: list[tuple[QAExample, str]] = []
    for sl in STRATA_ORDER:
        pool = strata.get(sl, [])
        if len(pool) < args.min_stratum:
            log.info("Skipping stratum %s (n=%d < min=%d)", sl, len(pool), args.min_stratum)
            continue
        n_take = min(len(pool), args.per_stratum)
        idx = rng.choice(len(pool), n_take, replace=False)
        for i in idx:
            selected.append((pool[i], sl))

    log.info("Total examples selected: %d", len(selected))

    # ── Seed ContentDB with ALL contexts ─────────────────────────────────────
    log.info("Seeding ContentDB with %d examples' contexts...", len(selected))
    seed_db_from_examples(bundle.db, bundle.text_enc, [ex for ex, _ in selected])
    log.info("ContentDB size: %d docs", len(bundle.db._docs))

    # ── Run all methods on each example ──────────────────────────────────────
    rows: list[dict] = []
    n_total = len(selected)

    for i, (ex, sl) in enumerate(selected):
        row: dict = {
            "idx": i,
            "qid": ex.qid,
            "question": ex.question,
            "gold": ex.answers,
            "stratum": sl,
            "n_dims": N_DIMS.get(sl, 0),
        }

        for method in args.methods:
            try:
                result = run_method(method, ex.question, _nlp, retriever, gen_llm, args.top_k)
                f1 = f1_score(result.answer, ex.answers)
                em = exact_match(result.answer, ex.answers)
                row[f"{method}_answer"] = result.answer
                row[f"{method}_f1"] = round(f1, 4)
                row[f"{method}_em"] = round(em, 4)
                row[f"{method}_retr_q"] = result.retrieval_query
                row[f"{method}_ms"] = round(result.latency_ms, 1)
            except Exception as exc:
                log.warning("[%d] %s failed on %s: %s", i, method, ex.qid, exc)
                row[f"{method}_answer"] = ""
                row[f"{method}_f1"] = None
                row[f"{method}_em"] = None
                row[f"{method}_retr_q"] = ""
                row[f"{method}_ms"] = None

        rows.append(row)

        if (i + 1) % 20 == 0 or (i + 1) == n_total:
            log.info("[%d/%d] stratum=%s", i + 1, n_total, sl)

    # ── Per-stratum summary ───────────────────────────────────────────────────
    stratum_summary: dict[str, dict] = {}
    for sl in STRATA_ORDER:
        sl_rows = [r for r in rows if r["stratum"] == sl]
        if not sl_rows:
            continue
        entry: dict = {"n": len(sl_rows), "n_dims": N_DIMS.get(sl, 0)}
        for method in args.methods:
            f1_vals = [r[f"{method}_f1"] for r in sl_rows if r[f"{method}_f1"] is not None]
            em_vals = [r[f"{method}_em"] for r in sl_rows if r[f"{method}_em"] is not None]
            entry[f"{method}_f1"] = round(sum(f1_vals) / max(1, len(f1_vals)), 4)
            entry[f"{method}_em"] = round(sum(em_vals) / max(1, len(em_vals)), 4)
        stratum_summary[sl] = entry

    # n_dims grouped summary
    ndim_groups: dict[int, dict] = {}
    for nd in [1, 2, 3, 4]:
        nd_rows = [r for r in rows if r["n_dims"] == nd]
        if not nd_rows:
            continue
        g: dict = {"n": len(nd_rows)}
        for method in args.methods:
            f1_vals = [r[f"{method}_f1"] for r in nd_rows if r[f"{method}_f1"] is not None]
            g[f"{method}_f1"] = round(sum(f1_vals) / max(1, len(f1_vals)), 4)
        ndim_groups[nd] = g

    summary = {
        "dataset": args.dataset,
        "n_total": len(rows),
        "methods": args.methods,
        "stratum_summary": stratum_summary,
        "ndim_groups": {str(k): v for k, v in ndim_groups.items()},
        "config": vars(args),
    }

    out_dir = ensure_dir(Path(args.out))
    write_jsonl(out_dir / "per_query.jsonl", rows)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ── Print report ─────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"Motivation Experiment: {args.dataset}  |  {len(rows)} queries evaluated")
    print(f"{'='*80}")

    # Per-stratum table
    print(f"\n{'stratum':<22} {'n':>5}", end="")
    for m in args.methods:
        print(f"  {m:>11}", end="")
    print()
    print("-" * (22 + 6 + len(args.methods) * 13))
    for sl in STRATA_ORDER:
        if sl not in stratum_summary:
            continue
        s = stratum_summary[sl]
        print(f"{sl:<22} {s['n']:>5}", end="")
        for m in args.methods:
            print(f"  {s[f'{m}_f1']:>11.3f}", end="")
        print()

    # n_dims grouped
    print(f"\n--- Grouped by n_dims ---")
    print(f"{'n_dims':<8} {'n':>5}", end="")
    for m in args.methods:
        print(f"  {m:>11}", end="")
    print()
    print("-" * (8 + 6 + len(args.methods) * 13))
    for nd in [1, 2, 3, 4]:
        g = ndim_groups.get(nd)
        if not g:
            continue
        print(f"{nd:<8} {g['n']:>5}", end="")
        for m in args.methods:
            print(f"  {g[f'{m}_f1']:>11.3f}", end="")
        print()

    # PlainRAG relative comparison
    if "PlainRAG" in args.methods:
        print(f"\n--- Single-dim F1 vs PlainRAG (positive = PlainRAG better) ---")
        other = [m for m in args.methods if m != "PlainRAG"]
        print(f"{'n_dims':<8}", end="")
        for m in other:
            print(f"  {m:>14}", end="")
        print()
        for nd in [1, 2, 3, 4]:
            g = ndim_groups.get(nd)
            if not g:
                continue
            plain_f1 = g["PlainRAG_f1"]
            print(f"{nd:<8}", end="")
            for m in other:
                delta = plain_f1 - g[f"{m}_f1"]
                print(f"  {delta:>+14.3f}", end="")
            print(f"  (PlainRAG={plain_f1:.3f})")

    log.info("Results written to %s", out_dir)


if __name__ == "__main__":
    main()
