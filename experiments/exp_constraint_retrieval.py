"""Experiment: Constraint-Aware Retrieval (CARA) vs baselines on Loong Comparison.

Compares four retrieval strategies on financial comparison queries from the
Loong benchmark (level=2, type=financial, 200 queries):

  semantic      — standard dense cosine retrieval (Top-K)
  skyline       — schema-guided: binary keyword presence + semantic skyline
  cara          — CARA: φ_meta from FactIndex + semantic skyline
  oracle        — upper bound: always retrieves the correct chunk(s) by gold answer

Metrics
-------
  hit_rate@K    — fraction of queries where the retrieved set contains the
                  correct entity/answer (approximated by string match)
  n_retrieved   — mean number of chunks sent to the LLM
  token_est     — estimated total input tokens (n_retrieved × avg_tokens_per_chunk)
  reduction_pct — token cost reduction vs semantic baseline

Run modes
---------
  --mode synthetic  : Use built-in synthetic data (10 companies, 30 queries).
                      No Loong docs or LLM needed. Good for testing the pipeline.

  --mode loong      : Use real Loong data (requires --doc-dir and --fact-index).
                      Runs actual retrieval; does NOT call a generation LLM
                      (hit_rate is computed by string match on retrieved chunks).

Usage
-----
# Synthetic (no external data needed):
python -m experiments.exp_constraint_retrieval --mode synthetic \\
    --out results/exp_constraint_retrieval/synthetic

# Loong (real data):
python -m experiments.exp_constraint_retrieval --mode loong \\
    --loong-jsonl datasets/Loong/data/loong.jsonl \\
    --doc-dir /path/to/Loong/data/financial \\
    --fact-index results/fact_index/loong_l2.json \\
    --encoder-type local --text-model BAAI/bge-base-en-v1.5 \\
    --out results/exp_constraint_retrieval/loong_l2
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from attrhc.config import EncoderConfig
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.retrieval.constraint_retriever import ConstraintRetriever, parse_constraint_regex
from attrhc.retrieval.fact_extractor import normalise_attribute
from attrhc.retrieval.fact_index import ConstraintSpec, FactIndex
from attrhc.utils import ensure_dir, set_seed, write_jsonl
from experiments.build_fact_index import (
    SYNTHETIC_COMPANIES,
    build_synthetic_index,
    make_synthetic_chunk,
)

log = logging.getLogger("exp_constraint_retrieval")

# ── Synthetic query bank ──────────────────────────────────────────────────────

SYNTHETIC_QUERIES: list[dict[str, Any]] = []

def _build_synthetic_queries() -> list[dict[str, Any]]:
    """Generate ground-truth queries over the synthetic company dataset."""
    companies = [row[0] for row in SYNTHETIC_COMPANIES]
    # Sort ground-truth by attribute
    by_attr = {
        "total_revenue":         sorted(SYNTHETIC_COMPANIES, key=lambda r: r[1]),
        "net_profit":            sorted(SYNTHETIC_COMPANIES, key=lambda r: r[2]),
        "total_assets":          sorted(SYNTHETIC_COMPANIES, key=lambda r: r[3]),
        "total_liabilities":     sorted(SYNTHETIC_COMPANIES, key=lambda r: r[4]),
        "operating_cash_flow":   sorted(SYNTHETIC_COMPANIES, key=lambda r: r[5]),
    }
    attr_display = {
        "total_revenue": "Total Revenue",
        "net_profit": "Net Profit",
        "total_assets": "Total Assets",
        "total_liabilities": "Total Liabilities",
        "operating_cash_flow": "Operating Cash Flow",
    }
    queries = []
    qid = 0
    for attr, sorted_rows in by_attr.items():
        disp = attr_display[attr]
        # MAX query
        winner = sorted_rows[-1][0]
        queries.append({
            "qid": f"syn_{qid:03d}", "constraint_type": "max",
            "attribute": attr,
            "question": f"Which company has the highest {disp}?",
            "gold_entity": winner,
            "gold_chunk_id": f"syn_{winner.lower().replace(' ', '_')}",
            "n_companies": len(SYNTHETIC_COMPANIES),
        })
        qid += 1
        # MIN query
        loser = sorted_rows[0][0]
        queries.append({
            "qid": f"syn_{qid:03d}", "constraint_type": "min",
            "attribute": attr,
            "question": f"Which company has the lowest {disp}?",
            "gold_entity": loser,
            "gold_chunk_id": f"syn_{loser.lower().replace(' ', '_')}",
            "n_companies": len(SYNTHETIC_COMPANIES),
        })
        qid += 1
        # RANK query
        queries.append({
            "qid": f"syn_{qid:03d}", "constraint_type": "rank_asc",
            "attribute": attr,
            "question": f"List all companies by {disp} in ascending order.",
            "gold_entity": [r[0] for r in sorted_rows],
            "gold_chunk_id": [f"syn_{r[0].lower().replace(' ', '_')}" for r in sorted_rows],
            "n_companies": len(SYNTHETIC_COMPANIES),
        })
        qid += 1
        # THRESHOLD query: companies with value >= median
        idx_map = {"total_revenue": 1, "net_profit": 2, "total_assets": 3,
                   "total_liabilities": 4, "operating_cash_flow": 5}
        col = idx_map[attr]
        all_vals = sorted([r[col] for r in SYNTHETIC_COMPANIES])
        median = all_vals[len(all_vals) // 2]
        above = [r[0] for r in SYNTHETIC_COMPANIES if r[col] >= median]
        threshold_display = f"{median:,.0f}"
        queries.append({
            "qid": f"syn_{qid:03d}", "constraint_type": "threshold_gte",
            "attribute": attr,
            "question": f"Which companies have {disp} >= {threshold_display} CNY?",
            "gold_entity": above,
            "gold_chunk_id": [f"syn_{c.lower().replace(' ', '_')}" for c in above],
            "threshold": median,
            "n_companies": len(SYNTHETIC_COMPANIES),
        })
        qid += 1
    # Also add a few non-analytical queries (semantic fallback)
    queries.append({
        "qid": f"syn_{qid:03d}", "constraint_type": "none",
        "attribute": None,
        "question": "Tell me about Alpha Corp's business activities.",
        "gold_entity": "Alpha Corp",
        "gold_chunk_id": "syn_alpha_corp",
        "n_companies": len(SYNTHETIC_COMPANIES),
    })
    return queries


# ── ContentDB setup ───────────────────────────────────────────────────────────

def build_synthetic_db(text_enc: TextEncoder) -> ContentDB:
    db = ContentDB(dim=text_enc.dim if hasattr(text_enc, "dim") else 768)
    for row in SYNTHETIC_COMPANIES:
        company, revenue, net_profit, total_assets, total_liab, op_cash = row
        chunk_id = f"syn_{company.lower().replace(' ', '_')}"
        text = make_synthetic_chunk(company, revenue, net_profit, total_assets, total_liab, op_cash)
        emb = np.asarray(text_enc.encode([text])[0], dtype=np.float32)
        db.add(chunk_id, text, emb, meta={"entity": company})
    return db


# ── Hit-rate evaluation ───────────────────────────────────────────────────────

def _chunk_contains_entity(chunk_text: str, entity: str | list[str]) -> bool:
    if isinstance(entity, str):
        return entity.lower() in chunk_text.lower()
    return any(e.lower() in chunk_text.lower() for e in entity)


def eval_hits(
    retrieved: list[tuple[Document, float]],
    gold_chunk_ids: str | list[str],
    gold_entity: str | list[str],
    constraint_type: str,
) -> dict[str, Any]:
    """Evaluate whether the retrieved set covers the correct answer."""
    retrieved_ids = {doc.doc_id for doc, _ in retrieved}
    retrieved_texts = [doc.text for doc, _ in retrieved]

    if constraint_type in ("max", "min"):
        # Only 1 gold chunk; must be in retrieved set
        gid = gold_chunk_ids if isinstance(gold_chunk_ids, str) else gold_chunk_ids[0]
        hit = gid in retrieved_ids
        return {"hit": int(hit), "n_retrieved": len(retrieved), "type": constraint_type}

    if constraint_type in ("rank_asc", "rank_desc"):
        # All companies must be retrieved (rank needs full view)
        if isinstance(gold_chunk_ids, list):
            covered = sum(1 for gid in gold_chunk_ids if gid in retrieved_ids)
            hit = int(covered == len(gold_chunk_ids))
        else:
            hit = int(gold_chunk_ids in retrieved_ids)
        return {"hit": hit, "n_retrieved": len(retrieved), "type": constraint_type}

    if constraint_type.startswith("threshold"):
        # All qualifying entities must be in retrieved set
        if isinstance(gold_chunk_ids, list):
            covered = sum(1 for gid in gold_chunk_ids if gid in retrieved_ids)
            hit = int(covered == len(gold_chunk_ids))
        else:
            hit = int(gold_chunk_ids in retrieved_ids)
        return {"hit": hit, "n_retrieved": len(retrieved), "type": constraint_type}

    # Semantic fallback: entity in any retrieved text
    hit = int(any(_chunk_contains_entity(t, gold_entity) for t in retrieved_texts))
    return {"hit": hit, "n_retrieved": len(retrieved), "type": "none"}


# ── Baseline retrievers ────────────────────────────────────────────────────────

def retrieve_semantic(query: str, db: ContentDB, text_enc: TextEncoder, top_k: int) -> list[tuple[Document, float]]:
    q_vec = np.asarray(text_enc.encode([query])[0], dtype=np.float32)
    q_vec /= (np.linalg.norm(q_vec) + 1e-9)
    return db.search(q_vec, top_k=top_k)


def retrieve_skyline_keyword(
    query: str, db: ContentDB, text_enc: TextEncoder, top_k: int,
    constraint: ConstraintSpec | None,
) -> list[tuple[Document, float]]:
    """Schema-guided retrieval with binary keyword presence φ."""
    import numpy as np
    q_vec = np.asarray(text_enc.encode([query])[0], dtype=np.float32)
    q_vec /= (np.linalg.norm(q_vec) + 1e-9)

    # φ = 1 if attribute keyword appears in chunk text
    attr_keyword = (constraint.attribute.replace("_", " ") if constraint else "").lower()
    scored: list[tuple[Document, float]] = []
    for doc_id, doc in db._docs.items():
        phi = 1.0 if (attr_keyword and attr_keyword in doc.text.lower()) else 0.0
        omega = float(np.dot(q_vec, doc.embedding / (np.linalg.norm(doc.embedding) + 1e-9)))
        # Combined score (simple average, no dominance pruning for clarity)
        scored.append((doc, (phi + omega) / 2.0))
    scored.sort(key=lambda x: -x[1])
    return scored[:top_k]


# ── Per-query evaluation ──────────────────────────────────────────────────────

def run_query(
    q: dict[str, Any],
    db: ContentDB,
    text_enc: TextEncoder,
    cara_retriever: ConstraintRetriever,
    top_k: int,
    avg_tokens_per_chunk: int,
) -> dict[str, Any]:
    query = q["question"]
    gold_cids = q["gold_chunk_id"]
    gold_ent = q["gold_entity"]
    ctype = q["constraint_type"]

    # Parse constraint
    constraint = parse_constraint_regex(query)
    if constraint is None and q.get("attribute"):
        # Force-set for synthetic queries where we know the constraint
        op_map = {"max": "max", "min": "min", "rank_asc": "rank_asc",
                  "rank_desc": "rank_desc", "threshold_gte": ">="}
        op = op_map.get(ctype, "max")
        constraint = ConstraintSpec(
            attribute=q["attribute"],
            operator=op,
            threshold=q.get("threshold", 0.0),
        )

    row: dict[str, Any] = {
        "qid": q["qid"],
        "question": query,
        "constraint_type": ctype,
        "attribute": q.get("attribute"),
        "gold_entity": gold_ent if isinstance(gold_ent, str) else gold_ent[:3],
        "n_companies": q["n_companies"],
    }

    # ── Semantic (baseline) ─────────────────────────────────────────────────
    sem_hits = retrieve_semantic(query, db, text_enc, top_k)
    sem_eval = eval_hits(sem_hits, gold_cids, gold_ent, ctype)
    row["sem_hit"]     = sem_eval["hit"]
    row["sem_n"]       = sem_eval["n_retrieved"]
    row["sem_tokens"]  = sem_eval["n_retrieved"] * avg_tokens_per_chunk

    # ── Skyline keyword (schema-guided) ─────────────────────────────────────
    sky_hits = retrieve_skyline_keyword(query, db, text_enc, top_k, constraint)
    sky_eval = eval_hits(sky_hits, gold_cids, gold_ent, ctype)
    row["sky_hit"]     = sky_eval["hit"]
    row["sky_n"]       = sky_eval["n_retrieved"]
    row["sky_tokens"]  = sky_eval["n_retrieved"] * avg_tokens_per_chunk

    # ── CARA ────────────────────────────────────────────────────────────────
    cara_hits, cara_meta = cara_retriever.retrieve(query, top_k=top_k, constraint=constraint)
    cara_eval = eval_hits(cara_hits, gold_cids, gold_ent, ctype)
    row["cara_hit"]         = cara_eval["hit"]
    row["cara_n"]           = cara_eval["n_retrieved"]
    row["cara_tokens"]      = cara_eval["n_retrieved"] * avg_tokens_per_chunk
    row["cara_method"]      = cara_meta["method"]
    row["cara_n_pareto"]    = cara_meta["n_pareto"]
    row["cara_reduction"]   = cara_meta["reduction_pct"]

    return row


# ── Aggregation ────────────────────────────────────────────────────────────────

def aggregate(rows: list[dict], by: str = "constraint_type") -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r.get(by, "all")].append(r)
    groups["all"] = rows

    result = {}
    for key, group in groups.items():
        n = len(group)
        result[key] = {
            "n": n,
            "sem_hit_rate":  round(sum(r["sem_hit"]  for r in group) / n, 3),
            "sky_hit_rate":  round(sum(r["sky_hit"]  for r in group) / n, 3),
            "cara_hit_rate": round(sum(r["cara_hit"] for r in group) / n, 3),
            "sem_avg_chunks":  round(sum(r["sem_n"]  for r in group) / n, 2),
            "sky_avg_chunks":  round(sum(r["sky_n"]  for r in group) / n, 2),
            "cara_avg_chunks": round(sum(r["cara_n"] for r in group) / n, 2),
            "cara_avg_reduction_pct": round(sum(r["cara_reduction"] for r in group) / n, 1),
            "sem_total_tokens":  sum(r["sem_tokens"]  for r in group),
            "sky_total_tokens":  sum(r["sky_tokens"]  for r in group),
            "cara_total_tokens": sum(r["cara_tokens"] for r in group),
        }
        if result[key]["sem_total_tokens"] > 0:
            result[key]["cara_vs_sem_token_reduction"] = round(
                100 * (1 - result[key]["cara_total_tokens"] / result[key]["sem_total_tokens"]), 1
            )
    return result


# ── Print results ─────────────────────────────────────────────────────────────

def print_results(agg: dict) -> None:
    print("\n=== CARA vs Baselines ===")
    hdr = f"{'type':>18}  {'n':>4}  {'sem_hr':>6}  {'sky_hr':>6}  {'cara_hr':>7}  "
    hdr += f"{'sem_n':>5}  {'sky_n':>5}  {'cara_n':>6}  {'reduction':>9}"
    print(hdr)
    print("-" * len(hdr))
    for key in sorted(agg.keys()):
        v = agg[key]
        print(
            f"{key:>18}  {v['n']:>4}  "
            f"{v['sem_hit_rate']:>6.3f}  {v['sky_hit_rate']:>6.3f}  {v['cara_hit_rate']:>7.3f}  "
            f"{v['sem_avg_chunks']:>5.1f}  {v['sky_avg_chunks']:>5.1f}  {v['cara_avg_chunks']:>6.1f}  "
            f"{v.get('cara_vs_sem_token_reduction', 0):>8.1f}%"
        )
    print()
    all_v = agg.get("all", {})
    print(f"Token cost vs semantic baseline:  "
          f"CARA saves {all_v.get('cara_vs_sem_token_reduction', 0):.1f}%")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="synthetic", choices=["synthetic", "loong"],
                   help="'synthetic': built-in test data; 'loong': real Loong docs")
    p.add_argument("--loong-jsonl",  default="datasets/Loong/data/loong.jsonl")
    p.add_argument("--doc-dir",      help="Loong financial/ document folder")
    p.add_argument("--fact-index",   default="results/fact_index/loong_l2.json",
                   help="Pre-built FactIndex JSON (built by build_fact_index.py)")
    p.add_argument("--top-k",        type=int, default=10)
    p.add_argument("--avg-tokens",   type=int, default=1000,
                   help="Average tokens per chunk (for cost estimation)")
    p.add_argument("--seed",         type=int, default=42)
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--text-model",   default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out",          default="results/exp_constraint_retrieval/run1")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    set_seed(args.seed)

    out_dir = ensure_dir(Path(args.out))

    # ── Build text encoder ────────────────────────────────────────────────────
    log.info("Loading encoder: %s", args.text_model)
    if args.encoder_type == "openai":
        from attrhc.encoders.text_encoder import OpenAIEmbedding
        text_enc = OpenAIEmbedding(model=args.text_model)
    else:
        text_enc = TextEncoder(model_name=args.text_model)

    # ── Mode: synthetic ────────────────────────────────────────────────────────
    if args.mode == "synthetic":
        log.info("Running in SYNTHETIC mode")
        idx_path = out_dir / "fact_index.json"
        fact_index = build_synthetic_index(idx_path)
        db = build_synthetic_db(text_enc)
        queries = _build_synthetic_queries()
        log.info("Synthetic: %d companies, %d queries, %d facts",
                 len(SYNTHETIC_COMPANIES), len(queries), fact_index.n_facts)

    # ── Mode: loong ─────────────────────────────────────────────────────────
    else:
        if not args.doc_dir:
            log.error("--doc-dir required for loong mode")
            import sys; sys.exit(1)
        log.info("Running in LOONG mode")
        fact_index = FactIndex.load(args.fact_index)
        log.info("Loaded fact index: %d facts", fact_index.n_facts)

        # Build ContentDB from Loong documents
        from experiments.build_fact_index import load_loong_financial_docs, chunk_financial_doc
        db = ContentDB(dim=text_enc.dim if hasattr(text_enc, "dim") else 768)
        for chunk_id, entity, text in load_loong_financial_docs(
            args.loong_jsonl, args.doc_dir
        ):
            for cid, ent, ctext in chunk_financial_doc(chunk_id, entity, text):
                emb = np.asarray(text_enc.encode([ctext])[0], dtype=np.float32)
                db.add(cid, ctext, emb, meta={"entity": ent})

        # Load Loong comparison queries
        with open(args.loong_jsonl) as f:
            loong_records = [json.loads(l) for l in f
                             if json.loads(l).get("level") == 2
                             and json.loads(l).get("type") == "financial"]
        queries = []
        for rec in loong_records:
            query_text = rec["question"]
            constraint = parse_constraint_regex(query_text)
            ctype = "none"
            attr = None
            if constraint:
                ctype = constraint.operator if constraint.operator in ("max", "min") \
                    else ("rank_asc" if "rank" in constraint.operator else "threshold_gte")
                attr = constraint.attribute
            queries.append({
                "qid": rec["id"],
                "question": query_text,
                "constraint_type": ctype,
                "attribute": attr,
                "gold_entity": rec.get("doc", []),
                "gold_chunk_id": [f"loong_fin_{c}" for c in rec.get("doc", [])],
                "threshold": constraint.threshold if constraint and constraint.is_threshold() else 0.0,
                "n_companies": len(rec.get("doc", [])),
            })

    # ── Build CARA retriever ──────────────────────────────────────────────────
    cara = ConstraintRetriever(
        db=db,
        text_enc=text_enc,
        fact_index=fact_index,
        min_coverage=0.2,
    )

    # ── Evaluation loop ───────────────────────────────────────────────────────
    rows: list[dict] = []
    for q in queries:
        row = run_query(q, db, text_enc, cara, args.top_k, args.avg_tokens)
        rows.append(row)
        log.debug("[%s] %s | sem_hit=%d sky_hit=%d cara_hit=%d | "
                  "sem_n=%d sky_n=%d cara_n=%d",
                  q["qid"], q["constraint_type"],
                  row["sem_hit"], row["sky_hit"], row["cara_hit"],
                  row["sem_n"], row["sky_n"], row["cara_n"])

    # ── Aggregate and save ────────────────────────────────────────────────────
    agg = aggregate(rows, by="constraint_type")
    summary = {
        "mode":    args.mode,
        "n_total": len(rows),
        "top_k":   args.top_k,
        "avg_tokens_per_chunk": args.avg_tokens,
        "by_constraint_type":   agg,
        "config":  vars(args),
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    write_jsonl(out_dir / "per_query.jsonl", rows)
    log.info("Results written to %s", out_dir)

    print_results(agg)


if __name__ == "__main__":
    main()
