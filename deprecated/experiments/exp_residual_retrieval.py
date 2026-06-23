"""Experiment: Residual Query Embedding iterative retrieval.

Compares four methods on gold_recall@K and all_covered@K (HotpotQA):

  plain           — single-shot PlainRAG (dense cosine baseline)
  hipporag        — single-shot HippoRAG (entity-graph PPR, best baseline)
  residual_plain  — ResidualRetriever: PlainRAG round-1 + dense residual round-2
  residual_hippo  — ResidualRetriever: HippoRAG round-1 + dense residual round-2

Key hypothesis
--------------
At small K (3-5), single-shot methods miss one of the gold documents because
their round-1 query covers one constraint strongly (e.g. entity-chain) but
leaves another under-represented.  The residual vector after round-1 points
toward the missing constraint; a second dense-search pass over this residual
fills the gap, improving all_covered@3 and all_covered@5.

The ``--round1-k`` flag controls how many docs are fetched in round-1.
Running with several values (3, 5, 8) reveals the round1_k vs performance
tradeoff (see Ablation section in the paper).

Reuse
-----
Uses the same HotpotQA stratified sample, pooled corpus, and HippoRAG cache
as exp_graph_comparison (default cache paths match).  No new indexing needed.

Usage
-----
    # Fast run (n_rounds=2, round1_k=5):
    python -m experiments.exp_residual_retrieval \\
        --methods plain hipporag residual_plain residual_hippo \\
        --round1-k 5 --n-rounds 2 \\
        --encoder-type local --text-model BAAI/bge-base-en-v1.5 \\
        --llm-backend openai_compat --llm-model gpt-4.1-nano \\
        --llm-base-url https://api.openai.com/v1 \\
        --hipporag-save-dir results/exp_graph_comparison/hipporag_cache \\
        --out results/exp_residual_retrieval/r1k5

    # Ablation: sweep round1_k = 3, 5, 8, 10
    for k in 3 5 8 10; do
        python -m experiments.exp_residual_retrieval \\
            --round1-k $k --out results/exp_residual_retrieval/r1k$k
    done
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import List

import numpy as np
import spacy

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import build_loader, take
from experiments.common import build_pipeline, seed_db_from_examples
from deprecated.experiments.exp_motivation import STRATA_ORDER, N_DIMS, label_constraints, stratum_label
from deprecated.experiments.exp_typed_submodular import passage_title
from experiments.hipporag_adapter import build_hipporag_retriever
from experiments.residual_retriever import ResidualRetriever

log = logging.getLogger("exp_residual_retrieval")

ALL_METHODS = ["plain", "hipporag", "residual_plain", "residual_hippo"]


# ── Metrics ───────────────────────────────────────────────────────────────────

def recall_at(texts: List[str], gold_titles: set[str], k: int) -> tuple[float, int]:
    """Return (recall@k, all_covered@k) from a ranked text list."""
    found: set[str] = set()
    for txt in texts[:k]:
        pt = passage_title(txt)
        if pt in gold_titles:
            found.add(pt)
        for gt in gold_titles:
            if gt.lower() in txt.lower():
                found.add(gt)
    n_g = max(1, len(gold_titles))
    return round(len(found & gold_titles) / n_g, 4), int(len(found & gold_titles) == len(gold_titles))


# ── Per-query evaluation ──────────────────────────────────────────────────────

def run_single(
    ex,
    methods: set[str],
    plain_retriever,
    hipporag_retriever,
    residual_plain: ResidualRetriever | None,
    residual_hippo: ResidualRetriever | None,
    top_k_list: List[int],
) -> dict:
    max_k = max(top_k_list)
    gold_titles = set(ex.gold_doc_ids)

    row: dict = {
        "qid": ex.qid,
        "question": ex.question,
        "gold_titles": list(gold_titles),
        "n_gold": len(gold_titles),
    }

    # ── PlainRAG (single-shot) ────────────────────────────────────────────────
    plain_texts: List[str] = []
    if "plain" in methods or "residual_plain" in methods:
        hits = plain_retriever.retrieve_with_seed(ex.question, seed_ids=[], top_k=max_k)
        plain_texts = [d.text for d, _ in hits]

    # ── HippoRAG (single-shot) ────────────────────────────────────────────────
    hippo_texts: List[str] = []
    if "hipporag" in methods or "residual_hippo" in methods:
        hippo_texts = hipporag_retriever.retrieve(ex.question, top_k=max_k)

    # ── ResidualRetriever (PlainRAG base) ─────────────────────────────────────
    res_plain_texts: List[str] = []
    if "residual_plain" in methods and residual_plain is not None:
        hits = residual_plain.retrieve(ex.question, top_k=max_k)
        res_plain_texts = [d.text for d, _ in hits]

    # ── ResidualRetriever (HippoRAG round-1) ─────────────────────────────────
    res_hippo_texts: List[str] = []
    if "residual_hippo" in methods and residual_hippo is not None:
        hits = residual_hippo.retrieve_with_hipporag(
            ex.question, hippo_texts, top_k=max_k
        )
        res_hippo_texts = [d.text for d, _ in hits]

    # ── Metrics per K ─────────────────────────────────────────────────────────
    for k in top_k_list:
        n_g = max(1, len(gold_titles))

        if "plain" in methods:
            r, a = recall_at(plain_texts, gold_titles, k)
            row[f"plain_recall@{k}"] = r
            row[f"plain_all@{k}"]    = a

        if "hipporag" in methods:
            r, a = recall_at(hippo_texts, gold_titles, k)
            row[f"hipporag_recall@{k}"] = r
            row[f"hipporag_all@{k}"]    = a

        if "residual_plain" in methods:
            r, a = recall_at(res_plain_texts, gold_titles, k)
            row[f"residual_plain_recall@{k}"] = r
            row[f"residual_plain_all@{k}"]    = a

        if "residual_hippo" in methods:
            r, a = recall_at(res_hippo_texts, gold_titles, k)
            row[f"residual_hippo_recall@{k}"] = r
            row[f"residual_hippo_all@{k}"]    = a

    return row


# ── Aggregation ───────────────────────────────────────────────────────────────

def agg(subset: List[dict], k: int, methods: set[str]) -> dict:
    if not subset:
        return {}
    n = len(subset)
    out: dict = {"n": n}
    for m in methods:
        rk = f"{m}_recall@{k}"
        ak = f"{m}_all@{k}"
        if rk in subset[0]:
            out[rk] = round(sum(r[rk] for r in subset) / n, 4)
            out[ak] = round(sum(r[ak] for r in subset) / n, 4)
    return out


# ── Printed results table ─────────────────────────────────────────────────────

def print_results(ndim_summary: dict, top_k_list: List[int], methods: set[str]) -> None:
    for k in top_k_list:
        print(f"\n--- all_covered@{k} ---")
        header = f"{'stratum':>20}  {'n':>5}"
        for m in sorted(methods):
            header += f"  {m:>18}"
        print(header)
        print("-" * len(header))
        for nd_key in sorted(ndim_summary.keys(), key=int):
            block = ndim_summary[nd_key]
            n = block.get("n", "?")
            line = f"{'n_dims='+str(nd_key):>20}  {n:>5}"
            for m in sorted(methods):
                val = block.get(f"{m}_all@{k}", float("nan"))
                line += f"  {val:>18.3f}"
            print(line)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--limit",        type=int, default=2000)
    p.add_argument("--per-stratum",  type=int, default=50)
    p.add_argument("--min-stratum",  type=int, default=20)
    p.add_argument("--top-k-list",   type=int, nargs="+", default=[3, 5, 10, 20])
    p.add_argument("--seed",         type=int, default=42)
    p.add_argument("--methods",      nargs="+", default=ALL_METHODS,
                   choices=ALL_METHODS)

    # Encoder
    p.add_argument("--encoder-type",          default="local",
                   choices=["local", "openai"])
    p.add_argument("--text-model",            default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embedding-model",       default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url",    default="https://api.openai.com/v1")

    # LLM (HippoRAG indexing only)
    p.add_argument("--llm-backend",     default="openai_compat")
    p.add_argument("--llm-model",       default="gpt-4.1-nano")
    p.add_argument("--llm-base-url",    default="https://api.openai.com/v1")
    p.add_argument("--llm-api-key-env", default="OPENAI_API_KEY")

    # HippoRAG cache
    p.add_argument("--hipporag-save-dir",
                   default="results/exp_graph_comparison/hipporag_cache")

    # Residual retriever hyperparams
    p.add_argument("--round1-k",  type=int, default=5,
                   help="Docs fetched in round-1 (before residual). "
                        "Effect on evaluation: at K <= round1-k results equal "
                        "single-shot; residual helps only at K > round1-k.")
    p.add_argument("--extra-k",   type=int, default=15,
                   help="New docs fetched in each residual round.")
    p.add_argument("--n-rounds",  type=int, default=2,
                   help="Total retrieval rounds (1 = single-shot, 2 = one residual round).")

    p.add_argument("--out", default="results/exp_residual_retrieval")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    set_seed(args.seed)
    methods = set(args.methods)

    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
        nlp = spacy.load("en_core_web_sm")

    # ── Build encoder + ContentDB ─────────────────────────────────────────────
    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
        embedding_model=args.embedding_model,
    )
    llm_cfg = LLMConfig(
        backend=args.llm_backend,
        model_id=args.llm_model,
        base_url=args.llm_base_url,
        api_key_env=args.llm_api_key_env,
    )

    log.info("Building pipeline...")
    bundle = build_pipeline(encoder_cfg, CacheConfig(max_capacity=0), llm_cfg)
    text_enc      = bundle.text_enc
    plain_retriever = bundle.retriever

    text_dim = int(text_enc.dim) if hasattr(text_enc, "dim") else encoder_cfg.text_dim

    # ── Load & stratify examples (same seed / strata as exp_graph_comparison) ─
    log.info("Loading HotpotQA (limit=%d)...", args.limit)
    loader   = build_loader("hotpotqa")
    all_exs  = take(loader(limit=args.limit), args.limit)

    strata: dict[str, list] = defaultdict(list)
    for ex in all_exs:
        if not ex.gold_doc_ids:
            continue
        dims = label_constraints(ex.question, nlp)
        strata[stratum_label(dims)].append(ex)

    rng = np.random.default_rng(args.seed)
    selected: list[tuple] = []
    for sl in STRATA_ORDER:
        pool = strata.get(sl, [])
        if len(pool) < args.min_stratum:
            continue
        n_take = min(len(pool), args.per_stratum)
        idx = rng.choice(len(pool), n_take, replace=False)
        for i in idx:
            selected.append((pool[i], sl))
    log.info("Selected %d examples", len(selected))

    # ── Pool corpus + seed ContentDB ─────────────────────────────────────────
    seen_texts: set[str] = set()
    all_passages: list[str] = []
    for ex, _ in selected:
        for ctx in ex.contexts:
            txt = ctx if isinstance(ctx, str) else str(ctx)
            if txt not in seen_texts:
                all_passages.append(txt)
                seen_texts.add(txt)
    log.info("Global corpus: %d passages", len(all_passages))

    log.info("Seeding ContentDB...")
    seed_db_from_examples(bundle.db, text_enc, [ex for ex, _ in selected])
    log.info("ContentDB: %d docs", len(bundle.db._docs))

    # ── HippoRAG (from cache) ─────────────────────────────────────────────────
    hipporag_retriever = None
    if "hipporag" in methods or "residual_hippo" in methods:
        hippo_emb = (
            f"Transformers/{args.text_model}"
            if args.encoder_type == "local"
            else "text-embedding-3-small"
        )
        log.info("Loading HippoRAG (save_dir=%s)...", args.hipporag_save_dir)
        hipporag_retriever = build_hipporag_retriever(
            passages=all_passages,
            llm_cfg=llm_cfg,
            embedding_model_name=hippo_emb,
            save_dir=args.hipporag_save_dir,
        )

    # ── ResidualRetriever instances ───────────────────────────────────────────
    residual_plain = None
    if "residual_plain" in methods:
        residual_plain = ResidualRetriever(
            db=bundle.db,
            text_enc=text_enc,
            round1_k=args.round1_k,
            extra_k=args.extra_k,
            n_rounds=args.n_rounds,
        )
        log.info(
            "ResidualRetriever (plain base): round1_k=%d extra_k=%d n_rounds=%d",
            args.round1_k, args.extra_k, args.n_rounds,
        )

    residual_hippo = None
    if "residual_hippo" in methods:
        residual_hippo = ResidualRetriever(
            db=bundle.db,
            text_enc=text_enc,
            round1_k=args.round1_k,
            extra_k=args.extra_k,
            n_rounds=args.n_rounds,
        )
        log.info(
            "ResidualRetriever (hipporag base): round1_k=%d extra_k=%d n_rounds=%d",
            args.round1_k, args.extra_k, args.n_rounds,
        )

    # ── Evaluation loop ───────────────────────────────────────────────────────
    rows: list[dict] = []
    for i, (ex, sl) in enumerate(selected):
        row = run_single(
            ex, methods,
            plain_retriever, hipporag_retriever,
            residual_plain, residual_hippo,
            args.top_k_list,
        )
        row["stratum"] = sl
        row["n_dims"]  = N_DIMS.get(sl, 0)
        rows.append(row)
        if (i + 1) % 50 == 0:
            log.info("[%d/%d] stratum=%s", i + 1, len(selected), sl)

    # ── Aggregate ─────────────────────────────────────────────────────────────
    stratum_summary: dict = {}
    for sl in STRATA_ORDER:
        sl_rows = [r for r in rows if r["stratum"] == sl]
        if not sl_rows:
            continue
        entry: dict = {"n_dims": N_DIMS.get(sl, 0)}
        for k in args.top_k_list:
            entry.update(agg(sl_rows, k, methods))
        stratum_summary[sl] = entry

    ndim_summary: dict = {}
    for nd in [1, 2, 3, 4]:
        nd_rows = [r for r in rows if r["n_dims"] == nd]
        if not nd_rows:
            continue
        entry = {}
        for k in args.top_k_list:
            entry.update(agg(nd_rows, k, methods))
        ndim_summary[nd] = entry

    summary = {
        "n_total":          len(rows),
        "top_k_list":       args.top_k_list,
        "methods":          sorted(methods),
        "n_passages_global": len(all_passages),
        "round1_k":         args.round1_k,
        "extra_k":          args.extra_k,
        "n_rounds":         args.n_rounds,
        "stratum_summary":  stratum_summary,
        "ndim_summary":     {str(k): v for k, v in ndim_summary.items()},
        "config":           vars(args),
    }

    out_dir = ensure_dir(Path(args.out))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_jsonl(out_dir / "per_query.jsonl", rows)
    log.info("Results written to %s", out_dir)

    # ── Print results table to stdout ─────────────────────────────────────────
    print_results(ndim_summary, args.top_k_list, methods)

    # ── Print gain table: residual vs single-shot ─────────────────────────────
    print("\n\n=== GAIN: residual_plain vs plain, residual_hippo vs hipporag ===")
    for k in args.top_k_list:
        if k <= args.round1_k:
            print(f"\n@{k}: (round1_k={args.round1_k} ≥ K — residual docs not yet included)")
            continue
        print(f"\n@{k}: (residual docs fill slots {args.round1_k+1}..{k})")
        for nd_key in sorted(ndim_summary.keys(), key=int):
            block = ndim_summary[nd_key]
            n = block.get("n", "?")
            plain_v = block.get(f"plain_all@{k}", float("nan"))
            rpla_v  = block.get(f"residual_plain_all@{k}", float("nan"))
            hippo_v = block.get(f"hipporag_all@{k}", float("nan"))
            rhip_v  = block.get(f"residual_hippo_all@{k}", float("nan"))
            print(
                f"  n_dims={nd_key} (n={n}): "
                f"plain {plain_v:.3f}→residual_plain {rpla_v:.3f} "
                f"({rpla_v-plain_v:+.3f})  |  "
                f"hippo {hippo_v:.3f}→residual_hippo {rhip_v:.3f} "
                f"({rhip_v-hippo_v:+.3f})"
            )


if __name__ == "__main__":
    main()
