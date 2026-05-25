"""Loong baseline comparison: CARA vs GraphRAG / LightRAG / RAPTOR / HippoRAG v2.

Evaluation design
-----------------
* Three shared domain indexes are built once (financial / legal / paper).
  All queries within a domain retrieve from the same global corpus.
* Primary metric: hit@k — fraction of queries where at least one retrieved
  chunk contains any gold entity name.  This is a proxy for answer recall
  and requires no LLM call.
* Secondary metric (--generate): char-level F1 between LLM-generated answer
  and gold answer (Chinese-safe).

Methods compared
----------------
  semantic   Standard dense cosine retrieval (baseline)
  cara       Constraint-aware retrieval (FactIndex + Pareto skyline)
  graphrag   Microsoft GraphRAG (local_search)
  lightrag   LightRAG hybrid KG retrieval
  raptor     RAPTOR hierarchical tree retrieval
  hipporag   HippoRAG v2 (PPR over entity KG)

Index caching
-------------
  Indexes are persisted in <out>/indexes/<method>_<domain>/.
  Subsequent runs skip rebuilding if the cache directory already exists.
  Delete a cache dir to force rebuild.

Usage
-----
# Retrieval-only (no LLM needed):
python -m experiments.exp_loong_baselines \\
    --loong-jsonl /root/Loong/data/loong.jsonl \\
    --doc-root    /root/Loong/data/doc \\
    --fact-index  results/fact_index/loong_financial.json \\
    --methods     semantic,cara,graphrag,lightrag,raptor,hipporag \\
    --domains     financial,legal,paper \\
    --out         results/exp_loong_baselines

# With end-to-end generation:
python -m experiments.exp_loong_baselines ... --generate \\
    --llm-backend openai --llm-model gpt-4.1-nano
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/root/raptor-rag")   # RAPTOR is not a pip package

from attrhc.config import EncoderConfig, LLMConfig
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.metrics import char_f1_score
from attrhc.retrieval.constraint_retriever import ConstraintRetriever, parse_constraint_regex
from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.retrieval.fact_extractor import HybridFactExtractor, extract_facts_regex
from attrhc.retrieval.fact_index import FactIndex
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from experiments.loong_doc_loader import DOMAINS, LoongDocLoader
from experiments.exp_constraint_analysis import classify_query

log = logging.getLogger("exp_loong_baselines")

# ── Constants ─────────────────────────────────────────────────────────────────

ALL_METHODS = ["semantic", "cara", "graphrag", "lightrag", "raptor", "hipporag"]
AVG_TOKENS_PER_CHUNK = 800  # conservative estimate for Loong chunks (~12k chars ÷ 15 chars/tok)

# ── Hit-rate evaluation ───────────────────────────────────────────────────────

def _hit(retrieved_texts: list[str], gold_entities: list[str]) -> int:
    """1 if any gold entity name appears (case-insensitive) in any retrieved chunk."""
    for entity in gold_entities:
        el = entity.lower()
        for text in retrieved_texts:
            if el in text.lower():
                return 1
    return 0


# ── Semantic retriever (shared ContentDB) ────────────────────────────────────

class SemanticRetriever:
    def __init__(self, db: ContentDB, text_enc: TextEncoder) -> None:
        self._db = db
        self._enc = text_enc

    def retrieve(self, query: str, top_k: int) -> list[str]:
        q_vec = np.asarray(self._enc.encode([query])[0], dtype=np.float32)
        q_vec /= np.linalg.norm(q_vec) + 1e-9
        hits = self._db.search(q_vec, top_k=top_k)
        return [doc.text for doc, _ in hits]


# ── CARA retriever (FactIndex + ConstraintRetriever) ─────────────────────────

class CARARetrieverWrapper:
    def __init__(self, cr: ConstraintRetriever) -> None:
        self._cr = cr

    def retrieve(self, query: str, top_k: int) -> list[str]:
        hits, _ = self._cr.retrieve(query, top_k=top_k)
        return [doc.text for doc, _ in hits]


# ── Domain index builder ──────────────────────────────────────────────────────

def _embed_passages(
    passages: list[str], text_enc: TextEncoder, batch: int = 64
) -> list[np.ndarray]:
    embs: list[np.ndarray] = []
    for i in range(0, len(passages), batch):
        batch_embs = text_enc.encode(passages[i : i + batch])
        embs.extend(np.asarray(e, dtype=np.float32) for e in batch_embs)
    return embs


def build_semantic_index(
    domain_docs: list[tuple[str, str]], text_enc: TextEncoder
) -> ContentDB:
    """Build ContentDB from (doc_id, text) pairs."""
    dim = getattr(text_enc, "dim", 768)
    db = ContentDB(dim=dim)
    texts = [t for _, t in domain_docs]
    log.info("Embedding %d %s documents...", len(texts), "")
    embs = _embed_passages(texts, text_enc)
    for (doc_id, text), emb in zip(domain_docs, embs):
        emb /= np.linalg.norm(emb) + 1e-9
        db.add(doc_id, text, emb)
    return db


def _build_fact_index_inline(
    domain: str,
    domain_docs: list[tuple[str, str]],
    llm_cfg: LLMConfig | None,
    cache_path: Path,
) -> FactIndex:
    """Extract facts from domain_docs and build a FactIndex.

    Uses the same doc_ids as ContentDB so chunk_id lookups succeed.
    Cached to cache_path; loaded on subsequent runs.
    """
    if cache_path.exists():
        fi = FactIndex.load(cache_path)
        log.info("CARA: loaded cached FactIndex for %s (%d facts)", domain, fi.n_facts)
        return fi

    log.info("CARA: building FactIndex for %s (%d docs)...", domain, len(domain_docs))
    if domain == "paper":
        log.info("CARA: paper domain has no structured facts — returning empty index")
        fi = FactIndex()
        fi.save(cache_path)
        return fi

    if llm_cfg is None:
        log.warning("CARA: no LLM config for %s — using regex-only extraction", domain)
        extractor = HybridFactExtractor(llm=None)
    else:
        try:
            from attrhc.llm.base import build_llm
            llm = build_llm(llm_cfg)
            # Use LLMFactExtractor directly: regex alone extracts mostly noise
            # metadata (证券代码, 公告编号) from SEC filings, which prevents LLM
            # fallback from triggering in HybridFactExtractor.
            from attrhc.retrieval.fact_extractor import LLMFactExtractor
            extractor = LLMFactExtractor(llm)
            log.info("CARA: using LLM extraction for %s (model=%s)", domain, llm_cfg.model_id)
        except Exception as e:
            log.warning("CARA: LLM build failed: %s — falling back to regex", e)
            extractor = HybridFactExtractor(llm=None)

    fi = FactIndex()
    for i, (doc_id, text) in enumerate(domain_docs):
        # entity = company/case name extracted from prefix line if present
        entity = doc_id.split("::", 1)[-1]  # strip "fin::" / "legal::" / "paper::"
        facts = extractor.extract(doc_id, entity, text)
        fi.add_facts(facts)
        if (i + 1) % 50 == 0:
            log.info("  %d/%d docs, %d facts so far", i + 1, len(domain_docs), fi.n_facts)

    log.info("CARA: FactIndex built for %s: %d facts", domain, fi.n_facts)
    fi.save(cache_path)
    return fi


def build_cara_retriever(
    domain: str,
    domain_docs: list[tuple[str, str]],
    text_enc: TextEncoder,
    fact_index_path: str | Path | None,
    db: ContentDB,
    llm_cfg: LLMConfig | None = None,
    inline_cache_path: Path | None = None,
) -> CARARetrieverWrapper | None:
    """Build CARA retriever.

    Priority:
    1. Load from explicit fact_index_path if provided and exists.
    2. Build inline from domain_docs (using consistent doc_ids) and cache.
    3. Return None (skip CARA) only if both options fail.
    """
    fi: FactIndex | None = None

    if fact_index_path is not None and Path(fact_index_path).exists():
        fi = FactIndex.load(fact_index_path)
        log.info("CARA: loaded FactIndex from %s (%d facts)", fact_index_path, fi.n_facts)
    elif inline_cache_path is not None:
        fi = _build_fact_index_inline(domain, domain_docs, llm_cfg, inline_cache_path)
    else:
        log.warning("CARA: no FactIndex source for domain=%s — skipping", domain)
        return None

    if fi is None or fi.n_facts == 0:
        log.warning("CARA: empty FactIndex for domain=%s — skipping", domain)
        return None

    cr = ConstraintRetriever(db=db, text_enc=text_enc, fact_index=fi, min_coverage=0.15)
    return CARARetrieverWrapper(cr)


def build_graphrag_index(
    domain: str,
    passages: list[str],
    index_dir: Path,
    llm_cfg: LLMConfig,
) -> Any | None:
    try:
        from experiments.graphrag_adapter import build_graphrag_retriever
    except ImportError as e:
        log.warning("GraphRAG not available: %s", e)
        return None
    retriever = build_graphrag_retriever(
        passages=passages,
        llm_cfg=llm_cfg,
        output_dir=index_dir,
    )
    return retriever


def build_lightrag_index(
    domain: str,
    passages: list[str],
    index_dir: Path,
    text_enc: TextEncoder,
    llm_cfg: LLMConfig,
) -> Any | None:
    try:
        from experiments.lightrag_adapter import build_lightrag_retriever
    except ImportError as e:
        log.warning("LightRAG not available: %s", e)
        return None
    dim = getattr(text_enc, "dim", 768)
    retriever = build_lightrag_retriever(
        passages=passages,
        text_enc=text_enc,
        text_dim=dim,
        llm_cfg=llm_cfg,
        working_dir=index_dir,
    )
    return retriever


def build_raptor_index(
    domain: str,
    passages: list[str],
    index_dir: Path,
    text_enc: TextEncoder,
    llm_cfg: LLMConfig,
) -> Any | None:
    try:
        from experiments.raptor_adapter import build_raptor_retriever, RaptorRetriever
    except ImportError as e:
        log.warning("RAPTOR not available: %s", e)
        return None
    tree_path = index_dir / "raptor_tree.pkl"
    if tree_path.exists():
        log.info("RAPTOR: loading cached tree from %s", tree_path)
        return RaptorRetriever.load(tree_path, text_enc)
    retriever = build_raptor_retriever(passages=passages, text_enc=text_enc, llm_cfg=llm_cfg)
    index_dir.mkdir(parents=True, exist_ok=True)
    retriever.save(tree_path)
    return retriever


def build_hipporag_index(
    domain: str,
    passages: list[str],
    index_dir: Path,
    llm_cfg: LLMConfig,
) -> Any | None:
    try:
        from experiments.hipporag_adapter import build_hipporag_retriever
    except ImportError as e:
        log.warning("HippoRAG not available: %s", e)
        return None
    retriever = build_hipporag_retriever(
        passages=passages,
        llm_cfg=llm_cfg,
        save_dir=index_dir,
    )
    return retriever


# ── Unified retrieve call ─────────────────────────────────────────────────────

def retrieve_texts(method: str, retriever: Any, query: str, top_k: int) -> list[str]:
    """Uniform retrieval interface across all methods."""
    if retriever is None:
        return []
    try:
        if method in ("semantic", "cara"):
            return retriever.retrieve(query, top_k=top_k)
        elif method == "raptor":
            # RaptorRetriever returns Node objects
            nodes = retriever.retrieve(query, top_k=top_k)
            return [n.text for n in nodes]
        else:
            # graphrag, lightrag, hipporag all return list[str]
            return retriever.retrieve(query, top_k=top_k)
    except Exception as e:
        log.warning("retrieve failed for method=%s query=%r: %s", method, query[:60], e)
        return []


# ── Aggregation ───────────────────────────────────────────────────────────────

def aggregate(rows: list[dict], methods: list[str]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"domain:{r['domain']}"].append(r)
        groups[f"ctype:{r['constraint_type']}"].append(r)
        groups[f"L{r['level']}:{r['domain']}"].append(r)

    result = {}
    for key, group in sorted(groups.items()):
        n = max(len(group), 1)
        entry: dict[str, Any] = {"n": n}
        for m in methods:
            hit_key = f"{m}_hit"
            n_key = f"{m}_n"
            entry[f"{m}_hit_rate"] = round(sum(r.get(hit_key, 0) for r in group) / n, 3)
            entry[f"{m}_avg_chunks"] = round(sum(r.get(n_key, 0) for r in group) / n, 2)
        # Token reduction vs semantic
        sem_tokens = sum(r.get("semantic_n", 0) for r in group) * AVG_TOKENS_PER_CHUNK
        for m in methods:
            if m == "semantic":
                continue
            m_tokens = sum(r.get(f"{m}_n", 0) for r in group) * AVG_TOKENS_PER_CHUNK
            if sem_tokens > 0:
                entry[f"{m}_token_reduction_pct"] = round(
                    100 * (1 - m_tokens / sem_tokens), 1
                )
        result[key] = entry
    return result


def print_results(agg: dict, methods: list[str]) -> None:
    all_v = agg.get("all", {})
    n = all_v.get("n", 0)
    print(f"\n=== Loong Baseline Comparison  (n={n}) ===")
    hdr = f"{'Group':<30}" + "".join(f"  {m:>10}" for m in methods)
    print(hdr)
    print("-" * len(hdr))
    for key in sorted(agg):
        v = agg[key]
        hits = "".join(f"  {v.get(f'{m}_hit_rate', 0):>10.3f}" for m in methods)
        print(f"{key:<30}{hits}  (n={v['n']})")
    print()
    if "cara" in methods and "semantic" in methods:
        red = all_v.get("cara_token_reduction_pct", 0)
        print(f"CARA token reduction vs semantic: {red:.1f}%")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Loong RAG baseline comparison")
    p.add_argument("--loong-jsonl", default="/root/Loong/data/loong.jsonl")
    p.add_argument("--doc-root",    default="/root/Loong/data/doc")
    p.add_argument("--fact-index-financial",
                   default="results/fact_index/loong_financial.json",
                   help="Pre-built FactIndex for financial domain")
    p.add_argument("--fact-index-legal",
                   default=None,
                   help="Pre-built FactIndex for legal domain (optional)")
    p.add_argument("--methods",
                   default="semantic,cara",
                   help="Comma-separated list of methods to run")
    p.add_argument("--domains",
                   default="financial,legal,paper",
                   help="Comma-separated list of domains to evaluate")
    p.add_argument("--top-k",    type=int, default=10)
    p.add_argument("--limit",    type=int, default=None,
                   help="Max queries per (domain, constraint_type) cell for quick runs")
    p.add_argument("--seed",     type=int, default=42)
    # Encoder
    p.add_argument("--encoder-type",  default="local", choices=["local", "openai"])
    p.add_argument("--text-model",    default="BAAI/bge-base-en-v1.5")
    # LLM (only needed for graph-based methods and --generate)
    p.add_argument("--llm-backend",   default="openai")
    p.add_argument("--llm-model",     default="gpt-4.1-nano")
    p.add_argument("--llm-base-url",  default=None)
    p.add_argument("--llm-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--generate",      action="store_true",
                   help="Run end-to-end generation and compute char-F1")
    p.add_argument("--out",  default="results/exp_loong_baselines")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)

    methods  = [m.strip() for m in args.methods.split(",")]
    domains  = [d.strip() for d in args.domains.split(",")]
    out_dir  = ensure_dir(Path(args.out))
    idx_root = ensure_dir(out_dir / "indexes")

    # ── Build text encoder ─────────────────────────────────────────────────
    log.info("Loading encoder: %s", args.text_model)
    if args.encoder_type == "openai":
        from attrhc.encoders.text_encoder import OpenAIEmbedding
        text_enc = OpenAIEmbedding(model=args.text_model)
    else:
        text_enc = TextEncoder(model_name=args.text_model)

    # LLM config (needed for graph-based methods, CARA fact extraction, and generation)
    needs_llm = any(m in methods for m in ("graphrag", "lightrag", "raptor", "hipporag", "cara"))
    if needs_llm or args.generate:
        from attrhc.llm.base import build_llm
        llm_cfg = LLMConfig(
            backend=args.llm_backend,
            model_id=args.llm_model,
            base_url=args.llm_base_url,
            api_key_env=args.llm_api_key_env,
        )
        gen_llm = build_llm(llm_cfg) if args.generate else None
    else:
        llm_cfg = LLMConfig()
        gen_llm = None

    # ── Doc loader ─────────────────────────────────────────────────────────
    loader = LoongDocLoader(args.doc_root)

    # ── Per-domain index building ──────────────────────────────────────────
    domain_retrievers: dict[str, dict[str, Any]] = {}   # domain → {method → retriever}
    domain_dbs: dict[str, ContentDB] = {}

    for domain in domains:
        log.info("=== Building indexes for domain: %s ===", domain)
        domain_docs = loader.load_all(domain)
        passages = [text for _, text in domain_docs]

        # Semantic ContentDB (shared by semantic + cara)
        db = build_semantic_index(domain_docs, text_enc)
        domain_dbs[domain] = db

        retrievers: dict[str, Any] = {}

        if "semantic" in methods:
            retrievers["semantic"] = SemanticRetriever(db, text_enc)

        if "cara" in methods:
            fi_path = (
                args.fact_index_financial if domain == "financial"
                else args.fact_index_legal if domain == "legal"
                else None
            )
            inline_cache = ensure_dir(idx_root) / f"cara_factindex_{domain}.json"
            cara = build_cara_retriever(
                domain, domain_docs, text_enc, fi_path, db,
                llm_cfg=llm_cfg,
                inline_cache_path=inline_cache,
            )
            retrievers["cara"] = cara  # may be None → will be skipped

        if "graphrag" in methods:
            idir = ensure_dir(idx_root / f"graphrag_{domain}")
            retrievers["graphrag"] = build_graphrag_index(domain, passages, idir, llm_cfg)

        if "lightrag" in methods:
            idir = ensure_dir(idx_root / f"lightrag_{domain}")
            retrievers["lightrag"] = build_lightrag_index(domain, passages, idir, text_enc, llm_cfg)

        if "raptor" in methods:
            idir = ensure_dir(idx_root / f"raptor_{domain}")
            retrievers["raptor"] = build_raptor_index(domain, passages, idir, text_enc, llm_cfg)

        if "hipporag" in methods:
            idir = ensure_dir(idx_root / f"hipporag_{domain}")
            retrievers["hipporag"] = build_hipporag_index(domain, passages, idir, llm_cfg)

        domain_retrievers[domain] = retrievers
        log.info("Domain %s: indexes ready for methods %s", domain, list(retrievers))

    # ── Query evaluation ───────────────────────────────────────────────────
    rows: list[dict] = []

    # Track per-cell query count for --limit
    cell_counts: dict[tuple, int] = defaultdict(int)

    for rec in loader.iter_queries(args.loong_jsonl):
        domain = rec.get("type", "")
        level  = rec.get("level", 0)
        if domain not in domains:
            continue

        gold_entities: list[str] = rec.get("doc", [])
        gold_answer: str = str(rec.get("answer", ""))
        query: str = rec.get("question", "")
        ctype = classify_query(query)

        cell_key = (domain, ctype)
        if args.limit and cell_counts[cell_key] >= args.limit:
            continue
        cell_counts[cell_key] += 1

        retrievers = domain_retrievers.get(domain, {})
        row: dict[str, Any] = {
            "qid": rec.get("id", ""),
            "level": level,
            "domain": domain,
            "constraint_type": ctype,
            "question": query[:120],
            "gold_entities": gold_entities[:3],
            "gold_answer": gold_answer[:80],
        }

        for method in methods:
            retr = retrievers.get(method)
            texts = retrieve_texts(method, retr, query, args.top_k)
            hit = _hit(texts, gold_entities) if texts else 0
            row[f"{method}_hit"] = hit
            row[f"{method}_n"] = len(texts)
            if retr is None:
                row[f"{method}_skip"] = True

        # Optional end-to-end generation (semantic context only for speed)
        if args.generate and gen_llm and "semantic" in methods:
            sem_texts = retrieve_texts("semantic", retrievers.get("semantic"), query, args.top_k)
            if sem_texts:
                context = "\n---\n".join(sem_texts[:args.top_k])
                prompt = (
                    f"根据以下资料回答问题，只给出答案，不要解释。\n\n"
                    f"资料：\n{context}\n\n问题：{query}\n答案："
                )
                try:
                    resp = gen_llm.generate(prompt)
                    pred = resp.text.strip().splitlines()[0]
                    row["sem_generated"] = pred
                    row["sem_char_f1"] = round(char_f1_score(pred, gold_answer), 3)
                except Exception as e:
                    log.warning("generation failed: %s", e)

        rows.append(row)

    log.info("Evaluated %d queries across domains %s", len(rows), domains)

    # ── Aggregate & save ───────────────────────────────────────────────────
    active_methods = [m for m in methods if any(r.get(f"{m}_n", 0) > 0 for r in rows)]
    agg = aggregate(rows, active_methods)

    summary = {
        "n_queries": len(rows),
        "methods": active_methods,
        "domains": domains,
        "top_k": args.top_k,
        "avg_tokens_per_chunk": AVG_TOKENS_PER_CHUNK,
        "results": agg,
        "config": vars(args),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    write_jsonl(out_dir / "per_query.jsonl", rows)
    log.info("Results written to %s", out_dir)

    print_results(agg, active_methods)


if __name__ == "__main__":
    main()
