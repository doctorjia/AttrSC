"""Shared scaffolding for experiments.

Builds the AttrHC pipeline + a ContentDB seeded from per-example contexts
(used for HotpotQA / TimeQA / Loong) or from raw passages on disk (CRAG).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Iterable

from attrhc.cache import AttrHC, AttrPayload, CacheEntry
from attrhc.cache.skyline.typed_skyline import _parse_iso_to_ts
from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.decompose import Decomposer
from attrhc.decompose.schema import AttrType, EntitySubGoal, GeoSubGoal, NumericSubGoal, TimeSubGoal
from attrhc.encoders.geo_encoder import GeoEncoder
from attrhc.encoders.numeric_encoder import NumericEncoder
from attrhc.encoders.text_encoder import TextEncoder, OpenAIEmbedding
from attrhc.encoders.time_encoder import TimeEncoder
from attrhc.evaluator import Evaluator
from attrhc.llm.base import build_llm
from attrhc.rag.pipeline import AttrHCPipeline
from attrhc.retrieval import ContentDB, DocEnricher, SkylineRetriever

from data_pipeline.common import QAExample

log = logging.getLogger(__name__)


@dataclass
class PipelineBundle:
    pipeline: AttrHCPipeline
    cache: AttrHC
    retriever: SkylineRetriever
    db: ContentDB
    text_enc: TextEncoder
    enricher: DocEnricher | None = None


def build_pipeline(
    encoder_cfg: EncoderConfig | None = None,
    cache_cfg: CacheConfig | None = None,
    llm_cfg: LLMConfig | None = None,
    decomp_llm_cfg: LLMConfig | None = None,
    enrich_docs: bool = False,
) -> PipelineBundle:
    encoder_cfg = encoder_cfg or EncoderConfig()
    cache_cfg = cache_cfg or CacheConfig()
    llm_cfg = llm_cfg or LLMConfig()
    decomp_llm_cfg = decomp_llm_cfg or llm_cfg

    if encoder_cfg.encoder_type == "openai":
        text_enc = OpenAIEmbedding(
            model=encoder_cfg.embedding_model,
            api_key=encoder_cfg.embedding_api_key_env,
            base_url=encoder_cfg.embedding_base_url,
            batch_size=encoder_cfg.batch_size,
            normalize=encoder_cfg.normalize,
        )
    else:
        text_enc = TextEncoder(
            model_name=encoder_cfg.text_model,
            device=encoder_cfg.device,
            batch_size=encoder_cfg.batch_size,
            max_length=encoder_cfg.max_length,
            normalize=encoder_cfg.normalize,
        )
    time_enc = TimeEncoder()
    num_enc = NumericEncoder()
    geo_enc = GeoEncoder()

    # Infer actual embedding dim from the encoder object (OpenAIEmbedding has .dim property;
    # sentence-transformers TextEncoder exposes get_sentence_embedding_dimension() lazily).
    # Fall back to encoder_cfg.text_dim only when both are unavailable.
    if hasattr(text_enc, "dim"):
        actual_dim = int(text_enc.dim)
    else:
        actual_dim = encoder_cfg.text_dim
    db = ContentDB(dim=actual_dim)
    retr = SkylineRetriever(
        db=db,
        encoder=text_enc,
        theta_tau=getattr(cache_cfg, "theta_tau", 0.5),
        theta_omega=getattr(cache_cfg, "theta_omega", 0.7),
    )

    cache = AttrHC(
        max_capacity=cache_cfg.max_capacity,
        sim_threshold=cache_cfg.similarity_threshold,
        decay_lambda=cache_cfg.decay_lambda,
        ewma_beta=cache_cfg.ewma_beta,
        ref=tuple(cache_cfg.hv_reference),
        skyline_mode=cache_cfg.skyline_mode,
        eviction_min_recency=cache_cfg.eviction_min_recency,
        hit_norm=cache_cfg.hit_norm,
        fusion=getattr(cache_cfg, "skyline_fusion", "geometric"),
        min_serve_confidence=getattr(cache_cfg, "min_serve_confidence", 0.0),
        theta_tau=getattr(cache_cfg, "theta_tau", 0.5),
        theta_omega=getattr(cache_cfg, "theta_omega", 0.7),
        score_plateau_bins=getattr(cache_cfg, "score_plateau_bins", 10),
        eviction_alpha=getattr(cache_cfg, "eviction_alpha", 0.3),
    )
    gen_llm = build_llm(llm_cfg)
    decomp_llm = build_llm(decomp_llm_cfg)
    decomposer = Decomposer(llm=decomp_llm)
    evaluator = Evaluator(llm=gen_llm)

    pipeline = AttrHCPipeline(
        decomposer=decomposer,
        cache=cache,
        retriever=retr,
        gen_llm=gen_llm,
        evaluator=evaluator,
        text_encoder=text_enc,
        time_encoder=time_enc,
        numeric_encoder=num_enc,
        geo_encoder=geo_enc,
        async_write_back=getattr(cache_cfg, "async_write_back", False),
    )
    enricher = DocEnricher(text_encoder=text_enc, geo_encoder=geo_enc) if enrich_docs else None
    return PipelineBundle(pipeline=pipeline, cache=cache, retriever=retr, db=db, text_enc=text_enc, enricher=enricher)


def warmup_cache(
    pipeline: AttrHCPipeline,
    examples: list[QAExample],
    warmup_queries: int = 50,
) -> None:
    """Pre-populate the cache by running warmup queries before timed evaluation.

    In warmup mode, evaluation is skipped and write-back is forced to fill cache.
    """
    warmup_examples = examples[:warmup_queries]
    for ex in warmup_examples:
        try:
            pipeline.run(ex.question, warmup_mode=True)
        except Exception as e:
            log.warning("warmup query failed: %s", e)
    log.info("Cache warmup completed with %d queries", len(warmup_examples))


def direct_inject_warmup(
    pipeline: AttrHCPipeline,
    examples: list[QAExample],
    inject_count: int | None = None,
    confidence: float = 0.85,
    store_evidence_ids: bool = False,
) -> int:
    """Directly inject examples with gold answers into the cache.

    Bypasses LLM generation and evaluation entirely.  Each example's first gold
    answer is inserted as a high-confidence CacheEntry after running only the
    decomposer + type-specific encoders (the lightweight path).

    store_evidence_ids: if True, store the example's own context IDs as
        evidence_ids in the cache entry.  Disabled by default because those IDs
        refer to the *warmup* question's documents — injecting them as seeds for
        a *different* test query's partial hit produces irrelevant context and
        degrades generation quality.

    NOTE – fairness caveat:
        If the same examples are later evaluated in the benchmark the cache will
        produce trivial ALL-hits for those exact questions, inflating cache-on
        accuracy against cache-off.  Use a held-out split (see --warmup-split)
        for a fair accuracy comparison.  For latency / hit-rate analysis this
        approach is fine.

    Returns the number of successfully injected entries.
    """
    if inject_count is not None:
        examples = examples[:inject_count]

    injected = 0
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        if not gold:
            continue
        try:
            decomp = pipeline.decomposer(ex.question)
            sg_emb = pipeline._encode_sub_goals(decomp.sub_goals)
            q_emb = pipeline.text_enc.encode([ex.question])[0]
            evidence_ids = (
                [f"{ex.qid}::ctx{j}" for j in range(len(ex.contexts))]
                if store_evidence_ids else []
            )

            from attrhc.decompose.rule_based import (
                detect_query_op as _dqop, extract_predicate as _epred,
                has_deictic_time as _hdt, extract_polar_tokens as _ept,
                extract_answer_head as _eah,
            )
            entry = CacheEntry(
                query=ex.question,
                answer=gold,
                query_embedding=q_emb,
                evidence_ids=evidence_ids,
                confidence=confidence,
                content_tokens=set(decomp.content_tokens),  # v2 noun-overlap gate
                query_op=_dqop(ex.question),
                predicate=_epred(ex.question),
                has_deictic=_hdt(ex.question),
                polar_tokens=_ept(ex.question),
                answer_head=_eah(ex.question),
            )
            for i, g in enumerate(decomp.sub_goals):
                emb = sg_emb.get(i)
                if emb is None:
                    continue
                if isinstance(g, EntitySubGoal):
                    txt = str(g.value or "")
                    if txt:
                        entry.add_attribute(g.type, AttrPayload(value=g.value, embedding=emb, raw_text=txt))
                elif isinstance(g, TimeSubGoal):
                    ts0 = _parse_iso_to_ts(g.start)
                    ts1 = _parse_iso_to_ts(g.end)
                    if ts0 is None:
                        ts0 = ts1
                    if ts0 is not None:
                        entry.add_attribute(
                            AttrType.TIME,
                            AttrPayload(
                                value=(ts0, ts1 if ts1 is not None else ts0),
                                embedding=emb,
                                raw_text=f"{g.start}..{g.end}",
                            ),
                        )
                elif isinstance(g, NumericSubGoal):
                    entry.add_attribute(
                        AttrType.NUMERIC,
                        AttrPayload(value=g.value, embedding=emb, raw_text=f"{g.value} {g.unit or ''}".strip()),
                    )
                elif isinstance(g, GeoSubGoal):
                    entry.add_attribute(
                        AttrType.GEO,
                        AttrPayload(value=g.name, embedding=emb, raw_text=g.name or ""),
                    )
            pipeline.cache.insert(entry)
            injected += 1
        except Exception as exc:
            log.warning("direct_inject failed for %s: %s", ex.qid, exc)

    log.info("Direct injection done: %d/%d entries inserted", injected, len(examples))
    return injected


def generate_warmup_answers(
    retriever,
    gen_llm,
    examples: list["QAExample"],
    top_k: int = 8,
    cache_path: "Path | None" = None,
) -> dict[str, str]:
    """Generate LLM answers for warmup examples using a neutral retriever.

    Generates once and saves to cache_path (JSON). On subsequent calls with
    the same cache_path, loads from disk instead of calling the LLM again.

    Returns {qid: answer}.
    """
    import json
    from pathlib import Path
    from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL

    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            with open(cache_path) as f:
                answers = json.load(f)
            log.info("Loaded %d warmup answers from %s", len(answers), cache_path)
            return answers

    log.info("Generating warmup answers for %d examples via LLM...", len(examples))
    answers: dict[str, str] = {}
    for i, ex in enumerate(examples):
        try:
            docs = retriever.retrieve(ex.question, top_k=top_k)
            evidence = "\n".join(f"[{j}] {d.text}" for j, (d, _) in enumerate(docs))
            resp = gen_llm.generate(
                GEN_USER_TMPL.format(query=ex.question, evidence=evidence or "(none)"),
                system=GEN_SYSTEM,
            )
            answers[ex.qid] = resp.text.strip()
        except Exception as exc:
            log.warning("warmup generate failed for %s: %s", ex.qid, exc)
            answers[ex.qid] = ""
        if (i + 1) % 10 == 0:
            log.info("  warmup generation: %d/%d done", i + 1, len(examples))

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(answers, f, ensure_ascii=False, indent=2)
        log.info("Saved %d warmup answers to %s", len(answers), cache_path)

    return answers


def inject_llm_warmup(
    pipeline: "AttrHCPipeline",
    examples: list["QAExample"],
    llm_answers: dict[str, str],
    confidence: float = 0.85,
) -> int:
    """Inject pre-computed LLM answers into AttrHC cache.

    Like direct_inject_warmup() but uses llm_answers[ex.qid] instead of gold.
    Skips examples with no answer. Returns number of successfully injected entries.
    """
    injected = 0
    for ex in examples:
        answer = llm_answers.get(ex.qid, "")
        if not answer:
            continue
        try:
            decomp = pipeline.decomposer(ex.question)
            sg_emb = pipeline._encode_sub_goals(decomp.sub_goals)
            q_emb = pipeline.text_enc.encode([ex.question])[0]
            from attrhc.decompose.rule_based import (
                detect_query_op as _dqop, extract_predicate as _epred,
                has_deictic_time as _hdt, extract_polar_tokens as _ept,
                extract_answer_head as _eah,
            )
            entry = CacheEntry(
                query=ex.question,
                answer=answer,
                query_embedding=q_emb,
                confidence=confidence,
                content_tokens=set(decomp.content_tokens),  # v2 noun-overlap gate
                query_op=_dqop(ex.question),
                predicate=_epred(ex.question),
                has_deictic=_hdt(ex.question),
                polar_tokens=_ept(ex.question),
                answer_head=_eah(ex.question),
            )
            for i, g in enumerate(decomp.sub_goals):
                emb = sg_emb.get(i)
                if emb is None:
                    continue
                if isinstance(g, EntitySubGoal):
                    txt = str(g.value or "")
                    if txt:
                        entry.add_attribute(g.type, AttrPayload(value=g.value, embedding=emb, raw_text=txt))
                elif isinstance(g, TimeSubGoal):
                    ts0 = _parse_iso_to_ts(g.start)
                    ts1 = _parse_iso_to_ts(g.end)
                    if ts0 is None:
                        ts0 = ts1
                    if ts0 is not None:
                        entry.add_attribute(
                            AttrType.TIME,
                            AttrPayload(
                                value=(ts0, ts1 if ts1 is not None else ts0),
                                embedding=emb,
                                raw_text=f"{g.start}..{g.end}",
                            ),
                        )
                elif isinstance(g, NumericSubGoal):
                    entry.add_attribute(
                        AttrType.NUMERIC,
                        AttrPayload(value=g.value, embedding=emb, raw_text=f"{g.value} {g.unit or ''}".strip()),
                    )
                elif isinstance(g, GeoSubGoal):
                    entry.add_attribute(
                        AttrType.GEO,
                        AttrPayload(value=g.name, embedding=emb, raw_text=g.name or ""),
                    )
            pipeline.cache.insert(entry)
            injected += 1
        except Exception as exc:
            log.warning("inject_llm_warmup failed for %s: %s", ex.qid, exc)
    log.info("LLM warmup injection done: %d/%d entries inserted", injected, len(examples))
    return injected


def direct_inject_warmup_with_retrieval(
    pipeline: "AttrHCPipeline",
    examples: list,
    inject_count: int | None = None,
    confidence: float = 0.85,
    retrieve_k: int = 5,
) -> int:
    """Inject warmup cache entries, retrieving evidence doc_ids from the database.

    Unlike direct_inject_warmup(), this variant retrieves relevant passages from
    ContentDB using the query embedding rather than using ex.contexts. Required
    when ex.contexts is empty (e.g. PopQA, which has no bundled passages).
    """
    import numpy as np

    if inject_count is not None:
        examples = examples[:inject_count]

    injected = 0
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        if not gold:
            continue
        try:
            decomp = pipeline.decomposer(ex.question)
            sg_emb = pipeline._encode_sub_goals(decomp.sub_goals)
            q_emb = pipeline.text_enc.encode([ex.question])[0]

            hits = pipeline.retriever.db.search(q_emb.astype("float32"), top_k=retrieve_k)
            evidence_ids = [d.doc_id for d, _ in hits]

            from attrhc.decompose.rule_based import (
                detect_query_op as _dqop, extract_predicate as _epred,
                has_deictic_time as _hdt, extract_polar_tokens as _ept,
                extract_answer_head as _eah,
            )
            entry = CacheEntry(
                query=ex.question,
                answer=gold,
                query_embedding=q_emb,
                evidence_ids=evidence_ids,
                confidence=confidence,
                content_tokens=set(decomp.content_tokens),  # v2 noun-overlap gate
                query_op=_dqop(ex.question),
                predicate=_epred(ex.question),
                has_deictic=_hdt(ex.question),
                polar_tokens=_ept(ex.question),
                answer_head=_eah(ex.question),
            )
            for i, g in enumerate(decomp.sub_goals):
                emb = sg_emb.get(i)
                if isinstance(g, EntitySubGoal):
                    txt = str(g.value or "")
                    if txt and emb is not None:
                        entry.add_attribute(
                            g.type, AttrPayload(value=g.value, embedding=emb, raw_text=txt)
                        )
                elif isinstance(g, TimeSubGoal):
                    ts0 = _parse_iso_to_ts(g.start)
                    ts1 = _parse_iso_to_ts(g.end)
                    if ts0 is None:
                        ts0 = ts1
                    if ts0 is not None:
                        entry.add_attribute(
                            AttrType.TIME,
                            AttrPayload(
                                value=(ts0, ts1 if ts1 is not None else ts0),
                                embedding=np.zeros(1, dtype=np.float32),
                                raw_text=f"{g.start}..{g.end}",
                            ),
                        )
                elif isinstance(g, NumericSubGoal):
                    entry.add_attribute(
                        AttrType.NUMERIC,
                        AttrPayload(value=g.value, embedding=np.zeros(1, dtype=np.float32), raw_text=f"{g.value} {g.unit or ''}".strip()),
                    )
                elif isinstance(g, GeoSubGoal):
                    if emb is not None:
                        entry.add_attribute(
                            AttrType.GEO,
                            AttrPayload(value=g.name, embedding=emb, raw_text=g.name or ""),
                        )
            pipeline.cache.insert(entry)
            injected += 1
        except Exception as exc:
            log.warning("direct_inject_with_retrieval failed for %s: %s", getattr(ex, 'qid', '?'), exc)

    log.info("Direct injection with retrieval done: %d/%d entries inserted", injected, len(examples))
    return injected


def seed_db_from_examples(
    db: ContentDB,
    text_enc: TextEncoder,
    examples: Iterable[QAExample],
    enricher: DocEnricher | None = None,
    db_cache_path: str | None = None,
) -> None:
    """Insert each context passage of each example as a doc with a stable id.

    If enricher is provided, each batch of documents is enriched with typed
    attribute fields (entity_embs, time_ranges, numeric_vals, geo_embs) before
    insertion so SkylineRetriever can use typed phi scores.

    If db_cache_path is given:
    - On startup: any docs already saved there are loaded into db, skipping
      re-enrichment for previously processed docs.
    - On finish: the updated db is written back so new docs accumulate
      incrementally across runs.
    """
    from pathlib import Path

    if db_cache_path and Path(db_cache_path).exists():
        cached = ContentDB.load(db_cache_path)
        db.add_many(cached._docs.values())
        log.info("Loaded %d docs from cache %s", len(cached), db_cache_path)

    pending_texts: list[str] = []
    pending_ids: list[str] = []
    for ex in examples:
        for j, ctx in enumerate(ex.contexts):
            doc_id = f"{ex.qid}::ctx{j}"
            if db.get(doc_id) is not None:
                continue
            pending_ids.append(doc_id)
            pending_texts.append(ctx if isinstance(ctx, str) else str(ctx))
            if len(pending_texts) >= 256:
                _flush(db, text_enc, pending_ids, pending_texts, enricher)
                pending_ids.clear()
                pending_texts.clear()
    if pending_texts:
        _flush(db, text_enc, pending_ids, pending_texts, enricher)

    if db_cache_path:
        db.save(db_cache_path)
        log.info("Saved ContentDB (%d docs) to %s", len(db), db_cache_path)


def _flush(
    db: ContentDB,
    text_enc: TextEncoder,
    ids: list[str],
    texts: list[str],
    enricher: DocEnricher | None = None,
) -> None:
    from attrhc.retrieval.content_db import Document
    import numpy as np

    embs = text_enc.encode(texts)
    if enricher is not None:
        docs = [
            Document(doc_id=did, text=txt, embedding=np.asarray(emb, dtype=np.float32))
            for did, txt, emb in zip(ids, texts, embs)
        ]
        enricher.enrich_batch(docs)
        for doc in docs:
            db.add_attributed(doc)
    else:
        for did, txt, emb in zip(ids, texts, embs):
            db.add(did, txt, emb)
