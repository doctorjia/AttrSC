"""Shared scaffolding for experiments.

Builds the AttrHC pipeline + a ContentDB seeded from per-example contexts
(used for HotpotQA / TimeQA / Loong) or from raw passages on disk (CRAG).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Iterable

from attrhc.cache import AttrHC
from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.decompose import Decomposer
from attrhc.encoders.geo_encoder import GeoEncoder
from attrhc.encoders.numeric_encoder import NumericEncoder
from attrhc.encoders.text_encoder import TextEncoder, OpenAIEmbedding
from attrhc.encoders.time_encoder import TimeEncoder
from attrhc.evaluator import Evaluator
from attrhc.llm.base import build_llm
from attrhc.rag.pipeline import AttrHCPipeline
from attrhc.retrieval import ContentDB, DenseRetriever

from data_pipeline.common import QAExample

log = logging.getLogger(__name__)


@dataclass
class PipelineBundle:
    pipeline: AttrHCPipeline
    cache: AttrHC
    retriever: DenseRetriever
    db: ContentDB
    text_enc: TextEncoder


def build_pipeline(
    encoder_cfg: EncoderConfig | None = None,
    cache_cfg: CacheConfig | None = None,
    llm_cfg: LLMConfig | None = None,
) -> PipelineBundle:
    encoder_cfg = encoder_cfg or EncoderConfig()
    cache_cfg = cache_cfg or CacheConfig()
    llm_cfg = llm_cfg or LLMConfig()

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

    db = ContentDB(dim=encoder_cfg.text_dim)
    retr = DenseRetriever(db=db, encoder=text_enc)

    cache = AttrHC(
        max_capacity=cache_cfg.max_capacity,
        sim_threshold=cache_cfg.similarity_threshold,
        decay_lambda=cache_cfg.decay_lambda,
        ewma_beta=cache_cfg.ewma_beta,
        ref=tuple(cache_cfg.hv_reference),
    )
    llm = build_llm(llm_cfg)
    decomposer = Decomposer(llm=llm)
    evaluator = Evaluator(llm=llm)

    pipeline = AttrHCPipeline(
        decomposer=decomposer,
        cache=cache,
        retriever=retr,
        gen_llm=llm,
        evaluator=evaluator,
        text_encoder=text_enc,
        time_encoder=time_enc,
        numeric_encoder=num_enc,
        geo_encoder=geo_enc,
    )
    return PipelineBundle(pipeline=pipeline, cache=cache, retriever=retr, db=db, text_enc=text_enc)


def warmup_cache(
    pipeline: AttrHCPipeline,
    examples: list[QAExample],
    warmup_queries: int = 50,
) -> None:
    """Pre-populate the cache by running warmup queries before timed evaluation."""
    warmup_examples = examples[:warmup_queries]
    for ex in warmup_examples:
        try:
            pipeline.run(ex.question)
        except Exception as e:
            log.warning("warmup query failed: %s", e)
    log.info("Cache warmup completed with %d queries", len(warmup_examples))


def seed_db_from_examples(db: ContentDB, text_enc: TextEncoder, examples: Iterable[QAExample]) -> None:
    """Insert each context passage of each example as a doc with a stable id."""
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
                _flush(db, text_enc, pending_ids, pending_texts)
                pending_ids.clear()
                pending_texts.clear()
    if pending_texts:
        _flush(db, text_enc, pending_ids, pending_texts)


def _flush(db: ContentDB, text_enc: TextEncoder, ids: list[str], texts: list[str]) -> None:
    embs = text_enc.encode(texts)
    for did, txt, emb in zip(ids, texts, embs):
        db.add(did, txt, emb)
