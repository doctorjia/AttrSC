"""CacheCraftRAGPipeline — RAG pipeline with vLLM prefix-cache optimisation.

Approximates Cache-Craft (arXiv:2502.15734, SIGMOD 2025) by:
  1. Retrieving top-k chunks with a dense retriever.
  2. Optionally sorting chunks in canonical order (MD5 hash) to maximise
     prefix-cache reuse across queries.
  3. Generating an answer via a VLLMBackend (or any LLMBackend).

The pipeline records latency, per-query vLLM prefix-cache hit rate, and
answer quality metrics so it can be compared against AttrSC in experiments.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from attrhc.llm.base import LLMBackend
from attrhc.retrieval.content_db import Document
from attrhc.retrieval.retriever import DenseRetriever

from .chunk_cache import SYSTEM_PROMPT, ChunkCache

try:
    from .llm_backend import VLLMBackend as _VLLMBackend
    _HAS_VLLM_BACKEND = True
except ImportError:
    _HAS_VLLM_BACKEND = False


@dataclass
class CacheCraftResult:
    answer: str
    state: str               # "cachecraft" | "rag_prefix" | "rag_base"
    latency_ms: float = 0.0
    retrieve_ms: float = 0.0
    generate_ms: float = 0.0
    prefix_hit_rate: float = 0.0   # per-request prefix-cache hit rate (delta counter)
    prompt_tokens: int = 0         # from LLM usage dict
    completion_tokens: int = 0
    chunks_used: list[str] = field(default_factory=list)  # doc_ids


_ANSWER_PROMPT = """\
Context:
{context}

Question: {question}

Answer in one concise sentence."""


class CacheCraftRAGPipeline:
    """RAG pipeline optimised for vLLM prefix-cache reuse.

    Args:
        retriever:           Dense retriever over a ContentDB.
        llm:                 LLMBackend (typically VLLMBackend for full metrics).
        chunk_cache:         ChunkCache for canonical ordering.
        top_k:               Number of chunks to retrieve per query.
        use_canonical_order: If True, sort chunks before generation (Cache-Craft mode).
        state_label:         Label stored in CacheCraftResult.state (for bookkeeping).
    """

    def __init__(
        self,
        retriever: DenseRetriever,
        llm: LLMBackend,
        chunk_cache: ChunkCache,
        top_k: int = 8,
        use_canonical_order: bool = True,
        state_label: str = "cachecraft",
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.chunk_cache = chunk_cache
        self.top_k = top_k
        self.use_canonical_order = use_canonical_order
        self.state_label = state_label

    def run(self, query: str) -> CacheCraftResult:
        t_total = time.time()

        # ── Retrieve ──────────────────────────────────────────────────────────
        t_retr = time.time()
        hits: list[tuple[Document, float]] = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_retr) * 1000.0

        chunks: list[Document] = [doc for doc, _ in hits]
        if self.use_canonical_order:
            chunks = self.chunk_cache.sort_chunks(chunks)

        # ── Build prompt ──────────────────────────────────────────────────────
        context = "\n\n".join(c.text for c in chunks)
        prompt = _ANSWER_PROMPT.format(context=context, question=query)

        # ── Generate ──────────────────────────────────────────────────────────
        t_gen = time.time()
        resp = self.llm.generate(prompt, system=SYSTEM_PROMPT)
        generate_ms = (time.time() - t_gen) * 1000.0

        # ── Read prefix-cache hit rate if backend supports it ─────────────────
        hit_rate = 0.0
        if _HAS_VLLM_BACKEND and isinstance(self.llm, _VLLMBackend):
            hit_rate = self.llm.prefix_cache_hit_rate()

        latency_ms = (time.time() - t_total) * 1000.0
        return CacheCraftResult(
            answer=resp.text.strip(),
            state=self.state_label,
            latency_ms=round(latency_ms, 1),
            retrieve_ms=round(retrieve_ms, 1),
            generate_ms=round(generate_ms, 1),
            prefix_hit_rate=round(hit_rate, 4),
            prompt_tokens=resp.usage.get("prompt_tokens", 0),
            completion_tokens=resp.usage.get("completion_tokens", 0),
            chunks_used=[c.doc_id for c in chunks],
        )
