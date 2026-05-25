"""LightRAG adapter for MOSAIC comparison experiments.

Wires LightRAG (HKUDS/LightRAG) to our TextEncoder and LLM infrastructure
so the KG is built with the same BAAI/bge-base-en-v1.5 embeddings used by
PlainRAG and MOSAIC.  LLM calls (entity/relation extraction + keyword
generation) use our LLMConfig backend.

Retrieval uses hybrid mode (kg_query + naive_query) which consistently
outperforms local-only or global-only modes.

Usage::

    from experiments.lightrag_adapter import build_lightrag_retriever

    retriever = build_lightrag_retriever(
        passages=["Title: body...", ...],
        text_enc=bundle.text_enc,
        text_dim=768,
        llm_cfg=llm_cfg,                    # gpt-4.1-nano
        working_dir="/tmp/lightrag_exp",    # skip rebuild if exists
    )
    texts = retriever.retrieve(query, top_k=10)
    # texts: list[str] — chunk contents; use passage_title() for gold matching
"""

from __future__ import annotations

import asyncio
import logging
import sys
import tempfile
import threading
from pathlib import Path
from typing import List

log = logging.getLogger("lightrag_adapter")

# ── Add lightrag to path ──────────────────────────────────────────────────────
_LIGHTRAG_ROOT = Path("/root/lightrag")
if str(_LIGHTRAG_ROOT) not in sys.path:
    sys.path.insert(0, str(_LIGHTRAG_ROOT))


class LightRAGRetriever:
    """Thin wrapper around LightRAG for gold-recall evaluation.

    LightRAG uses asyncio.PriorityQueue internally, which is bound to the
    event loop it was created in.  Calling asyncio.run() multiple times
    creates a new event loop each time, which breaks those queues.
    We therefore create a single persistent event loop running in a
    background daemon thread and dispatch all coroutines to it via
    asyncio.run_coroutine_threadsafe().
    """

    def __init__(
        self,
        working_dir: str | Path,
        text_enc,
        text_dim: int,
        llm_cfg,
    ) -> None:
        from lightrag import LightRAG as _LightRAG
        from lightrag.lightrag import EmbeddingFunc, QueryParam
        from attrhc.llm.base import build_llm

        llm = build_llm(llm_cfg)

        # ── Persistent event loop in a background thread ───────────────────
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

        # ── Embedding function (run sync encoder in executor) ──────────────
        # LightRAG's EmbeddingFunc.__call__ calls result.size (numpy API) on
        # the return value, so we must return a numpy array, not a list.
        async def _embed(texts: List[str], **_):
            import numpy as np
            loop = asyncio.get_running_loop()
            embs = await loop.run_in_executor(None, lambda: text_enc.encode(texts))
            return np.asarray(embs, dtype=np.float32)

        emb_func = EmbeddingFunc(
            embedding_dim=text_dim,
            max_token_size=512,
            func=_embed,
        )

        # ── LLM function (sync LLM → async via executor) ──────────────────
        async def _llm_func(
            prompt: str,
            system_prompt: str | None = None,
            history_messages: list | None = None,
            **_,
        ) -> str:
            loop = asyncio.get_running_loop()
            resp = await loop.run_in_executor(
                None,
                lambda: llm.generate(prompt, system=system_prompt),
            )
            return resp.text

        self._rag = _LightRAG(
            working_dir=str(working_dir),
            embedding_func=emb_func,
            llm_model_func=_llm_func,
            llm_model_name=llm_cfg.model_id,
        )
        self._QueryParam = QueryParam

        # LightRAG requires explicit async storage initialization before use
        self._run(self._rag.initialize_storages(), timeout=60)

    def _run(self, coro, timeout: int = 3600):
        """Dispatch a coroutine to the persistent loop and block until done."""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    def __del__(self) -> None:
        try:
            self._loop.call_soon_threadsafe(self._loop.stop)
        except Exception:
            pass

    # ── Async core ────────────────────────────────────────────────────────────

    async def _ainsert(self, passages: List[str]) -> None:
        """Insert all passages as a single concatenated document."""
        corpus = "\n\n".join(passages)
        await self._rag.ainsert(corpus)

    async def _aretrieve(self, query: str, top_k: int) -> List[str]:
        result = await self._rag.aquery_data(
            query,
            self._QueryParam(mode="hybrid", top_k=top_k, chunk_top_k=top_k),
        )
        if result.get("status") != "success":
            log.warning("LightRAG aquery_data non-success: %s", result.get("status"))
            return []
        chunks = result.get("data", {}).get("chunks", [])
        return [c["content"] for c in chunks]

    # ── Sync public API ───────────────────────────────────────────────────────

    def index(self, passages: List[str]) -> None:
        """Build the LightRAG KG from passage strings."""
        log.info("LightRAG indexing %d passages...", len(passages))
        self._run(self._ainsert(passages), timeout=7200)
        log.info("LightRAG index complete.")

    def retrieve(self, query: str, top_k: int = 20) -> List[str]:
        """Return up to top_k text chunks, ranked by LightRAG hybrid retrieval.

        Returns raw chunk content strings so callers can apply passage_title()
        and intersect with gold_titles directly.
        """
        return self._run(self._aretrieve(query, top_k), timeout=120)

    # ── Index presence check ──────────────────────────────────────────────────

    def index_exists(self) -> bool:
        """Return True when the working_dir already contains a built KG."""
        wd = Path(self._rag.working_dir)
        # LightRAG writes graph_chunk_entity_relation.graphml and kv stores
        return (wd / "graph_chunk_entity_relation.graphml").exists()


def build_lightrag_retriever(
    passages: List[str],
    text_enc,
    text_dim: int,
    llm_cfg,
    working_dir: str | Path | None = None,
) -> LightRAGRetriever:
    """Build (or restore) a LightRAGRetriever from a list of passage strings.

    Parameters
    ----------
    passages     : list of passage texts ("Title: body…" format).
    text_enc     : TextEncoder / OpenAIEmbedding (same object used by MOSAIC).
    text_dim     : embedding dimension (768 for BGE-base).
    llm_cfg      : LLMConfig — used for KG entity/relation extraction.
    working_dir  : directory for LightRAG's KG artefacts.  If None a
                   temporary directory is created.  If the directory already
                   contains a built KG, indexing is skipped.
    """
    if working_dir is None:
        working_dir = Path(tempfile.mkdtemp(prefix="lightrag_"))
    else:
        working_dir = Path(working_dir)
    working_dir.mkdir(parents=True, exist_ok=True)

    retriever = LightRAGRetriever(working_dir, text_enc, text_dim, llm_cfg)

    if retriever.index_exists():
        log.info(
            "LightRAG KG already exists at %s — skipping rebuild.", working_dir
        )
    else:
        retriever.index(passages)

    return retriever
