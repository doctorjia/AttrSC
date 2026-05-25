"""HippoRAG v2 adapter for MOSAIC comparison experiments.

Wires HippoRAG v2 (GSH-AI/HippoRAG) to our LLM/encoder infrastructure so the
graph is built with BAAI/bge-base-en-v1.5 embeddings (same as MOSAIC) and
OpenIE calls go through our LLMConfig.

Usage::

    from experiments.hipporag_adapter import build_hipporag_retriever

    retriever = build_hipporag_retriever(
        passages=["Title: body...", ...],
        llm_cfg=llm_cfg,          # gpt-4.1-nano via OpenAI-compat
        embedding_model_name="BAAI/bge-base-en-v1.5",
        save_dir="/tmp/hipporag_exp",
    )
    docs = retriever.retrieve(query, top_k=10)
    # docs: list[str] — full passage texts; use passage_title() for gold matching
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List

log = logging.getLogger("hipporag_adapter")

# ── Add HippoRAG to path ──────────────────────────────────────────────────────
_HIPPORAG_ROOT = Path("/root/HippoRAG/src")
if str(_HIPPORAG_ROOT) not in sys.path:
    sys.path.insert(0, str(_HIPPORAG_ROOT))


class HippoRAGRetriever:
    """Thin wrapper around HippoRAG for gold-recall evaluation.

    retrieve() returns raw passage texts so callers can match against gold
    titles using passage_title() (the same helper used by PlainRAG / MOSAIC).
    """

    def __init__(
        self,
        save_dir: str | Path,
        llm_name: str,
        llm_base_url: str,
        embedding_model_name: str = "BAAI/bge-base-en-v1.5",
    ) -> None:
        from hipporag import HippoRAG
        from hipporag.utils.config_utils import BaseConfig

        cfg = BaseConfig()
        cfg.llm_name = llm_name
        cfg.llm_base_url = llm_base_url
        cfg.embedding_model_name = embedding_model_name
        cfg.embedding_base_url = None  # local HuggingFace load
        cfg.openie_mode = "online"     # use LLM for OpenIE extraction

        self._hippo = HippoRAG(save_dir=str(save_dir), global_config=cfg)

    def index(self, passages: List[str]) -> None:
        """Build the HippoRAG KG index from passage strings."""
        log.info("HippoRAG indexing %d passages...", len(passages))
        self._hippo.index(passages)
        log.info("HippoRAG index complete.")

    def retrieve(self, query: str, top_k: int = 20) -> List[str]:
        """Return up to top_k passage texts, ranked by PPR score.

        Returns the raw text strings from QuerySolution.docs so callers can
        apply passage_title() and intersect with gold_titles directly.
        """
        results = self._hippo.retrieve([query], num_to_retrieve=top_k)
        # results is List[QuerySolution]; results[0].docs is List[str]
        return results[0].docs if results else []

    # ── Index persistence ─────────────────────────────────────────────────────

    @property
    def save_dir(self) -> Path:
        return Path(self._hippo.global_config.save_dir)

    def index_exists(self) -> bool:
        """Return True when the save_dir already contains a built index.

        HippoRAG stores the KG in a subdirectory named
        {llm_label}_{embedding_label}/ under save_dir.  The KG itself is
        graph.pickle.  We also check for the OpenIE results JSON file which
        is written to save_dir directly as an early-exit signal.
        """
        wd = Path(self._hippo.working_dir)
        return (wd / "graph.pickle").exists()


def build_hipporag_retriever(
    passages: List[str],
    llm_cfg,
    embedding_model_name: str = "BAAI/bge-base-en-v1.5",
    save_dir: str | Path | None = None,
) -> HippoRAGRetriever:
    """Build (or restore) a HippoRAGRetriever from a list of passage strings.

    Parameters
    ----------
    passages          : list of passage texts ("Title: body…" format).
    llm_cfg           : LLMConfig — used for OpenIE entity extraction.
    embedding_model_name : HuggingFace embedding model for KG node embeddings.
    save_dir          : directory for HippoRAG's KG artefacts.  If None a
                        temporary directory is created.  If the directory
                        already contains a built index, indexing is skipped.
    """
    import tempfile

    if save_dir is None:
        save_dir = Path(tempfile.mkdtemp(prefix="hipporag_"))
    else:
        save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    retriever = HippoRAGRetriever(
        save_dir=save_dir,
        llm_name=llm_cfg.model_id,
        llm_base_url=llm_cfg.base_url,
        embedding_model_name=embedding_model_name,
    )

    if retriever.index_exists():
        log.info("HippoRAG index already exists at %s — skipping rebuild.", save_dir)
    else:
        retriever.index(passages)

    return retriever
