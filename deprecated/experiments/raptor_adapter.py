"""RAPTOR adapter for MOSAIC comparison experiments.

Wires RAPTOR (profintegra/raptor-rag) to our TextEncoder and LLM infrastructure
so the tree is built with the same BAAI/bge-base-en-v1.5 embeddings used by
PlainRAG and MOSAIC, and LLM summarisation calls go through our LLMConfig.

Usage::

    from experiments.raptor_adapter import build_raptor_retriever

    retriever = build_raptor_retriever(
        passages=["Title: text...", ...],
        text_enc=bundle.text_enc,
        llm_cfg=llm_cfg,             # gpt-4.1-nano or any openai-compat LLM
    )
    nodes = retriever.retrieve(query, top_k=10)
    # nodes: list[Node], each has .text (str)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List

import numpy as np

# ── Add raptor-rag to path ────────────────────────────────────────────────────
_RAPTOR_ROOT = Path("/root/raptor-rag")
if str(_RAPTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(_RAPTOR_ROOT))

from raptor.EmbeddingModels import BaseEmbeddingModel
from raptor.SummarizationModels import BaseSummarizationModel
from raptor.RetrievalAugmentation import (
    RetrievalAugmentation,
    RetrievalAugmentationConfig,
)
from raptor.tree_structures import Node

log = logging.getLogger("raptor_adapter")

_EMB_KEY = "BGE"  # consistent key used in embedding_models dict and context_embedding_model


# ── Embedding adapter ─────────────────────────────────────────────────────────

class BGEEmbeddingModel(BaseEmbeddingModel):
    """Wraps our TextEncoder / OpenAIEmbedding as a RAPTOR BaseEmbeddingModel."""

    def __init__(self, text_enc) -> None:
        self._enc = text_enc

    def create_embedding(self, text: str) -> List[float]:
        emb = self._enc.encode([text])[0]
        return np.asarray(emb, dtype=np.float32).tolist()


# ── Summarisation adapter ─────────────────────────────────────────────────────

class LLMSummarizationModel(BaseSummarizationModel):
    """Wraps our LLM (any OpenAI-compat backend) as a RAPTOR summarisation model.

    Prompt preserves key facts, entities, dates, and numbers so that the
    summary nodes remain retrievable by typed phi queries.
    """

    _SYSTEM = "You are a concise summariser. Preserve all named entities, dates, numbers, and locations."
    _USER_TMPL = (
        "Write a concise summary of the following passages, "
        "keeping all key facts, named entities, dates, and numbers:\n\n{context}"
    )

    def __init__(self, llm_cfg) -> None:
        from attrhc.llm.base import build_llm
        self._llm = build_llm(llm_cfg)

    def summarize(self, context: str, max_tokens: int = 150) -> str:
        # max_tokens is RAPTOR's requested output budget (in tokens).
        # We embed it in the prompt since our LLM API has no per-call token limit.
        prompt = (
            self._USER_TMPL.format(context=context[:8000])
            + f"\n\nLimit your summary to approximately {max_tokens} tokens."
        )
        try:
            resp = self._llm.generate(prompt, system=self._SYSTEM)
            return resp.text.strip()
        except Exception as exc:
            log.warning("summarize failed (%s); falling back to truncation", exc)
            words = context.split()
            return " ".join(words[: max_tokens * 3 // 4])


# ── Tree builder + retriever wrapper ─────────────────────────────────────────

class RaptorRetriever:
    """Thin wrapper around RAPTOR's TreeRetriever for gold-recall evaluation.

    retrieve() returns Node objects (not strings) so callers can match
    node.text against gold passage titles.
    """

    def __init__(self, ra: RetrievalAugmentation) -> None:
        self._ra = ra

    def retrieve(self, query: str, top_k: int = 20) -> List[Node]:
        """Return up to top_k Node objects, ranked by cosine similarity.

        Uses collapse_tree=True: searches ALL nodes (leaves + all summary
        levels) simultaneously.  This maximises recall, which is the metric
        we care about in exp_raptor_comparison.

        max_tokens is set very high so it never truncates — top_k is the
        only effective limit.  (max_tokens exists for generation use-cases;
        we only care about the node count here.)
        """
        selected_nodes, _ = self._ra.retriever.retrieve_information_collapse_tree(
            query=query,
            top_k=top_k,
            max_tokens=top_k * 512,   # far above any realistic node size
        )
        return selected_nodes[:top_k]

    # ── Tree persistence ──────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Pickle the RAPTOR tree to disk for checkpoint/resume."""
        import pickle
        with open(path, "wb") as f:
            pickle.dump(self._ra.tree, f)
        log.info("RAPTOR tree saved to %s", path)

    @classmethod
    def load(cls, path: str | Path, text_enc) -> "RaptorRetriever":
        """Restore a RaptorRetriever from a pickled tree file."""
        import pickle
        from raptor.RetrievalAugmentation import RetrievalAugmentation, RetrievalAugmentationConfig
        from raptor.tree_retriever import TreeRetriever, TreeRetrieverConfig

        with open(path, "rb") as f:
            tree = pickle.load(f)

        emb_model = BGEEmbeddingModel(text_enc)
        retriever_cfg = TreeRetrieverConfig(
            top_k=20,
            embedding_model=emb_model,
            context_embedding_model=_EMB_KEY,
        )
        tree_retriever = TreeRetriever(retriever_cfg, tree)

        # Attach to a bare RA shell (tree_builder not needed after load)
        ra = RetrievalAugmentation.__new__(RetrievalAugmentation)
        ra.tree = tree
        ra.retriever = tree_retriever
        log.info("RAPTOR tree loaded from %s (%d nodes, %d layers)",
                 path, len(tree.all_nodes), tree.num_layers)
        return cls(ra)


def build_raptor_retriever(
    passages: List[str],
    text_enc,
    llm_cfg,
    num_layers: int = 5,
    max_chunk_tokens: int = 100,
    summarization_length: int = 100,
) -> RaptorRetriever:
    """Build a RAPTOR tree from a list of passage strings and return a retriever.

    Parameters
    ----------
    passages          : list of passage texts (typically "Title: body…" format).
    text_enc          : TextEncoder or OpenAIEmbedding (same object used by MOSAIC).
    llm_cfg           : LLMConfig for summarisation calls.
    num_layers        : maximum tree depth. RAPTOR stops early when the number
                        of nodes at a layer ≤ reduction_dimension + 1 (default 11).
                        reduction_dimension is fixed at RAPTOR's default (10) because
                        RetrievalAugmentationConfig does not expose it via tb_* params.
    max_chunk_tokens  : leaf chunk size in tiktoken cl100k tokens.
    summarization_length: target summary length in tokens (passed to LLM as a hint).

    Note on passage boundaries
    --------------------------
    RAPTOR receives a single concatenated string and splits it with a pure
    token-based chunker that ignores \\n\\n delimiters.  ~1 in 3 leaf chunks
    will span two passage boundaries.  This slightly reduces leaf-level title
    matches for RAPTOR but is an inherent limitation of its single-string API.
    The substring fallback in raptor_gold_recall partially compensates.
    """
    emb_model = BGEEmbeddingModel(text_enc)
    sum_model = LLMSummarizationModel(llm_cfg)

    # Concatenate passages with a clear delimiter so the chunker rarely
    # crosses passage boundaries (each passage ~286 tokens >> 100-token chunks).
    corpus = "\n\n".join(passages)

    log.info(
        "Building RAPTOR tree: %d passages, %d chars total",
        len(passages),
        len(corpus),
    )

    cfg = RetrievalAugmentationConfig(
        # Tree builder
        tb_max_tokens=max_chunk_tokens,
        tb_num_layers=num_layers,
        tb_summarization_length=summarization_length,
        tb_summarization_model=sum_model,
        tb_embedding_models={_EMB_KEY: emb_model},
        tb_cluster_embedding_model=_EMB_KEY,
        # Tree retriever
        tr_top_k=20,
        tr_embedding_model=emb_model,
        tr_context_embedding_model=_EMB_KEY,
    )

    ra = RetrievalAugmentation(config=cfg)
    ra.add_documents(corpus)

    log.info(
        "RAPTOR tree built: %d total nodes, %d layers",
        len(ra.tree.all_nodes),
        ra.tree.num_layers,
    )
    return RaptorRetriever(ra)
