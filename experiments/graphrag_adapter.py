"""GraphRAG adapter for MOSAIC comparison experiments.

Wires the Microsoft GraphRAG Python API to our LLM infrastructure for a
fair retrieval-coverage comparison on HotpotQA.

Architecture:
  - Indexing: build_index() via the graphrag.api with IndexingMethod.Fast
    (NLP + LLM; skips full-community summarisation for speed).
  - LLM: gpt-4.1-nano via our OpenAI-compat backend (entity/relation
    extraction + community reports).
  - Embeddings: text-embedding-3-small via OpenAI API (GraphRAG's internal
    embedding pipeline uses LiteLLM and does not support plugging in a custom
    Python encoder object).  NOTE: this differs from the BGE-base encoder used
    by PlainRAG / MOSAIC / RAPTOR / HippoRAG.  This is an inherent limitation
    of GraphRAG's architecture and is documented as a caveat in the results.
  - Retrieval: local_search() — graph-guided retrieval of text units via PPR
    over the entity KG.  context_data["sources"] (DataFrame) contains the
    retrieved text chunks.

Index artefacts (Parquet files) are cached in output_dir so rebuilding is
skipped on subsequent runs.

Usage::

    from experiments.graphrag_adapter import build_graphrag_retriever

    retriever = build_graphrag_retriever(
        passages=["Title: body...", ...],
        llm_cfg=llm_cfg,            # gpt-4.1-nano via OpenAI-compat
        embedding_api_key_env="OPENAI_API_KEY",
        embedding_base_url="https://api.openai.com/v1",
        embedding_model="text-embedding-3-small",
        output_dir="/tmp/graphrag_exp",
    )
    texts = retriever.retrieve(query, top_k=10)
    # texts: list[str] — source text units; use passage_title() for gold matching
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import List

import pandas as pd

log = logging.getLogger("graphrag_adapter")

# ── Add graphrag to path ──────────────────────────────────────────────────────
_GRAPHRAG_ROOT = Path("/root/graphrag/packages/graphrag")
if str(_GRAPHRAG_ROOT) not in sys.path:
    sys.path.insert(0, str(_GRAPHRAG_ROOT))

_COMPLETION_KEY = "default_completion_model"
_EMBEDDING_KEY = "default_embedding_model"
_COMMUNITY_LEVEL = 2  # depth-2 communities; increase for deeper summaries


# ── Config helpers ────────────────────────────────────────────────────────────

def _make_config(
    llm_model_id: str,
    llm_base_url: str,
    llm_api_key: str,
    embedding_model: str,
    embedding_base_url: str,
    embedding_api_key: str,
    output_dir: str | Path,
) -> object:
    """Build a GraphRagConfig suitable for indexing + local_search.

    Both models are wired via LiteLLM with the openai provider so any
    OpenAI-compat endpoint (including local vLLM / LM-Studio) works.

    Notes on embedding dimensions
    -----------------------------
    GraphRAG's default vector store (LanceDB) is configured with
    vector_size=3072, matching text-embedding-3-large.  We therefore use
    text-embedding-3-large here so that the vectors written during
    build_index() and queried during local_search() are consistent.
    The embedding_model argument should be "text-embedding-3-large"
    (3072 dims).  Using a 1536-dim model (text-embedding-3-small) causes
    a dimension mismatch at query time because the LanceDB schema is fixed
    to 3072 at table creation.

    We also pin vector_store.db_uri inside output_dir so each experiment
    run is self-contained and doesn't share the default
    /root/AttrHC/output/lancedb location.
    """
    from graphrag.config.models.graph_rag_config import GraphRagConfig
    from graphrag_llm.config import ModelConfig
    from graphrag_storage import StorageConfig, StorageType
    from graphrag_vectors.vector_store_config import VectorStoreConfig

    comp_model = ModelConfig(
        model_provider="openai",
        model=llm_model_id,
        api_base=llm_base_url,
        api_key=llm_api_key,
    )
    emb_model = ModelConfig(
        model_provider="openai",
        model=embedding_model,
        api_base=embedding_base_url,
        api_key=embedding_api_key,
    )

    cfg = GraphRagConfig(
        completion_models={_COMPLETION_KEY: comp_model},
        embedding_models={_EMBEDDING_KEY: emb_model},
    )
    # Pin output artefacts (Parquet) to our output_dir
    cfg.output_storage = StorageConfig(
        type=StorageType.File,
        base_dir=str(output_dir),
    )
    # Pin LanceDB vector store to output_dir so runs are self-contained.
    # vector_size=3072 matches text-embedding-3-large (GraphRAG default).
    vsc = VectorStoreConfig()
    vsc.db_uri = str(Path(output_dir) / "lancedb")
    cfg.vector_store = vsc
    return cfg


# ── Parquet loading ───────────────────────────────────────────────────────────

def _load_parquets(output_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all relevant Parquet artefacts produced by build_index."""
    names = [
        "entities", "communities", "community_reports",
        "text_units", "relationships",
    ]
    dfs: dict[str, pd.DataFrame] = {}
    for name in names:
        path = output_dir / f"{name}.parquet"
        if path.exists():
            dfs[name] = pd.read_parquet(path)
        else:
            # Some artefacts (e.g. covariates) are optional
            dfs[name] = pd.DataFrame()
    return dfs


def _index_exists(output_dir: Path) -> bool:
    """Return True when the output_dir already contains indexing artefacts."""
    return (output_dir / "entities.parquet").exists() and \
           (output_dir / "text_units.parquet").exists()


# ── GraphRAG retriever ────────────────────────────────────────────────────────

class GraphRAGRetriever:
    """Thin wrapper around GraphRAG's local_search API for gold-recall eval.

    retrieve() returns raw text unit strings so callers can apply
    passage_title() and intersect with gold_titles directly.

    Note on embedding fairness
    --------------------------
    GraphRAG uses text-embedding-3-small (configurable) rather than the
    BGE-base encoder used by other methods, because GraphRAG's LiteLLM-based
    embedding pipeline does not support plugging in a custom Python encoder.
    This is documented as a caveat in the experimental results.
    """

    def __init__(
        self,
        config,
        output_dir: Path,
    ) -> None:
        self._config = config
        self._output_dir = output_dir
        self._dfs: dict[str, pd.DataFrame] | None = None  # loaded lazily

    def _ensure_dfs(self) -> None:
        if self._dfs is None:
            log.info("Loading GraphRAG Parquet artefacts from %s", self._output_dir)
            self._dfs = _load_parquets(self._output_dir)

    async def _aretrieve(self, query: str, top_k: int) -> List[str]:
        from graphrag.api import local_search

        self._ensure_dfs()
        dfs = self._dfs
        _, context_data = await local_search(
            config=self._config,
            entities=dfs["entities"],
            communities=dfs["communities"],
            community_reports=dfs["community_reports"],
            text_units=dfs["text_units"],
            relationships=dfs["relationships"],
            covariates=None,
            community_level=_COMMUNITY_LEVEL,
            response_type="multiple paragraphs",
            query=query,
        )
        # context_data is dict[str, pd.DataFrame]; "sources" contains text units
        sources_df: pd.DataFrame = context_data.get("sources", pd.DataFrame())
        if sources_df.empty or "text" not in sources_df.columns:
            log.warning("GraphRAG returned empty sources for query: %s", query[:60])
            return []
        texts = sources_df["text"].dropna().tolist()
        return texts[:top_k]

    def retrieve(self, query: str, top_k: int = 20) -> List[str]:
        """Return up to top_k text units, ranked by GraphRAG local search.

        Returns raw text strings so callers can apply passage_title()
        and intersect with gold_titles directly.
        """
        return asyncio.run(self._aretrieve(query, top_k))


# ── Public factory ────────────────────────────────────────────────────────────

def build_graphrag_retriever(
    passages: List[str],
    llm_cfg,
    embedding_model: str = "text-embedding-3-small",
    embedding_api_key_env: str = "OPENAI_API_KEY",
    embedding_base_url: str = "https://api.openai.com/v1",
    output_dir: str | Path | None = None,
) -> "GraphRAGRetriever":
    """Build (or restore) a GraphRAGRetriever from a list of passage strings.

    Parameters
    ----------
    passages             : list of passage texts ("Title: body…" format).
    llm_cfg              : LLMConfig — used for entity/relation extraction +
                           community report generation.
    embedding_model      : OpenAI-compat embedding model for text-unit
                           embeddings (default: text-embedding-3-small).
    embedding_api_key_env: env-var name holding the embedding API key.
    embedding_base_url   : base URL for the embedding API endpoint.
    output_dir           : directory for Parquet artefacts.  If None a
                           temporary directory is created.  If the directory
                           already contains artefacts, indexing is skipped.
    """
    if output_dir is None:
        output_dir = Path(tempfile.mkdtemp(prefix="graphrag_"))
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    llm_api_key = os.environ.get(
        getattr(llm_cfg, "api_key_env", "OPENAI_API_KEY"), ""
    )
    emb_api_key = os.environ.get(embedding_api_key_env, llm_api_key)

    config = _make_config(
        llm_model_id=llm_cfg.model_id,
        llm_base_url=llm_cfg.base_url,
        llm_api_key=llm_api_key,
        embedding_model=embedding_model,
        embedding_base_url=embedding_base_url,
        embedding_api_key=emb_api_key,
        output_dir=output_dir,
    )

    retriever = GraphRAGRetriever(config=config, output_dir=output_dir)

    if _index_exists(output_dir):
        log.info(
            "GraphRAG index already exists at %s — skipping rebuild.", output_dir
        )
    else:
        log.info(
            "Building GraphRAG index (%d passages, model=%s)...",
            len(passages),
            llm_cfg.model_id,
        )
        asyncio.run(_build_index(config, passages, output_dir))

    return retriever


async def _build_index(config, passages: List[str], output_dir: Path) -> None:
    """Run build_index with input_documents supplied as a DataFrame."""
    from graphrag.api import build_index
    from graphrag.config.enums import IndexingMethod

    docs_df = pd.DataFrame({
        "id": [str(i) for i in range(len(passages))],
        "text": passages,
        "title": [f"doc_{i}" for i in range(len(passages))],
    })

    results = await build_index(
        config=config,
        method=IndexingMethod.Fast,   # NLP-assisted; cheaper than Standard
        input_documents=docs_df,
    )

    errors = [r for r in results if r.error is not None]
    if errors:
        log.warning("GraphRAG build_index had %d workflow errors:", len(errors))
        for r in errors:
            log.warning("  workflow=%s error=%s", r.workflow, r.error)

    log.info(
        "GraphRAG index built: %d workflow steps completed, artefacts in %s",
        len(results),
        output_dir,
    )
