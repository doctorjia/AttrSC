"""Self-query retriever baseline (EXP-N2).

LangChain-style SelfQueryRetriever: an LLM translates the natural-language
query into a structured filter (entity=, geo=, time=), then dense retrieval
is constrained by that filter.

We implement this without langchain.chains.query_constructor (which has heavy
LLM dependencies) — instead we reuse our existing RuleBasedDecomposer to
extract sub_goals, then a filter is built from the sub_goals and applied
post-hoc to dense top-K.

This is the "obvious" baseline reviewers expect: "did you try an LLM
structured filter?" The answer is yes, but we use the LLM-extracted
sub_goals + a rule-based filter (since our LLM Decomposer already does
sub-goal extraction in 1 LLM call, vs SelfQueryRetriever's pattern of
requiring a second structured-query LLM call).

Comparison target: how much does AttrHC's hard-gate design outperform
"LLM-extract-subgoals + filter" pipelines that have the SAME information?
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from attrhc.decompose.rule_based import RuleBasedDecomposer

from .metadata_postfilter import MetadataPostfilterRetriever

if TYPE_CHECKING:
    from attrhc.llm.base import LLMBackend
    from attrhc.retrieval.content_db import ContentDB

log = logging.getLogger(__name__)


class SelfQueryRetriever:
    """LLM-extracts-subgoals + dense top-K + metadata filter.

    This is the LangChain SelfQueryRetriever pattern, simplified: we use
    the existing RuleBasedDecomposer (spaCy NER + regex) instead of an
    extra LLM call to construct the structured query.  Then we apply
    a metadata filter to the dense top-K.
    """

    def __init__(
        self,
        db: "ContentDB",
        encoder,
        decomposer: RuleBasedDecomposer | None = None,
        top_k: int = 8,
        prefilter_k: int = 40,
    ):
        self.db = db
        self.encoder = encoder
        self.decomposer = decomposer or RuleBasedDecomposer()
        self.top_k = top_k
        # Reuse the post-filter retriever's logic for the filter+fallback step
        self._filter = MetadataPostfilterRetriever(
            db=db, encoder=encoder, top_k=top_k, prefilter_k=prefilter_k
        )

    def retrieve(self, query: str, sub_goals: list | None = None, top_k: int | None = None):
        top_k = top_k or self.top_k
        # If sub_goals is provided (called via runner), use them
        if sub_goals is not None:
            return self._filter.retrieve(query, list(sub_goals), top_k=top_k)
        # Otherwise decompose and call self-filter
        decomp = self.decomposer(query)
        sub_goals = list(decomp.sub_goals)
        if not sub_goals:
            q_emb = self._embed(query)
            return self.db.search(q_emb, top_k=top_k)
        return self._filter.retrieve(query, sub_goals, top_k=top_k)

    def _embed(self, query: str) -> np.ndarray:
        if hasattr(self.encoder, "encode"):
            emb = self.encoder.encode([query])[0]
        else:
            emb = self.encoder.encode(query)
        return np.asarray(emb, dtype=np.float32)
