"""Answer shaping helpers for the AttrSC pipeline (no RAG).

The cache hit path returns the cached answer verbatim (no rewriting, no
LLM re-summarization, no citation injection).  Future versions may
template ``entry.answer`` against the query when ``entry.answer_format``
is set, but this stub is intentionally dead-simple.
"""
from __future__ import annotations

from .cache.entry import CacheEntry


def compose_answer(entry: CacheEntry, query: str) -> str:
    """On a cache hit, return the cached answer verbatim.

    Parameters
    ----------
    entry:
        The chosen ``CacheEntry`` returned by the cache lookup.
    query:
        The original user query (reserved for future templating hooks;
        not used in the current implementation).

    Returns
    -------
    ``entry.answer`` byte-equal to what was stored.
    """
    return entry.answer