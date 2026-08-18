"""AttrSC — attribute-aware semantic caching for LLM systems (no RAG).

This package is the standalone, RAG-independent entry point. It exposes
the three-step pipeline:

    1. Decompose the query into typed sub-goals.
    2. Two-tier cache lookup (Tier 1 hard gate + Tier 2 closed-form tau).
    3. Answer shaping — on HIT, return the cached answer verbatim;
       on MISS, call the caller-supplied LLM with the raw query.

The package is intentionally decoupled from any retrieval /
content-database layer: no vector index, no document store, no FAISS.
Persistence is JSON (default) or SQLite — never pickle.

See ``docs/superpowers/specs/2026-08-18-attrsc-no-rag-refactor-design.md``
for the canonical design document.
"""

from __future__ import annotations

__version__ = "0.2.0"

# ---------------------------------------------------------------------- #
# Persistence (always available — stdlib + pydantic only)
# ---------------------------------------------------------------------- #
from .persistence import (
    EntryRecord,
    JSONStore,
    SQLiteStore,
)

# ---------------------------------------------------------------------- #
# SubGoal / SubGoalPattern
# ---------------------------------------------------------------------- #
from .typing import SubGoal, SubGoalPattern

# ---------------------------------------------------------------------- #
# Decompose
# ---------------------------------------------------------------------- #
from .decompose import (
    AttrType,
    Decomposition,
    Decomposer,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    Op,
    RawSubGoal,
    RuleBasedDecomposer,
    SemanticSubGoal,
    SubGoal as _SubGoal,
    TimeSubGoal,
)

# ---------------------------------------------------------------------- #
# LLM backends (optional — base + HashEchoLLM + MockLLM only require
# stdlib. The optional backends (qwen_local / openai_compat / ollama /
# minimax) are imported lazily inside attrsc.llm.base.)
# ---------------------------------------------------------------------- #
try:
    from .llm import HashEchoLLM, LLMBackend, LLMResponse, MockLLM, build_llm
except Exception:  # pragma: no cover - llm subpackage may not be wired up yet
    HashEchoLLM = None  # type: ignore[assignment]
    LLMBackend = None  # type: ignore[assignment]
    LLMResponse = None  # type: ignore[assignment]
    MockLLM = None  # type: ignore[assignment]
    build_llm = None  # type: ignore[assignment]

# ---------------------------------------------------------------------- #
# Cache (lazy — attrsc.cache is wired up in wg-attrsc-core)
# ---------------------------------------------------------------------- #
try:
    from .cache import AttrSC, CacheEntry
except Exception:  # pragma: no cover - cache subpackage may not be wired up yet
    AttrSC = None  # type: ignore[assignment]
    CacheEntry = None  # type: ignore[assignment]

# ---------------------------------------------------------------------- #
# Pipeline (lazy — attrsc.pipeline is wired up in wg-attrsc-api)
# ---------------------------------------------------------------------- #
try:
    from .pipeline import AttrSCPipeline, PipelineResult
except Exception:  # pragma: no cover - pipeline may not be wired up yet
    AttrSCPipeline = None  # type: ignore[assignment]
    PipelineResult = None  # type: ignore[assignment]


def __getattr__(name: str):
    """Module-level ``__getattr__`` for lazy access to symbols whose
    subpackages may not be wired up in this phase.

    Importing :mod:`attrsc` always succeeds; missing submodules are
    tolerated so incremental development works. Asking for a name that
    doesn't exist anywhere raises ``AttributeError`` as usual.
    """
    # Surface the lazy attributes as module-level globals.
    if name in {"AttrSCPipeline", "PipelineResult"}:
        if AttrSCPipeline is None or PipelineResult is None:
            raise AttributeError(
                f"attrsc.{name} is not available yet — attrsc.pipeline is "
                "wired up in a later phase (wg-attrsc-api)."
            )
        return globals()[name]
    if name in {"AttrSC", "CacheEntry"}:
        if AttrSC is None or CacheEntry is None:
            raise AttributeError(
                f"attrsc.{name} is not available yet — attrsc.cache is "
                "wired up in a later phase (wg-attrsc-core)."
            )
        return globals()[name]
    if name in {"HashEchoLLM", "LLMBackend", "LLMResponse", "MockLLM", "build_llm"}:
        if globals().get(name) is None:
            raise AttributeError(
                f"attrsc.{name} is not available yet — attrsc.llm is "
                "wired up in a later phase (wg-attrsc-core)."
            )
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # version
    "__version__",
    # decompose
    "AttrType",
    "Op",
    "SubGoal",
    "EntitySubGoal",
    "TimeSubGoal",
    "NumericSubGoal",
    "GeoSubGoal",
    "RawSubGoal",
    "SemanticSubGoal",
    "Decomposition",
    "Decomposer",
    "RuleBasedDecomposer",
    # typing
    "SubGoalPattern",
    # cache (lazy)
    "AttrSC",
    "CacheEntry",
    # llm (lazy)
    "LLMBackend",
    "LLMResponse",
    "HashEchoLLM",
    "MockLLM",
    "build_llm",
    # persistence
    "JSONStore",
    "SQLiteStore",
    "EntryRecord",
    # pipeline (lazy)
    "AttrSCPipeline",
    "PipelineResult",
]


# `SubGoal` was imported via .decompose but also lives in .typing. Keep
# a single canonical binding pointing at the decompose schema class
# (which is what users expect to construct / isinstance-check against).
# The .typing re-export is the same object, so this is purely cosmetic.
del _SubGoal