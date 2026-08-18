"""Tests for offline synthetic QA generation.

The legacy ``attrhc.offline.synthetic_qa`` module and the
``attrhc.retrieval.content_db`` ContentDB / Document abstractions were
removed in the no-RAG refactor — see
``docs/superpowers/specs/2026-08-18-attrsc-no-rag-refactor-design.md``.
Synthetic QA generation is not part of the attrsc surface; warmup is
performed by ``attrsc.pipeline.AttrSCPipeline.warmup`` from
``(query, answer)`` pairs.

This file is skipped entirely on the active surface. The historical test
body was removed because it depended on modules that no longer exist in
the active code surface (the legacy packages were moved to
``deprecated/``). A historical copy of the body is preserved under
``deprecated/tests/`` if re-introduction is needed.
"""
import pytest

pytestmark = pytest.mark.skip(
    reason=(
        "legacy synthetic_qa + ContentDB removed in the no-RAG refactor; "
        "warmup now lives in attrsc.pipeline.AttrSCPipeline.warmup()."
    ),
)