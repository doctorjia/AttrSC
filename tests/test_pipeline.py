"""End-to-end smoke tests for ``attrsc.pipeline.AttrSCPipeline``.

Exercises the three-step pipeline on an isolated JSON-backed cache:

* First ``run(query)`` -> MISS (LLM is invoked, a fresh CacheEntry is
  inserted, the cache is persisted).
* Second ``run(query)`` -> HIT (cos = 1.0 vs the cached entry, Tier 1
  hard gate passes on identical typed sub-goals).

The LLM backend is ``HashEchoLLM`` — deterministic and zero-deps, so the
test runs offline.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile

from attrsc.llm import base
from attrsc.persistence import JSONStore
from attrsc.pipeline import AttrSCPipeline


def test_pipeline_miss_then_hit():
    tmp = tempfile.mkdtemp(prefix="attrsc_pipeline_test_")
    try:
        store = JSONStore(os.path.join(tmp, "cache.json"))
        pipeline = AttrSCPipeline(llm=base.HashEchoLLM(), cache_store=store)
        q = "What is the capital of France?"
        r1 = pipeline.run(q)
        assert r1.answer
        assert r1.answer == hashlib.sha256(q.encode()).hexdigest()  # MISS sends exactly the raw query.
        assert r1.cache_hit is False
        r2 = pipeline.run(q)
        assert r2.cache_hit is True
    finally:
        shutil.rmtree(tmp)
