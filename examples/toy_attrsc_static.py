"""Toy example: AttrSC static (cosine threshold) two-tier lookup.

Demonstrates the production three-step pipeline on a tiny inline sample
dataset. No retrieval, no document store, no network calls: the LLM is
``HashEchoLLM`` (deterministic, zero-deps).

Pipeline:
  1. Build ``AttrSCPipeline`` with the default ``RuleBasedDecomposer`` +
     ``JSONStore`` + ``HashEchoLLM``.
  2. Run a query -> MISS (LLM is invoked, answer derived from prompt hash).
  3. Re-run the SAME query -> HIT (cos = 1.0 vs the cached entry).
  4. Run a paraphrased query -> HIT (same entity bucket, same time bucket).
  5. Run a hard-negative (different entity) -> MISS (Tier 1 gate rejects).

Run:
    python examples/toy_attrsc_static.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from attrsc.llm.base import HashEchoLLM
from attrsc.persistence import JSONStore
from attrsc.pipeline import AttrSCPipeline


# Inline sample data — five domains, one (query, answer) pair per domain.
# Each domain also has one paraphrase (expected HIT) and one hard-negative
# (different entity -> expected MISS).
WARMUP: list[dict] = [
    {
        "qid": "movie-001",
        "q": "Who directed The Matrix?",
        "a": "The Wachowskis",
        "para": "Who was the director of The Matrix?",
        "hn": "Who directed Inception?",
    },
    {
        "qid": "finance-001",
        "q": "What year was Apple founded?",
        "a": "1976",
        "para": "When was Apple incorporated?",
        "hn": "What year was Microsoft founded?",
    },
    {
        "qid": "music-001",
        "q": "Who sang Shake It Off?",
        "a": "Taylor Swift",
        "para": "Which artist released Shake It Off?",
        "hn": "Who sang Bad Blood?",
    },
    {
        "qid": "sports-001",
        "q": "How many Super Bowls has Tom Brady won?",
        "a": "7",
        "para": "Tom Brady Super Bowl wins total",
        "hn": "How many Super Bowls has Peyton Manning won?",
    },
    {
        "qid": "open-001",
        "q": "What is the capital of France?",
        "a": "Paris",
        "para": "Which city is France's capital?",
        "hn": "What is the capital of Germany?",
    },
]


def _seed_warmup(pipeline: AttrSCPipeline) -> None:
    """Pre-populate the cache with the inline warmup (query, answer) pairs.

    For each warmup row we run the pipeline once with the seed answer
    injected via the LLM by overriding the answer post-hoc on the
    inserted entry. This keeps the demo self-contained: no external data
    files, no vector index, no network calls.
    """
    for w in WARMUP:
        result = pipeline.run(w["q"])
        # The first run is always a MISS (cache empty); overwrite the
        # inserted entry's answer with the warmup's known-good answer so
        # subsequent lookups HIT with the right text.
        for entry in pipeline.cache.entries.values():
            if entry.query == w["q"]:
                entry.answer = w["a"]
                break
    # Persist the seeded cache.
    pipeline.cache_store.save(
        [pipeline._entry_to_record(e) for e in pipeline.cache.entries.values()]
    )


def main() -> None:
    print("=" * 72)
    print("AttrSC v5 — static (cosine threshold) two-tier toy example")
    print("=" * 72)
    print()

    tmp = Path(tempfile.mkdtemp(prefix="attrsc_toy_static_"))
    store = JSONStore(tmp / "cache.json")
    pipeline = AttrSCPipeline(llm=HashEchoLLM(), cache_store=store)

    # ── 2. Warm up the cache with the inline sample ──────────────────────
    print(f"Seeding {len(WARMUP)} warmup entries into AttrSC...")
    _seed_warmup(pipeline)
    print(f"  cache size: {len(pipeline.cache.entries)}")

    # ── 3. Lookup: paraphrase → expect HIT ─────────────────────────────
    print("\n[Case A] Paraphrase — should HIT (same entity, same bucket)")
    p = WARMUP[0]
    result = pipeline.run(p["para"])
    print(f"  query   : {p['para']}")
    print(f"  hit     : {result.cache_hit}")
    print(f"  answer  : {result.answer[:80]}")

    # ── 4. Lookup: hard-negative → expect MISS ─────────────────────────
    print("\n[Case B] Hard negative — should MISS (different entity)")
    n = WARMUP[0]
    result = pipeline.run(n["hn"])
    print(f"  query   : {n['hn']}")
    print(f"  hit     : {result.cache_hit}  (MISS = different entity)")
    print(f"  answer  : {result.answer[:80]}")

    # ── 5. Save / reload state ─────────────────────────────────────────
    cache_path = tmp / "cache.json"
    print("\nCache persisted at:")
    print(f"  {cache_path} ({cache_path.stat().st_size / 1024:.1f} KB)")

    print("\n✓ toy_attrsc_static.py done.")


if __name__ == "__main__":
    main()