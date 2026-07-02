"""Toy example: AttrSC static (cosine threshold) two-tier lookup.

Demonstrates the production two-tier cache API end-to-end on a tiny
5-question demo dataset (1 question per CRAG domain).

Pipeline (no LLM required, no network calls):
  1. Load demo warmup questions (5 qids from CRAG Repeat v2)
  2. Build a `RuleBasedDecomposer` + `BAAI/bge-base-en-v1.5` encoder
  3. Insert the 5 warmup entries into an `AttrSC` cache
  4. Run a paraphrase → expect HIT (correct answer)
  5. Run a hard-negative (different entity) → expect MISS

Run:
    python examples/toy_attrsc_static.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from attrhc.cache import AttrSC, AttrPayload, CacheEntry
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.decompose.schema import (
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    TimeSubGoal,
)
from attrhc.encoders.text_encoder import TextEncoder


DATA = ROOT / "examples" / "data"


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def build_entry(
    query: str,
    answer: str,
    emb: np.ndarray,
    decomposer: RuleBasedDecomposer,
    encoder: TextEncoder,
    priority: str = "original",
) -> CacheEntry:
    """Decompose → encode → assemble a CacheEntry (mirrors `_build_attrhc_entry`)."""
    dec = decomposer(query)
    entry = CacheEntry(
        query=query,
        answer=answer,
        query_embedding=emb,
        priority=priority,
    )
    for g in dec.sub_goals:
        if isinstance(g, EntitySubGoal):
            txt = str(g.value or "")
            if txt:
                entry.add_attribute(
                    g.type,
                    AttrPayload(
                        value=g.value,
                        embedding=encoder.encode([txt])[0],
                        raw_text=txt,
                    ),
                )
        elif isinstance(g, GeoSubGoal):
            name = g.name or ""
            if name:
                entry.add_attribute(
                    g.type,
                    AttrPayload(value=name, embedding=encoder.encode([name])[0], raw_text=name),
                )
        elif isinstance(g, NumericSubGoal):
            entry.add_attribute(
                g.type,
                AttrPayload(value=g.value, embedding=np.zeros(1, dtype=np.float32), raw_text=str(g.value)),
            )
        elif isinstance(g, TimeSubGoal):
            entry.add_attribute(
                g.type,
                AttrPayload(value=(g.start, g.end), embedding=np.zeros(1, dtype=np.float32), raw_text=f"{g.start}..{g.end}"),
            )
    return entry


def main() -> None:
    print("=" * 72)
    print("AttrSC v5 — static (cosine threshold) two-tier toy example")
    print("=" * 72)
    print()

    # ── 1. Data + encoders ─────────────────────────────────────────────
    warmup = load_jsonl(DATA / "demo_warmup.jsonl")
    paras = load_jsonl(DATA / "demo_test_paraphrase.jsonl")
    hn = load_jsonl(DATA / "demo_test_hn.jsonl")
    print(f"Loaded demo data: {len(warmup)} warmup, "
          f"{len(paras)} test_paraphrase, {len(hn)} test_hn")

    print("Loading BAAI/bge-base-en-v1.5 encoder (first call downloads the model)...")
    encoder = TextEncoder(model_name="BAAI/bge-base-en-v1.5")
    print(f"  encoder dim: {encoder.dim}")
    decomposer = RuleBasedDecomposer()

    # ── 2. Build cache ─────────────────────────────────────────────────
    cache = AttrSC(max_capacity=128, sim_threshold=0.85)
    print(f"\nInserting {len(warmup)} warmup entries into AttrSC...")
    warmup_embs = encoder.encode([w["question"] for w in warmup])
    for w, emb in zip(warmup, warmup_embs):
        entry = build_entry(w["question"], w["answers"][0], emb, decomposer, encoder)
        cache.insert(entry)
    print(f"  cache size: {len(cache.entries)}")

    # ── 3. Lookup: paraphrase → expect HIT ─────────────────────────────
    print("\n[Case A] Paraphrase — should HIT (same entity, same time, same answer)")
    p = paras[0]
    p_emb = encoder.encode([p["q"]])[0]
    p_dec = decomposer(p["q"])
    result = cache.lookup_two_tier(
        sub_goals=p_dec.sub_goals,
        query_emb=p_emb,
        cosine_threshold=0.85,
    )
    hit = result.state.value == "all"
    hit_str = "HIT  ✓" if hit else "MISS ✗"
    best_score = max(
        (result.debug.get("best_cos", 0.0), result.debug.get("best_score", 0.0)),
        default=0.0,
    )
    print(f"  query : {p['q']}")
    print(f"  lookup: {hit_str}  state={result.state.value}  debug={result.debug}")
    if hit and result.chosen_entries:
        print(f"  cached answer: {result.chosen_entries[0].answer[:80]}")

    # ── 4. Lookup: hard-negative → expect MISS ─────────────────────────
    print("\n[Case B] Hard negative — should MISS (different entity)")
    n = hn[0]
    n_emb = encoder.encode([n["q"]])[0]
    n_dec = decomposer(n["q"])
    result = cache.lookup_two_tier(
        sub_goals=n_dec.sub_goals,
        query_emb=n_emb,
        cosine_threshold=0.85,
    )
    miss = result.state.value == "none"
    miss_str = "MISS ✓" if miss else f"PARTIAL/HIT ✗ (state={result.state.value})"
    print(f"  query : {n['q']}")
    print(f"  lookup: {miss_str}  state={result.state.value}  debug={result.debug}")

    # ── 5. Save / reload state ─────────────────────────────────────────
    out = ROOT / "examples" / "data" / "toy_static_state.pkl"
    cache.save_state(out)
    print(f"\nSaved AttrSC state to {out.relative_to(ROOT)} "
          f"({out.stat().st_size / 1024:.1f} KB)")
    reloaded = AttrSC.load_state(out)
    print(f"Reloaded cache size: {len(reloaded.entries)} (sanity check)")

    print("\n✓ toy_attrsc_static.py done.")


if __name__ == "__main__":
    main()