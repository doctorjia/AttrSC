"""Build synthetic large AttrSC cache states for SCALE1.

This is a scale-stress artifact, not a QA-quality dataset.  It converts
ContentDB documents into synthetic cache entries so lookup latency, memory, and
eviction behavior can be measured at 1e3/1e4/1e5 cache-entry scale.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time

from attrhc.cache import AttrSC
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.retrieval import ContentDB
from experiments.exp_msmarco_balanced import _build_attrhc_entry

log = logging.getLogger("build_vldb_scale_state")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Build synthetic VLDB scale cache state")
    p.add_argument("--db-cache", default="cache/crag_repeat_v2/content_db.pkl")
    p.add_argument("--target-entries", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--snippet-chars", type=int, default=320)
    p.add_argument("--unique-suffix", action="store_true",
                   help="Append an id suffix to the synthetic query text")
    p.add_argument("--progress-every", type=int, default=1000)
    args = p.parse_args()

    t0 = time.time()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    db = ContentDB.load(args.db_cache)
    docs = list(db._docs.values())
    if not docs:
        raise SystemExit(f"No docs found in {args.db_cache}")

    encoder = TextEncoder(model_name=args.text_model, batch_size=args.batch_size, normalize=True)
    decomposer = RuleBasedDecomposer()
    cache = AttrSC(max_capacity=args.target_entries)

    n = 0
    cycle = 0
    batch: list[tuple[str, str, str]] = []

    def flush_batch() -> None:
        nonlocal n, batch
        if not batch:
            return
        queries = [q for q, _, _ in batch]
        decomps = [decomposer(q) for q in queries]
        q_embs = encoder.encode(queries)
        for (query, answer, doc_id), decomp, q_emb in zip(batch, decomps, q_embs):
            try:
                entry = _build_attrhc_entry(
                    query,
                    answer,
                    q_emb,
                    decomp,
                    encoder,
                    confidence=0.75,
                )
                entry.priority = "synthetic_scale"
                cache.insert(entry)
                n += 1
            except Exception as exc:
                log.warning("failed doc_id=%s: %s", doc_id, exc)
            if n and n % args.progress_every == 0:
                log.info("inserted %d/%d entries", n, args.target_entries)
        batch = []

    while n < args.target_entries:
        before_cycle = n
        for doc in docs:
            if n + len(batch) >= args.target_entries:
                break
            snippet = " ".join((doc.text or "").split())[:args.snippet_chars]
            if not snippet:
                continue
            query = snippet
            if args.unique_suffix:
                query = f"{query} [scale_id={cycle}:{doc.doc_id}:{n + len(batch)}]"
            answer = snippet[:220]
            batch.append((query, answer, str(doc.doc_id)))
            if len(batch) >= args.batch_size:
                flush_batch()
        cycle += 1
        flush_batch()
        if n == before_cycle:
            raise RuntimeError("No usable document snippets were inserted during a full pass")

    cache.save_state(out_path)
    meta = {
        "db_cache": args.db_cache,
        "target_entries": args.target_entries,
        "actual_entries": len(cache.entries),
        "text_model": args.text_model,
        "batch_size": args.batch_size,
        "snippet_chars": args.snippet_chars,
        "unique_suffix": args.unique_suffix,
        "source_docs": len(docs),
        "cycles": cycle,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    out_path.with_suffix(out_path.suffix + ".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False)
    )
    log.info("Saved synthetic scale state: %s entries=%d", out_path, len(cache.entries))


if __name__ == "__main__":
    main()
