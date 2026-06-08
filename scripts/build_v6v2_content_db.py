"""Stage 1: Build ContentDB from warmup qid contexts (200 passages).

For each warmup qid, fetch the longest context passage, encode with BGE,
add to ContentDB, and decompose attrs into doc.meta["attrs"] (4-typed-attr
schema aligned with warmup_attrs.jsonl from Stage 0).

Output: cache/crag_balanced_v2/content_db.pkl
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, '/root/AttrHC')
from data_pipeline.load_crag import load_crag
from attrhc.retrieval.content_db import ContentDB
from scripts.attr_verify import extract_attrs_from_query

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Stage 1: build ContentDB")
    p.add_argument("--warmup", default="cache/crag_balanced/warmup_200.jsonl",
                   help="JSONL of warmup qids (must have qid field)")
    p.add_argument("--crag-bz2",
                   default="datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2",
                   help="CRAG source bz2 for fetching contexts")
    p.add_argument("--out", default="cache/crag_balanced_v2/content_db.pkl")
    p.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    # Load warmup qids (set for fast lookup)
    warmup_qids: set[str] = set()
    with open(args.warmup) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            warmup_qids.add(d["qid"])
            if args.limit is not None and len(warmup_qids) >= args.limit:
                break
    log.info("Loaded %d warmup qids", len(warmup_qids))

    # Fetch contexts from CRAG
    qid_to_passage: dict[str, str] = {}
    for ex in load_crag(path=args.crag_bz2):
        if ex.qid in warmup_qids and ex.contexts:
            # Take the longest context passage
            qid_to_passage[ex.qid] = max(ex.contexts, key=len)
        if len(qid_to_passage) >= len(warmup_qids):
            break
    log.info("Got %d passages from CRAG (out of %d warmup)",
             len(qid_to_passage), len(warmup_qids))

    # Encode with BGE
    log.info("Loading BGE model: %s", args.model)
    enc = SentenceTransformer(args.model)
    qids = list(qid_to_passage.keys())
    texts = [qid_to_passage[q] for q in qids]
    embs = enc.encode(texts, show_progress_bar=True, batch_size=16)
    embs = np.asarray(embs, dtype=np.float32)
    log.info("Encoded %d passages (dim=%d)", len(embs), embs.shape[1])

    # Build ContentDB
    db = ContentDB(dim=embs.shape[1])
    for qid, text, emb in zip(qids, texts, embs):
        bag = extract_attrs_from_query(text[:2000])  # truncate to avoid spaCy bloat
        doc_id = f"warmup_doc_{qid[:8]}"
        db.add(
            doc_id=doc_id,
            text=text,
            embedding=emb,
            meta={"src_qid": qid, "attrs": {
                "entity": bag.entity,
                "time": bag.time,
                "numeric": bag.numeric,
                "geo": bag.geo,
            }},
        )
    log.info("ContentDB has %d docs", len(db))

    # Save
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    db.save(str(out_path))
    log.info("Saved ContentDB → %s", out_path)


if __name__ == "__main__":
    sys.exit(main())
