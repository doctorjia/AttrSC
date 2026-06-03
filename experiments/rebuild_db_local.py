"""Rebuild ContentDB from existing pkl using local 768-dim BGE encoder.

Loads document texts from the OpenAI-embedded pkl, re-embeds and re-enriches
with the local BGE encoder, saves to a new pkl for use with --encoder-type local.

Usage:
    python -m experiments.rebuild_db_local \
        --src cache/msmarco_enriched.pkl \
        --dst cache/msmarco_enriched_local.pkl
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("rebuild_db_local")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="cache/msmarco_enriched.pkl")
    p.add_argument("--dst", default="cache/msmarco_enriched_local.pkl")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    args = p.parse_args()

    from attrhc.retrieval import ContentDB, DocEnricher
    from attrhc.retrieval.content_db import Document
    from attrhc.encoders.text_encoder import TextEncoder
    from attrhc.encoders.geo_encoder import GeoEncoder

    log.info("Loading source ContentDB from %s ...", args.src)
    src_db = ContentDB.load(args.src)
    all_doc_ids = list(src_db._docs.keys())
    total = len(all_doc_ids)
    log.info("Source db: %d docs (1536-dim OpenAI embeddings)", total)

    log.info("Initialising local encoder: %s", args.text_model)
    text_enc = TextEncoder(model_name=args.text_model, batch_size=args.batch_size, normalize=True)
    geo_enc = GeoEncoder()
    enricher = DocEnricher(text_encoder=text_enc, geo_encoder=geo_enc)

    dst_db = ContentDB(dim=768)

    batch_size = args.batch_size
    t_start = time.time()

    for batch_start in range(0, total, batch_size):
        batch_ids = all_doc_ids[batch_start: batch_start + batch_size]
        texts = [src_db.get(did).text for did in batch_ids]

        # 1. Main text embedding
        embs = text_enc.encode(texts)

        # 2. Build Document objects and enrich (NER + entity/geo embeddings)
        docs = [
            Document(doc_id=did, text=txt, embedding=np.asarray(emb, dtype=np.float32))
            for did, txt, emb in zip(batch_ids, texts, embs)
        ]
        enricher.enrich_batch(docs)

        for doc in docs:
            dst_db.add_attributed(doc)

        done = min(batch_start + batch_size, total)
        elapsed = time.time() - t_start
        eta = elapsed / done * (total - done)
        log.info("Progress: %d/%d  elapsed=%.0fs  ETA=%.0fs", done, total, elapsed, eta)

    log.info("Saving to %s ...", args.dst)
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    dst_db.save(args.dst)
    log.info("Done. %d docs saved (768-dim local embeddings)", len(dst_db))


if __name__ == "__main__":
    main()
