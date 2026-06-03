"""Build enriched CRAG ContentDB from local bz2.

Text extraction strategy (3 cases):
  Case 1: page_snippet non-empty → html.unescape(snippet[:5000])
          (pre-extracted clean text, best for NER)
  Case 2: page_snippet empty, page_result non-empty → strip HTML tags
          from page_result[:20000], truncate result to 5000 chars
          (JS-rendered SPAs lack meta descriptions, ~11.5% of docs)
  Case 3: both empty → discard (~178 docs, no usable text)

Scans the CRAG bz2 file, deduplicates documents by page URL, encodes with
a local BGE model, enriches with spaCy NER (entity/geo/time/numeric
attributes), and saves to a ContentDB pkl.

Supports resume: if --out already exists, only processes docs not yet present.
Checkpoints every 10 batches to survive long runs.

Usage:
    python -m experiments.build_crag_db \\
        --crag datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2 \\
        --out  cache/crag_enriched_local.pkl \\
        [--batch-size 64] [--text-model BAAI/bge-base-en-v1.5] [--rebuild]
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import html as _html
import json
import logging
import re as _re
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

_TEXT_LIMIT = 5000
_HTML_SCAN_LIMIT = 20_000   # chars of page_result to consider before stripping
_HTML_TAG_RE = _re.compile(r"<[^>]+>")
_WHITESPACE_RE = _re.compile(r"\s+")


def _doc_id(url: str, text: str) -> str:
    key = url.strip() if url.strip() else text[:200]
    return hashlib.md5(key.encode()).hexdigest()[:16]


def _extract_text(sr: dict) -> tuple[str, str]:
    """Return (text, source) where source is 'snippet'|'html_strip'|''.

    Case 1: page_snippet non-empty → clean pre-extracted text.
    Case 2: page_snippet empty, page_result non-empty → strip HTML.
    Case 3: both empty → return ('', '').
    """
    snippet = (sr.get("page_snippet") or "").strip()
    if snippet:
        return _html.unescape(snippet)[:_TEXT_LIMIT], "snippet"

    raw = (sr.get("page_result") or "").strip()
    if not raw:
        return "", ""

    text = _HTML_TAG_RE.sub(" ", raw[:_HTML_SCAN_LIMIT])
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text[:_TEXT_LIMIT], "html_strip"


def _collect_raw_docs(crag_path: str) -> list[dict]:
    """Scan bz2, deduplicate by page_url, return list of raw doc dicts."""
    seen: set[str] = set()
    docs: list[dict] = []
    stats: dict[str, int] = {"snippet": 0, "html_strip": 0, "discarded": 0}
    with bz2.open(crag_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            for sr in (row.get("search_results") or []):
                text, source = _extract_text(sr)
                if not text:
                    stats["discarded"] += 1
                    continue
                stats[source] += 1
                url = sr.get("page_url", "")
                did = _doc_id(url, text)
                if did in seen:
                    continue
                seen.add(did)
                docs.append({
                    "doc_id": did,
                    "text": text,
                    "meta": {
                        "url": url,
                        "title": sr.get("page_name", ""),
                        "domain": row.get("domain", ""),
                        "question_type": row.get("question_type", ""),
                        "text_source": source,
                    },
                })
    log.info(
        "Text source stats: snippet=%d  html_strip=%d  discarded=%d",
        stats["snippet"], stats["html_strip"], stats["discarded"],
    )
    return docs


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    log.info("Scanning CRAG bz2: %s", args.crag)
    all_docs = _collect_raw_docs(args.crag)
    log.info("Unique docs found: %d", len(all_docs))

    from attrhc.encoders.text_encoder import TextEncoder
    from attrhc.retrieval.content_db import ContentDB, Document
    from attrhc.retrieval.doc_enricher import DocEnricher

    text_enc = TextEncoder(
        model_name=args.text_model,
        batch_size=args.batch_size,
        normalize=True,
    )
    enricher = DocEnricher(text_enc, batch_size=args.batch_size)

    out_path = Path(args.out)
    if out_path.exists() and not args.rebuild:
        db = ContentDB.load(str(out_path))
        existing = set(db._docs.keys())
        pending = [d for d in all_docs if d["doc_id"] not in existing]
        log.info("Resume: %d done, %d remaining", len(existing), len(pending))
    else:
        db = ContentDB(dim=text_enc.dim)
        pending = all_docs

    total = len(pending)
    for batch_start in range(0, total, args.batch_size):
        batch = pending[batch_start: batch_start + args.batch_size]
        texts = [d["text"] for d in batch]
        embs = text_enc.encode(texts)
        docs = [
            Document(
                doc_id=d["doc_id"],
                text=d["text"],
                embedding=np.asarray(embs[j], dtype=np.float32),
                meta=d["meta"],
            )
            for j, d in enumerate(batch)
        ]
        enricher.enrich_batch(docs)
        for doc in docs:
            db.add_attributed(doc)

        done = batch_start + len(batch)
        if (batch_start // args.batch_size) % 10 == 0:
            log.info("Progress: %d / %d docs", done, total)
            db.save(str(out_path))

    db.save(str(out_path))
    log.info("Done. Saved ContentDB (%d docs) → %s", len(db._docs), out_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build enriched CRAG ContentDB from local bz2")
    p.add_argument("--crag", default="datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2",
                   help="Path to CRAG bz2 file")
    p.add_argument("--out", default="cache/crag_enriched_local.pkl",
                   help="Output ContentDB pkl path")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5",
                   help="Sentence-Transformers model name")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--rebuild", action="store_true",
                   help="Ignore existing pkl and rebuild from scratch")
    main(p.parse_args())
