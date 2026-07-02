"""Stage 1: Build ContentDB for the VLDB / CRAG Repeat v2 plan.

Two corpus modes:

  * --corpus-glob  (default for VLDB plan)
      Scans Task-3 jsonl files (e.g. cache/crag_task3_raw/crag_task_3_dev_v4/*.jsonl),
      keeps only search_results whose interaction_id is in the warmup set,
      emits ONE DOCUMENT PER PAGE (URL-deduped), text-extracted via the
      snippet→html_strip policy of build_crag_db.py.  At ~50 pages/qid ×
      620 warmup qids this yields ~30K docs.

  * --crag-bz2     (legacy v6v2 pilot behaviour)
      Reads the original Task 1+2 bz2 file, takes the longest context
      passage per warmup qid, emits 1 doc per qid (~200 docs total).

Both modes:
  * encode with BGE (text_embeddings normalized for cosine)
  * enrich with DocEnricher (spaCy NER + typed time/numeric/geo fields)
    so AttrRetriever's typed AND-filter works on the resulting ContentDB
  * resume-friendly: reuses the existing pkl, only processes pending docs
  * checkpoints every --checkpoint-batches batches

Usage (VLDB plan):
    python -m scripts.build_v6v2_content_db \\
        --warmup cache/crag_repeat_v2/warmup_620.jsonl \\
        --corpus-glob "cache/crag_task3_raw/crag_task_3_dev_v4/*.jsonl" \\
        --out cache/crag_repeat_v2/content_db.pkl

Usage (legacy pilot, 1-doc-per-qid):
    python -m scripts.build_v6v2_content_db \\
        --warmup cache/crag_balanced/warmup_200.jsonl \\
        --crag-bz2 datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2 \\
        --out cache/crag_balanced_v2/content_db.pkl
"""
from __future__ import annotations

import argparse
import bz2
import glob
import hashlib
import html as _html
import json
import logging
import re as _re
import sys
from pathlib import Path
from typing import Iterator

import numpy as np

sys.path.insert(0, '/root/AttrSC')

log = logging.getLogger(__name__)


# ── Text extraction (matches build_crag_db.py policy) ─────────────────────────

_TEXT_LIMIT = 5000
_HTML_SCAN_LIMIT = 20_000
_HTML_TAG_RE = _re.compile(r"<[^>]+>")
_WHITESPACE_RE = _re.compile(r"\s+")


def _doc_id(url: str, qid: str) -> str:
    """Stable 16-char hash of (qid, url). qid prefix disambiguates same URL
    appearing in two different queries."""
    key = f"{qid}::{url.strip()}"
    return hashlib.md5(key.encode()).hexdigest()[:16]


def _extract_text(sr: dict) -> tuple[str, str]:
    """(text, source) where source ∈ {'snippet', 'html_strip', ''}.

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


# ── Corpus iteration ───────────────────────────────────────────────────────────

def _iter_task3_corpus(
    corpus_glob: str, warmup_qids: set[str]
) -> Iterator[tuple[str, dict, dict]]:
    """Yield (qid, search_result, row_meta) for every page of every warmup qid."""
    paths = sorted(glob.glob(corpus_glob))
    if not paths:
        raise FileNotFoundError(f"No files match --corpus-glob: {corpus_glob}")
    log.info("Corpus: %d files matching %s", len(paths), corpus_glob)
    for p in paths:
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = str(row.get("interaction_id") or row.get("qid") or "")
                if qid not in warmup_qids:
                    continue
                row_meta = {
                    "domain": row.get("domain", ""),
                    "question_type": row.get("question_type", ""),
                    "split": row.get("split"),
                }
                for sr in (row.get("search_results") or []):
                    yield qid, sr, row_meta


def _iter_pilot_corpus(
    crag_bz2: str, warmup_qids: set[str]
) -> Iterator[tuple[str, str, dict]]:
    """Legacy: yield (qid, longest_context_text, row_meta) per warmup qid."""
    from data_pipeline.load_crag import load_crag
    seen: set[str] = set()
    for ex in load_crag(path=crag_bz2):
        if ex.qid in warmup_qids and ex.contexts and ex.qid not in seen:
            seen.add(ex.qid)
            text = max(ex.contexts, key=len)
            meta = {
                "domain": getattr(ex, "domain", ""),
                "question_type": getattr(ex, "question_type", ""),
            }
            yield ex.qid, text, meta
        if len(seen) >= len(warmup_qids):
            break


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    p = argparse.ArgumentParser(description="Build ContentDB (VLDB or pilot mode)")
    p.add_argument("--warmup", required=True,
                   help="JSONL of warmup qids (must have qid field)")
    p.add_argument("--out", required=True,
                   help="Output ContentDB pkl path")
    # Mode 1: VLDB Task 3 corpus
    p.add_argument("--corpus-glob", default=None,
                   help="Glob of Task 3 jsonl files (preferred for VLDB plan)")
    # Mode 2: legacy bz2 (pilot)
    p.add_argument("--crag-bz2", default=None,
                   help="Legacy: CRAG Task 1+2 bz2 file (1-doc-per-qid mode)")
    p.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--limit", type=int, default=None,
                   help="Optional: cap number of input warmup qids (for testing)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--checkpoint-batches", type=int, default=10)
    p.add_argument("--rebuild", action="store_true",
                   help="Ignore existing pkl and rebuild from scratch")
    args = p.parse_args()

    if not args.corpus_glob and not args.crag_bz2:
        p.error("Must supply one of --corpus-glob or --crag-bz2")
    if args.corpus_glob and args.crag_bz2:
        p.error("Supply --corpus-glob OR --crag-bz2, not both")

    # Load warmup qids
    warmup_qids: set[str] = set()
    with open(args.warmup) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            warmup_qids.add(d["qid"])
            if args.limit is not None and len(warmup_qids) >= args.limit:
                break
    log.info("Loaded %d warmup qids from %s", len(warmup_qids), args.warmup)

    # Collect raw (qid, text, meta) tuples
    raw_docs: list[dict] = []
    stats: dict[str, int] = {"snippet": 0, "html_strip": 0, "discarded": 0}

    if args.corpus_glob:
        seen_did: set[str] = set()
        for qid, sr, row_meta in _iter_task3_corpus(args.corpus_glob, warmup_qids):
            text, source = _extract_text(sr)
            if not text:
                stats["discarded"] += 1
                continue
            stats[source] += 1
            url = sr.get("page_url", "")
            did = _doc_id(url, qid)
            if did in seen_did:
                continue
            seen_did.add(did)
            raw_docs.append({
                "doc_id": did,
                "text": text,
                "meta": {
                    "url": url,
                    "title": sr.get("page_name", ""),
                    "src_qid": qid,
                    "text_source": source,
                    **row_meta,
                },
            })
    else:  # legacy pilot
        for qid, text, row_meta in _iter_pilot_corpus(args.crag_bz2, warmup_qids):
            stats["pilot"] = stats.get("pilot", 0) + 1
            raw_docs.append({
                "doc_id": _doc_id("", qid),
                "text": text,
                "meta": {"src_qid": qid, "text_source": "longest_context", **row_meta},
            })

    log.info(
        "Text source stats: snippet=%d  html_strip=%d  discarded=%d  → %d raw docs",
        stats.get("snippet", 0), stats.get("html_strip", 0), stats.get("discarded", 0),
        len(raw_docs),
    )

    # Load / init ContentDB
    from attrhc.encoders.text_encoder import TextEncoder
    from attrhc.retrieval.content_db import ContentDB
    from attrhc.retrieval.doc_enricher import DocEnricher

    text_enc = TextEncoder(
        model_name=args.model,
        batch_size=args.batch_size,
        normalize=True,
    )
    enricher = DocEnricher(text_enc, batch_size=args.batch_size)

    out_path = Path(args.out)
    if out_path.exists() and not args.rebuild:
        db = ContentDB.load(str(out_path))
        existing = set(db._docs.keys())
        pending = [d for d in raw_docs if d["doc_id"] not in existing]
        log.info("Resume: %d already in DB, %d pending", len(existing), len(pending))
    else:
        db = ContentDB(dim=text_enc.dim)
        pending = raw_docs

    total = len(pending)
    for batch_start in range(0, total, args.batch_size):
        batch = pending[batch_start: batch_start + args.batch_size]
        texts = [d["text"] for d in batch]
        embs = text_enc.encode(texts)
        # Build Document objects with embedded attrs (typed fields for AttrRetriever).
        from attrhc.retrieval.content_db import Document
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
        if (batch_start // args.batch_size) % args.checkpoint_batches == 0:
            log.info("Progress: %d / %d docs", done, total)
            db.save(str(out_path))

    db.save(str(out_path))
    log.info("Done. Saved ContentDB (%d docs) → %s", len(db._docs), out_path)


if __name__ == "__main__":
    sys.exit(main())
