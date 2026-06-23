"""Build a Wikipedia passage corpus for the PopQA experiment.

Fetches Wikipedia articles for all unique s_wiki_title values in PopQA,
chunks each article into ~200-word passages with overlap, and saves them
to a JSONL file.  Requires the `wikipedia-api` package (pip install wikipedia-api).

Usage:
    python -m experiments.build_popqa_corpus \
        --out data/popqa_wiki_corpus/passages.jsonl \
        --chunk-size 200 \
        --chunk-overlap 50

    # Dry-run on first 100 titles:
    python -m experiments.build_popqa_corpus --limit 100 \
        --out /tmp/popqa_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

log = logging.getLogger("build_popqa_corpus")


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    """Split text into ~chunk_size word chunks with stride (chunk_size - overlap)."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i : i + chunk_size]))
        i += step
    return chunks


def _fetch_article(title: str, wiki) -> str | None:
    try:
        page = wiki.page(title)
        return page.text if page.exists() else None
    except Exception as exc:
        log.debug("fetch failed for %r: %s", title, exc)
        return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build PopQA Wikipedia passage corpus")
    p.add_argument("--out", default="data/popqa_wiki_corpus/passages.jsonl")
    p.add_argument("--limit", type=int, default=None,
                   help="Max unique titles to process (default: all ~12K)")
    p.add_argument("--chunk-size", type=int, default=200)
    p.add_argument("--chunk-overlap", type=int, default=50)
    p.add_argument("--sleep", type=float, default=0.1,
                   help="Seconds to sleep between API calls (be polite)")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()

    import wikipediaapi
    wiki = wikipediaapi.Wikipedia(
        user_agent="AttrSC-experiment/1.0 (research; contact via GitHub)",
        language="en",
    )

    from datasets import load_dataset
    log.info("Loading PopQA to collect wiki titles...")
    ds = load_dataset("akariasai/PopQA", split="test")
    titles: list[str] = sorted({
        str(row["s_wiki_title"])
        for row in ds
        if row.get("s_wiki_title")
    })
    if args.limit:
        titles = titles[: args.limit]
    log.info("Fetching %d Wikipedia articles...", len(titles))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, title in enumerate(titles):
            text = _fetch_article(title, wiki)
            if not text:
                log.warning("Article not found or empty: %r", title)
                continue
            for j, chunk in enumerate(chunk_text(text, args.chunk_size, args.chunk_overlap)):
                safe_title = title.replace(" ", "_").replace("/", "_")
                doc_id = f"{safe_title}::chunk{j}"
                f.write(json.dumps({
                    "doc_id": doc_id,
                    "text": chunk,
                    "wiki_title": title,
                }) + "\n")
                written += 1
            if (i + 1) % 100 == 0:
                log.info("  %d/%d titles done, %d passages written", i + 1, len(titles), written)
            time.sleep(args.sleep)

    log.info("Corpus built: %d passages -> %s", written, out_path)


if __name__ == "__main__":
    main()
