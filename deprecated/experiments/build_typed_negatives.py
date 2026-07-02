"""Build typed hard-negative triples for MOSAIC encode_D contrastive fine-tuning.

For each HotpotQA train example:
  1. Extract ENTITY / GEO mentions from the question via spaCy NER
  2. Find the gold documents (contexts whose title matches gold_doc_ids)
  3. For each (entity_val, gold_doc) pair, register in a per-NER-label pool
  4. Mine a typed hard negative from the same-label pool:
       - same NER label (PERSON↔PERSON, ORG↔ORG, GPE↔GPE …)
       - different entity value  (neg_val ≠ anchor_val)
       - "hard" = high BM25 score vs the anchor (topically related, wrong value)
       - fallback to random if BM25 is unavailable or yields nothing

Output JSONL — one triple per line:
  {
    "dim_type":     "ENTITY" | "GEO",
    "ner_label":    "PERSON" | "ORG" | "GPE" | …,
    "anchor":       "<entity / place name from question>",
    "query_full":   "<full question text>",
    "pos_doc":      "<gold document text>",
    "neg_doc":      "<typed hard-negative document text>",
    "neg_val":      "<main entity / place name in neg doc>",
    "qid":          "<source question id>",
    "neg_qid":      "<hard-negative source question id>",
    "neg_strategy": "bm25" | "random"
  }

The triple format is directly usable with sentence-transformers:
  InputExample(texts=[anchor, pos_doc, neg_doc])  →  TripletLoss
  InputExample(texts=[anchor, pos_doc])            →  MultipleNegativesRankingLoss
      (with neg_doc as in-batch negative from another row)

Usage:
    python -m experiments.build_typed_negatives \\
        --limit 20000 \\
        --neg-per-anchor 1 \\
        --strategy bm25 \\
        --out data/typed_negatives/hotpotqa_train.jsonl

    # Full dataset (90 K examples → ~150 K triples, ~10 min):
    python -m experiments.build_typed_negatives \\
        --strategy bm25 \\
        --out data/typed_negatives/hotpotqa_train_full.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import string
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from tqdm import tqdm

from data_pipeline.common import QAExample, build_loader
from attrhc.utils import ensure_dir, set_seed

log = logging.getLogger("build_typed_negatives")


# ── NER label → dimension type ────────────────────────────────────────────────

_ENTITY_LABELS: set[str] = {
    "PERSON", "ORG", "PRODUCT", "EVENT", "WORK_OF_ART", "NORP", "FAC",
}
_GEO_LABELS: set[str] = {"GPE", "LOC"}

# Labels used to build sub-pools (finer-grained than ENTITY / GEO)
_POOL_LABELS: set[str] = _ENTITY_LABELS | _GEO_LABELS

# Skip anchors that are trivially generic
_MIN_ANCHOR_LEN = 3
_STOPWORDS: set[str] = {
    "the", "a", "an", "this", "that", "he", "she", "it", "they", "we",
    "his", "her", "their", "its", "one", "two", "three", "first", "second",
    "us", "u.s.", "united states", "world", "year", "time",
}


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class PoolItem:
    val: str          # entity / place name (anchor value)
    val_lower: str    # normalised lowercase for comparison
    doc_text: str     # full gold document text
    qid: str          # source question id
    main_val: str     # most prominent entity in doc (for neg_val field)


# pool[dim_type][ner_label] = list of PoolItem
Pool = dict[str, dict[str, list[PoolItem]]]


# ── Text helpers ──────────────────────────────────────────────────────────────

def passage_title(text: str) -> str:
    idx = text.find(": ")
    return text[:idx].strip() if idx > 0 else text[:60].strip()


def _normalise(s: str) -> str:
    return s.lower().strip().strip(string.punctuation)


def _is_valid_anchor(val: str) -> bool:
    n = _normalise(val)
    return len(n) >= _MIN_ANCHOR_LEN and n not in _STOPWORDS


# ── spaCy helpers ─────────────────────────────────────────────────────────────

def extract_typed_mentions(text: str, nlp) -> list[tuple[str, str]]:
    """Return [(entity_text, ner_label)] for ENTITY and GEO labels."""
    doc = nlp(text)
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for ent in doc.ents:
        if ent.label_ not in _POOL_LABELS:
            continue
        t = ent.text.strip()
        if not _is_valid_anchor(t):
            continue
        key = (t.lower(), ent.label_)
        if key in seen:
            continue
        seen.add(key)
        out.append((t, ent.label_))
    return out


def _dim_type(ner_label: str) -> str:
    return "GEO" if ner_label in _GEO_LABELS else "ENTITY"


# ── Pool builder ──────────────────────────────────────────────────────────────

def build_pool(
    examples: list[QAExample],
    nlp,
    max_doc_chars: int = 1500,
) -> Pool:
    """Build per-label doc pool from all examples.

    Each entry records the anchor value (entity/place name) extracted from the
    question, paired with the gold document text and source question id.
    """
    pool: Pool = defaultdict(lambda: defaultdict(list))
    skipped_no_gold = 0

    for ex in tqdm(examples, desc="Building pool", unit="ex"):
        if not ex.gold_doc_ids:
            skipped_no_gold += 1
            continue

        # Identify gold context texts
        gold_title_set = {g.lower().strip() for g in ex.gold_doc_ids}
        gold_docs: list[str] = []
        for ctx in ex.contexts:
            title = passage_title(ctx)
            if title.lower().strip() in gold_title_set:
                gold_docs.append(ctx[:max_doc_chars])

        if not gold_docs:
            skipped_no_gold += 1
            continue

        # Extract typed entity mentions from the question
        mentions = extract_typed_mentions(ex.question, nlp)
        if not mentions:
            continue

        # For each mention, pair with every gold doc
        for val, ner_label in mentions:
            dim = _dim_type(ner_label)
            for doc_text in gold_docs:
                # Extract the most prominent same-label entity from the doc
                # (used for neg_val when this item is chosen as a negative)
                doc_entities = extract_typed_mentions(doc_text[:500], nlp)
                main_val = next(
                    (v for v, lbl in doc_entities if lbl == ner_label),
                    val,
                )
                pool[dim][ner_label].append(
                    PoolItem(
                        val=val,
                        val_lower=_normalise(val),
                        doc_text=doc_text,
                        qid=ex.qid,
                        main_val=main_val,
                    )
                )

    if skipped_no_gold:
        log.warning("Skipped %d examples with no matchable gold docs", skipped_no_gold)

    # Log pool sizes
    for dim, label_map in pool.items():
        for label, items in label_map.items():
            log.info("  pool[%s][%s]: %d items", dim, label, len(items))

    return pool


# ── BM25 index (optional) ─────────────────────────────────────────────────────

def _try_build_bm25_index(texts: list[str]):
    """Build a BM25 index over the given texts. Returns None if rank_bm25 is
    not installed (falls back to random mining)."""
    try:
        from rank_bm25 import BM25Okapi
        tokenised = [t.lower().split() for t in texts]
        return BM25Okapi(tokenised)
    except ImportError:
        return None


# ── Hard negative miner ───────────────────────────────────────────────────────

class HardNegativeMiner:
    """Mines typed hard negatives for a given anchor (val, ner_label, qid).

    Strategy "bm25":
      Build a BM25 index (once per label) over all pool docs.
      Query = anchor val.  Filter same-val / same-qid items.
      Take the top-scoring remaining item.

    Strategy "random":
      Uniformly sample from pool items with different val and qid.
    """

    def __init__(self, pool: Pool, strategy: str, rng: random.Random) -> None:
        self.pool = pool
        self.strategy = strategy
        self.rng = rng
        # Lazily built BM25 indices: _bm25[dim][label] = (BM25 | None, pool_items)
        self._bm25: dict[str, dict[str, tuple]] = defaultdict(dict)

    def _get_bm25(self, dim: str, label: str):
        if label not in self._bm25[dim]:
            items = self.pool[dim][label]
            idx = _try_build_bm25_index([it.doc_text for it in items])
            self._bm25[dim][label] = (idx, items)
        return self._bm25[dim][label]

    def mine(
        self,
        anchor_val: str,
        anchor_val_lower: str,
        qid: str,
        dim: str,
        label: str,
        n: int = 1,
    ) -> list[PoolItem]:
        candidates = self.pool[dim][label]

        # Exclude same anchor value or same question
        def _valid(it: PoolItem) -> bool:
            return it.qid != qid and it.val_lower != anchor_val_lower

        if self.strategy == "bm25":
            bm25_idx, items = self._get_bm25(dim, label)
            if bm25_idx is not None:
                scores = bm25_idx.get_scores(anchor_val.lower().split())
                order = sorted(range(len(items)), key=lambda i: -scores[i])
                result = [items[i] for i in order if _valid(items[i])][:n]
                if result:
                    return result
            # BM25 failed or empty → fall through to random

        # Random fallback
        valid = [it for it in candidates if _valid(it)]
        if not valid:
            return []
        return self.rng.sample(valid, min(n, len(valid)))


# ── Triple generator ──────────────────────────────────────────────────────────

def generate_triples(
    examples: list[QAExample],
    pool: Pool,
    miner: HardNegativeMiner,
    nlp,
    neg_per_anchor: int,
    max_doc_chars: int,
) -> Iterator[dict]:
    """Yield triple dicts for every (anchor, gold_doc) pair in examples."""
    gold_title_to_ex: dict[str, QAExample] = {}
    for ex in examples:
        for gid in (ex.gold_doc_ids or []):
            gold_title_to_ex[gid.lower().strip()] = ex

    for ex in tqdm(examples, desc="Generating triples", unit="ex"):
        if not ex.gold_doc_ids:
            continue
        gold_title_set = {g.lower().strip() for g in ex.gold_doc_ids}
        gold_docs = [
            ctx[:max_doc_chars]
            for ctx in ex.contexts
            if passage_title(ctx).lower().strip() in gold_title_set
        ]
        if not gold_docs:
            continue

        mentions = extract_typed_mentions(ex.question, nlp)
        if not mentions:
            continue

        for val, ner_label in mentions:
            dim = _dim_type(ner_label)
            if ner_label not in pool[dim]:
                continue
            val_lower = _normalise(val)

            for pos_doc in gold_docs:
                negs = miner.mine(
                    anchor_val=val,
                    anchor_val_lower=val_lower,
                    qid=ex.qid,
                    dim=dim,
                    label=ner_label,
                    n=neg_per_anchor,
                )
                for neg_item in negs:
                    yield {
                        "dim_type":     dim,
                        "ner_label":    ner_label,
                        "anchor":       val,
                        "query_full":   ex.question,
                        "pos_doc":      pos_doc,
                        "neg_doc":      neg_item.doc_text,
                        "neg_val":      neg_item.main_val,
                        "qid":          ex.qid,
                        "neg_qid":      neg_item.qid,
                        "neg_strategy": miner.strategy,
                    }


# ── Statistics ────────────────────────────────────────────────────────────────

def print_stats(triples: list[dict]) -> None:
    from collections import Counter
    print(f"\n{'='*60}")
    print(f"Total triples: {len(triples)}")

    by_dim   = Counter(t["dim_type"]  for t in triples)
    by_label = Counter(t["ner_label"] for t in triples)
    by_strat = Counter(t["neg_strategy"] for t in triples)

    print(f"\nBy dimension:  {dict(by_dim)}")
    print(f"By NER label:  {dict(by_label.most_common(10))}")
    print(f"By strategy:   {dict(by_strat)}")

    # Anchor uniqueness
    anchors = {t["anchor"].lower() for t in triples}
    print(f"\nUnique anchors: {len(anchors)}")
    print(f"Unique pos qids: {len({t['qid'] for t in triples})}")
    print(f"Unique neg qids: {len({t['neg_qid'] for t in triples})}")

    # Sample
    print("\n--- Sample triples ---")
    import random as _r
    sample = _r.sample(triples, min(3, len(triples)))
    for t in sample:
        print(f"  [{t['dim_type']}/{t['ner_label']}] anchor='{t['anchor']}'")
        print(f"    pos: {t['pos_doc'][:80].replace(chr(10), ' ')}…")
        print(f"    neg: {t['neg_doc'][:80].replace(chr(10), ' ')}… (neg_val='{t['neg_val']}')")
    print('='*60)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build typed hard-negative triples for MOSAIC encode_D training."
    )
    p.add_argument("--limit",           type=int,   default=None,
                   help="Max train examples to load (default: all ~90K)")
    p.add_argument("--neg-per-anchor",  type=int,   default=1,
                   help="Hard negatives per (anchor, pos_doc) pair")
    p.add_argument("--strategy",        default="bm25",
                   choices=["bm25", "random"],
                   help="Negative mining strategy")
    p.add_argument("--max-doc-chars",   type=int,   default=1500,
                   help="Truncate documents to this many characters")
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--out",             default="data/typed_negatives/hotpotqa_train.jsonl",
                   help="Output JSONL file path")
    return p.parse_args()


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)
    rng = random.Random(args.seed)

    import spacy
    log.info("Loading spaCy en_core_web_sm …")
    nlp = spacy.load("en_core_web_sm")

    # ── Load train data ───────────────────────────────────────────────────────
    log.info("Loading HotpotQA train (limit=%s) …", args.limit or "all")
    loader = build_loader("hotpotqa")
    if args.limit:
        from data_pipeline.common import take
        examples = list(take(loader(split="train", limit=args.limit), args.limit))
    else:
        examples = list(loader(split="train"))
    log.info("Loaded %d examples", len(examples))

    # ── Build pool ────────────────────────────────────────────────────────────
    log.info("Building typed pool …")
    pool = build_pool(examples, nlp, max_doc_chars=args.max_doc_chars)

    # ── Mine triples ──────────────────────────────────────────────────────────
    miner = HardNegativeMiner(pool=pool, strategy=args.strategy, rng=rng)
    log.info("Mining triples (strategy=%s, neg_per_anchor=%d) …",
             args.strategy, args.neg_per_anchor)
    triples = list(
        generate_triples(
            examples=examples,
            pool=pool,
            miner=miner,
            nlp=nlp,
            neg_per_anchor=args.neg_per_anchor,
            max_doc_chars=args.max_doc_chars,
        )
    )

    # ── Write output ──────────────────────────────────────────────────────────
    out_path = Path(args.out)
    ensure_dir(out_path.parent)
    with open(out_path, "w") as f:
        for t in triples:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    log.info("Wrote %d triples → %s", len(triples), out_path)
    print_stats(triples)


if __name__ == "__main__":
    main()
