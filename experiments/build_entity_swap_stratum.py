"""Build entity_swap stratum for CRAG balanced dataset.

Purpose: Expose fixed-threshold cache weakness. The CRAG dataset has too few
"boundary cosine" queries (only 12 for gencache in [0.80, 0.85)). A new
stratum targeting entity-swap paraphrases produces queries where:
  - Cosine to cached warmup is HIGH (same template, different entity)
  - But the gold answer is DIFFERENT (different entity → different fact)

This breaks fixed-threshold caches that return the cached warmup answer,
while AttrSC's entity OR-check in the hard gate rejects the swap.

Construction:
  1. For each warmup, extract main entity (spaCy NER)
  2. Look up a swap entity in a curated per-domain pool
  3. Construct new question by substituting entity
  4. Run RAG + LLM to get the gold answer
  5. Write JSONL with original_qid, swap_qid, swap_q, gold, type='entity_swap'

Usage:
  python -m experiments.build_entity_swap_stratum \\
      --crag-dir cache/crag_balanced \\
      --db-cache cache/crag_enriched_local.pkl \\
      --model gpt-4.1-mini \\
      --out cache/crag_balanced/entity_swap.jsonl \\
      --n-target 100
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.retrieval import ContentDB, DenseRetriever
from attrhc.decompose.rule_based import RuleBasedDecomposer
from experiments.common import build_pipeline
from experiments.exp_msmarco_balanced import GEN_USER_TMPL, GEN_SYSTEM
import spacy

log = logging.getLogger("build_entity_swap")


# ── Curated swap entity pools ───────────────────────────────────────────────
# Organized by (domain, entity_type). Entity_type inferred by simple heuristics
# on the warmup's extracted entity position. Use well-known entities that
# are likely to appear in the corpus.

SWAP_POOL: dict[tuple[str, str], list[str]] = {
    # Music
    ('music', 'artist'): [
        'Taylor Swift', 'Beyoncé', 'Adele', 'Ed Sheeran', 'Drake', 'Rihanna',
        'Justin Bieber', 'Bruno Mars', 'Lady Gaga', 'Eminem', 'Kanye West',
        'The Weeknd', 'Billie Eilish', 'Olivia Rodrigo', 'Bad Bunny',
        'Doja Cat', 'Lizzo', 'SZA', 'Post Malone', 'Shakira',
    ],
    ('music', 'band'): [
        'Coldplay', 'Maroon 5', 'Imagine Dragons', 'OneRepublic', 'BTS',
        'The Beatles', 'Queen', 'Pink Floyd', 'Led Zeppelin', 'Nirvana',
        'Metallica', 'U2', 'AC/DC', 'Green Day', 'The Rolling Stones',
        'The Beach Boys', 'Bon Jovi', 'Foo Fighters', 'Red Hot Chili Peppers', 'The Chainsmokers',
    ],
    ('music', 'album'): [
        '1989', 'Lemonade', '21', '25', 'Divide', 'Scorpion', 'ANTI',
        'Future Nostalgia', 'After Hours', 'Folklore', 'Evermore',
        'SOUR', 'Un Verano Sin Ti', 'Planet Her', 'Cuz I Love You', 'SOS',
        'F-1 Trillion', 'Hollywood\'s Bleeding', 'When We All Fall Asleep Where Do We Go', 'Midnights',
    ],
    # Movie
    ('movie', 'actor'): [
        'Tom Hanks', 'Leonardo DiCaprio', 'Meryl Streep', 'Brad Pitt',
        'Jennifer Lawrence', 'Robert De Niro', 'Denzel Washington', 'Cate Blanchett',
        'Morgan Freeman', 'Samuel L. Jackson', 'Scarlett Johansson', 'Natalie Portman',
        'Tom Cruise', 'Will Smith', 'Joaquin Phoenix', 'Emma Stone',
        'Ryan Gosling', 'Margot Robbie', 'Chris Hemsworth', 'Viola Davis',
    ],
    ('movie', 'film'): [
        'Inception', 'The Dark Knight', 'Pulp Fiction', 'Forrest Gump',
        'The Godfather', 'Titanic', 'Avatar', 'The Matrix',
        'Jurassic Park', 'Star Wars', 'The Lord of the Rings', 'Harry Potter',
        'Frozen', 'Toy Story', 'The Avengers', 'Black Panther',
        'Parasite', 'La La Land', 'Joker', 'Oppenheimer',
    ],
    ('movie', 'director'): [
        'Steven Spielberg', 'Christopher Nolan', 'Martin Scorsese', 'Quentin Tarantino',
        'James Cameron', 'Ridley Scott', 'Alfred Hitchcock', 'Stanley Kubrick',
        'Francis Ford Coppola', 'Bong Joon-ho', 'David Fincher', 'Denis Villeneuve',
        'Greta Gerwig', 'Jordan Peele', 'Patty Jenkins', 'Taika Waititi',
        'Wes Anderson', 'Paul Thomas Anderson', 'Coen Brothers', 'Sofia Coppola',
    ],
    # Sports
    ('sports', 'team'): [
        'Lakers', 'Warriors', 'Celtics', 'Bulls', 'Heat', 'Knicks', 'Bucks',
        'Yankees', 'Red Sox', 'Dodgers', 'Mets', 'Cubs', 'Astros',
        'Patriots', 'Cowboys', 'Chiefs', 'Packers', '49ers', 'Steelers', 'Eagles',
        'Manchester United', 'Liverpool', 'Chelsea', 'Arsenal', 'Barcelona', 'Real Madrid',
    ],
    ('sports', 'athlete'): [
        'LeBron James', 'Stephen Curry', 'Kevin Durant', 'Giannis Antetokounmpo',
        'Tom Brady', 'Patrick Mahomes', 'Aaron Rodgers', 'Lamar Jackson',
        'Mike Trout', 'Shohei Ohtani', 'Mookie Betts', 'Aaron Judge',
        'Lionel Messi', 'Cristiano Ronaldo', 'Neymar', 'Kylian Mbappé',
        'Serena Williams', 'Naomi Osaka', 'Roger Federer', 'Novak Djokovic',
    ],
    # Finance
    ('finance', 'company'): [
        'Apple', 'Microsoft', 'Google', 'Amazon', 'Meta', 'Tesla',
        'NVIDIA', 'Netflix', 'Disney', 'Walmart', 'Costco', 'ExxonMobil',
        'Johnson & Johnson', 'JPMorgan Chase', 'Bank of America', 'Visa',
        'Procter & Gamble', 'Coca-Cola', 'PepsiCo', 'McDonald\'s',
    ],
    ('finance', 'stock'): [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA',
        'NFLX', 'DIS', 'WMT', 'COST', 'XOM', 'JNJ', 'JPM',
        'BAC', 'V', 'PG', 'KO', 'PEP', 'MCD',
    ],
    # Open
    ('open', 'brand'): [
        'Apple', 'Samsung', 'Sony', 'Nike', 'Adidas', 'Coca-Cola',
        'McDonald\'s', 'Starbucks', 'IKEA', 'BMW', 'Mercedes-Benz',
        'Toyota', 'Honda', 'Ford', 'Tesla',
        'Microsoft', 'Google', 'Amazon', 'Meta', 'Netflix',
    ],
    ('open', 'concept'): [
        'photosynthesis', 'gravity', 'electricity', 'magnetism',
        'thermodynamics', 'relativity', 'quantum mechanics', 'evolution',
        'democracy', 'capitalism', 'socialism', 'globalization',
        'climate change', 'renewable energy', 'artificial intelligence', 'machine learning',
    ],
}


# ── Entity type inference ───────────────────────────────────────────────────

def infer_entity_type(domain: str, primary_entity: str) -> str:
    """Pick a swap pool for the given domain + entity string.

    Heuristic: if the entity is a single capitalized word and the domain is
    sports, prefer 'team'; otherwise pick the most likely pool. The exact
    choice doesn't matter much — the swap entity just needs to be in the
    same semantic category.
    """
    if domain == 'music':
        # Bands often have articles or multi-word
        if any(w in primary_entity.lower() for w in ['the ', 'boys', 'stones', 'beatles', 'chili', 'foo', 'nirvana', 'queen', 'u2', 'metallica', 'bon jovi', 'ac/dc', 'green day', 'chainsmokers', 'onerepublic', 'maroon', 'coldplay', 'imagine dragons']):
            return 'band'
        # Albums are typically lowercase or have special characters
        if any(c in primary_entity for c in "'\"") or primary_entity[0].islower() and len(primary_entity.split()) <= 2:
            return 'album'
        return 'artist'
    if domain == 'movie':
        # Heuristic: if 1-2 words and "the" prefix, it's a film
        if primary_entity.lower().startswith('the ') or len(primary_entity.split()) <= 2:
            return 'film'
        return 'actor'
    if domain == 'sports':
        if any(t in primary_entity for t in ['United', 'City', 'FC', 'Madrid', 'Barcelona', 'Lakers', 'Warriors', 'Celtics', 'Bulls', 'Heat', 'Knicks', 'Bucks', 'Yankees', 'Sox', 'Dodgers', 'Mets', 'Cubs', 'Astros', 'Patriots', 'Cowboys', 'Chiefs', 'Packers', 'Eagles', 'Steelers']):
            return 'team'
        return 'athlete'
    if domain == 'finance':
        if primary_entity.isupper() and len(primary_entity) <= 5:
            return 'stock'
        return 'company'
    if domain == 'open':
        # If the entity is short lowercase, treat as concept
        if primary_entity[0].islower():
            return 'concept'
        return 'brand'
    return 'artist'  # fallback


# ── Build swap pairs ────────────────────────────────────────────────────────

def build_swap_pool(nlp) -> list[dict]:
    """For each warmup, find a swap entity and construct the swap query.

    Conservative version: only swap PERSON-typed entities with another PERSON
    from a curated pool, restricted to domains where PERSON swaps are
    semantically natural (music / movie / sports).
    """
    warmup_path = Path('cache/crag_balanced/warmup.jsonl')
    warmup = []
    with open(warmup_path) as f:
        for line in f:
            warmup.append(json.loads(line))

    # Track which entities we've already used to encourage diversity
    used_swaps: set[str] = set()

    swaps = []
    for ex in warmup:
        # Restrict to domains where PERSON → PERSON swaps are natural
        domain = ex['meta'].get('domain', 'open')
        if domain not in ('music', 'movie', 'sports'):
            continue

        # Extract primary entity using spaCy — only PERSONs
        doc = nlp(ex['question'])
        persons = [e for e in doc.ents if e.label_ == 'PERSON']
        if not persons:
            continue
        # Skip if multiple PERSON entities (likely multi-subject question)
        if len(persons) > 1:
            continue
        primary_ent = persons[0]
        ent_text = primary_ent.text
        ent_start = primary_ent.start_char
        ent_end = primary_ent.end_char

        # Quality check: skip single-word entities that look truncated
        # (lowercase warmup causes "taylor" instead of "taylor swift").
        # Require entity to be a proper multi-word name OR a single Title-cased word.
        if ent_text[0].islower() and ' ' not in ent_text:
            # e.g., "taylor" — likely truncated
            continue

        # Pick the right pool
        if domain == 'music':
            pool = SWAP_POOL[('music', 'artist')]
        elif domain == 'movie':
            pool = SWAP_POOL[('movie', 'actor')]
        else:  # 'sports'
            pool = SWAP_POOL[('sports', 'athlete')]

        # Pick a swap that isn't the same as the original
        candidates = [s for s in pool if s.lower() != ent_text.lower() and s not in used_swaps]
        if not candidates:
            candidates = [s for s in pool if s.lower() != ent_text.lower()]
        if not candidates:
            continue
        swap_ent = candidates[0]
        used_swaps.add(swap_ent)

        # Construct the new question
        new_q = ex['question'][:ent_start] + swap_ent + ex['question'][ent_end:]

        # Quality check: skip if the swap produces obviously broken text
        # (duplicate words from possessive handling, e.g. "Taylor Swift's swift")
        swap_words = swap_ent.lower().split()
        if any(w in new_q.lower().split() for w in swap_words
               if new_q.lower().count(w) > 1 and w not in {'the', 'a', 'of', 'in', 'is', 'and'}):
            # The swap word appears twice — likely a possessive-s issue
            # e.g., "what album did Taylor Swift swift release..."
            # We allow only if the original also had a possessive
            if not ent_text.endswith("'s"):
                continue

        swaps.append({
            'qid': ex['qid'] + '_eswap_' + swap_ent.replace(' ', '_').replace("'", '').lower()[:8],
            'original_qid': ex['qid'],
            'question': new_q,
            'swap_entity': swap_ent,
            'original_entity': ent_text,
            'domain': domain,
            'entity_type': 'PERSON',
            'meta': ex['meta'],
            'cached_answer': ex['answers'][0],
        })
    return swaps


# ── Main: build the stratum ──────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description='Build entity_swap stratum')
    parser.add_argument('--crag-dir', default='cache/crag_balanced')
    parser.add_argument('--db-cache', default='cache/crag_enriched_local.pkl')
    parser.add_argument('--model', default='gpt-4.1-mini')
    parser.add_argument('--backend', default='openai_compat')
    parser.add_argument('--base-url', default=None)
    parser.add_argument('--api-key-env', default='OPENAI_API_KEY')
    parser.add_argument('--out', default='cache/crag_balanced/entity_swap.jsonl')
    parser.add_argument('--n-target', type=int, default=100,
                        help='target number of swap queries (may produce less if warmup has fewer entities)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')

    # ── Load spaCy ───────────────────────────────────────────────────────────
    log.info("Loading spaCy...")
    nlp = spacy.load('en_core_web_sm')

    # ── Build swap pool ──────────────────────────────────────────────────────
    log.info("Building swap pool from warmup...")
    swaps = build_swap_pool(nlp)
    log.info("Found %d candidate swaps", len(swaps))
    if args.n_target and len(swaps) > args.n_target:
        # Sample deterministically: take the first n_target (already in warmup order)
        swaps = swaps[:args.n_target]
        log.info("Truncated to n_target=%d", args.n_target)

    # ── Build pipeline for RAG + LLM ────────────────────────────────────────
    log.info("Building pipeline...")
    encoder_cfg = EncoderConfig()
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    bundle = build_pipeline(
        encoder_cfg=encoder_cfg, llm_cfg=llm_cfg, cache_cfg=CacheConfig(),
        decomp_llm_cfg=llm_cfg, enrich_docs=False,
    )
    bundle.pipeline.write_back = False

    log.info("Loading ContentDB from %s...", args.db_cache)
    prebuilt = ContentDB.load(args.db_cache)
    bundle.db.add_many(prebuilt._docs.values())
    log.info("ContentDB ready: %d docs", len(bundle.db))

    dense_retriever = DenseRetriever(db=bundle.db, encoder=bundle.text_enc)
    gen_llm = bundle.pipeline.gen_llm

    # ── Run RAG + LLM to get gold answer for each swap ──────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_done = 0
    n_skip = 0
    if out_path.exists():
        with out_path.open() as f:
            for line in f:
                n_done += 1
        log.info("Resuming from %d existing entries", n_done)

    with out_path.open('a') as f:
        for i, sw in enumerate(swaps):
            if i < n_done:
                continue
            q = sw['question']
            t0 = time.time()
            try:
                docs = dense_retriever.retrieve(q, top_k=5)
                evidence = "\n".join(f"[{j}] {d.text}" for j, (d, _) in enumerate(docs))
                resp = gen_llm.generate(
                    GEN_USER_TMPL.format(query=q, evidence=evidence or "(none)"),
                    system=GEN_SYSTEM,
                )
                gold = resp.text.strip()
            except Exception as e:
                log.warning("LLM error on swap %d (%s): %s", i, sw['qid'][:20], e)
                n_skip += 1
                continue
            elapsed = time.time() - t0
            sw['answers'] = [gold]
            sw['meta']['type'] = 'entity_swap'  # set stratum type
            sw['meta']['original_warmup_qid'] = sw['qid']  # save original warmup qid for traceability
            # Schema compatible with test.jsonl
            out_row = {
                'qid': sw['qid'],
                'question': sw['question'],
                'answers': [gold],
                'original_qid': sw['original_qid'],
                'swap_entity': sw['swap_entity'],
                'original_entity': sw['original_entity'],
                'type': 'entity_swap',
                'meta': {**sw['meta'], 'original_qid': sw['original_qid']},
            }
            f.write(json.dumps(out_row) + "\n")
            f.flush()
            n_done += 1
            if (i + 1) % 10 == 0:
                log.info("  [%d/%d] swap=%s gold=%.60s... (%.1fs)", i + 1, len(swaps),
                         sw['swap_entity'], gold, elapsed)
    log.info("Done: %d entries written to %s (skipped %d)", n_done, out_path, n_skip)


if __name__ == '__main__':
    main()
