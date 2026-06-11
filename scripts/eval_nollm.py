#!/usr/bin/env python3
"""Fast no-LLM eval: compute hit_rate / FP_rate / EHR purely from cache lookup.

Skips LLM answer generation entirely — only measures whether the cache
correctly hits paraphrases and correctly misses hard-negatives.

Usage:
    python scripts/eval_nollm.py \
        --warmup   cache/crag_balanced/warmup_200.jsonl \
        --para     cache/crag_balanced_v2/test/test_paraphrase.jsonl \
        --hn       cache/crag_balanced_v2/test/test_hn.jsonl \
        --novel    cache/crag_balanced_v2/test/test_novel.jsonl \
        --v7hn     cache/crag_balanced/v7_test.jsonl \
        [--threshold 0.85] [--tag "v5b"]
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from attrhc.cache.attrhc import AttrHC
from attrhc.cache.entry import CacheEntry
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.text_encoder import TextEncoder

# ── Config ──────────────────────────────────────────────────────────────────
ENCODER_MODEL = "BAAI/bge-base-en-v1.5"


def build_encoder():
    return TextEncoder(model_name=ENCODER_MODEL)


def build_entry(query: str, answer: str, q_emb, decomp) -> CacheEntry:
    return CacheEntry(
        query=query,
        answer=answer,
        query_embedding=q_emb,
        confidence=0.9,
        content_tokens=set(decomp.content_tokens),
    )


def load_warmup(path: str, enc: TextEncoder, decomp: RuleBasedDecomposer):
    cache = AttrHC(max_capacity=500)
    rows = []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            q = ex.get("question") or ex.get("q", "")
            if "answers" in ex:
                a = (ex["answers"] or [""])[0]
            else:
                a = ex.get("answer", "")
            qid = ex.get("qid", q[:40])
            if q:
                rows.append((qid, q, a))

    # Batch encode
    queries = [r[1] for r in rows]
    all_embs = enc.encode(queries)

    entries_by_qid: dict[str, CacheEntry] = {}
    for (qid, q, a), q_emb in zip(rows, all_embs):
        d = decomp(q)
        entry = build_entry(q, a, q_emb, d)
        cache.insert(entry)
        entries_by_qid[qid] = entry
    return cache, entries_by_qid



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup",    default="cache/crag_balanced/warmup_200.jsonl")
    ap.add_argument("--para",      default="cache/crag_balanced_v2/test/test_paraphrase.jsonl")
    ap.add_argument("--hn",        default="cache/crag_balanced_v2/test/test_hn.jsonl")
    ap.add_argument("--novel",     default="cache/crag_balanced_v2/test/test_novel.jsonl")
    ap.add_argument("--v7hn",      default="cache/crag_balanced/v7_test.jsonl")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--tag",       default="")
    args = ap.parse_args()

    print(f"Loading encoder…", flush=True)
    t0 = time.time()
    enc = build_encoder()
    decomp = RuleBasedDecomposer()
    print(f"  done ({time.time()-t0:.1f}s)", flush=True)

    print("Loading warmup cache…", flush=True)
    t1 = time.time()
    cache, _ = load_warmup(args.warmup, enc, decomp)
    print(f"  {len(cache.entries)} entries ({time.time()-t1:.1f}s)", flush=True)

    results: dict[str, dict] = {}

    # ── Evaluate each stratum ────────────────────────────────────────────────
    strata = [
        ("paraphrase", args.para,  "q",        False),  # should HIT
        ("hard_neg",   args.hn,    "q",        True),   # should MISS
        ("novel",      args.novel, "question", True),   # should MISS
        ("high_cos_hn",args.v7hn,  "question", True),   # should MISS
    ]

    for label, path, qfield, should_miss in strata:
        if not path or not Path(path).exists():
            print(f"  [{label}] SKIP (file not found: {path})")
            continue
        t2 = time.time()
        queries = []
        with open(path) as f:
            for line in f:
                ex = json.loads(line)
                q = ex.get(qfield) or ex.get("q") or ex.get("question", "")
                if q:
                    queries.append(q)

        # Batch encode all queries at once (much faster than one-by-one)
        print(f"  [{label:12s}] encoding {len(queries)} queries…", end=" ", flush=True)
        all_embs = enc.encode(queries)  # shape: (N, dim)
        all_decomps = [decomp(q) for q in queries]
        hits = 0
        for q, q_emb, d in zip(queries, all_embs, all_decomps):
            result = cache.lookup_two_tier(
                d.sub_goals, q_emb,
                cosine_threshold=args.threshold,
                test_content_tokens=set(d.content_tokens),
            )
            if result.state.value == "all":
                hits += 1
        total = len(queries)
        hit_rate = hits / total if total else 0.0
        fp_rate  = hit_rate if should_miss else 0.0
        elapsed  = time.time() - t2
        results[label] = {"n": total, "hits": hits, "hit_rate": hit_rate, "fp_rate": fp_rate}
        print(f"n={total:4d}  hits={hits:4d}  hit_rate={hit_rate:.3f}  "
              f"{'FP' if should_miss else 'TP'}_rate={hit_rate:.3f}  ({elapsed:.1f}s)")

    # ── EHR ─────────────────────────────────────────────────────────────────
    # EHR = (2 × paraphrase_hits - total_hits) / N_total
    # where total_hits = paraphrase_hits + hn_hits + novel_hits + high_cos_hn_hits
    para   = results.get("paraphrase",   {})
    hn     = results.get("hard_neg",     {})
    novel  = results.get("novel",        {})
    hchn   = results.get("high_cos_hn",  {})

    para_hits   = para.get("hits", 0)
    total_hits  = (para_hits + hn.get("hits",0) + novel.get("hits",0) + hchn.get("hits",0))
    n_total     = (para.get("n",0) + hn.get("n",0) + novel.get("n",0) + hchn.get("n",0))
    ehr = (2 * para_hits - total_hits) / n_total if n_total else 0.0

    tag = f"[{args.tag}] " if args.tag else ""
    print(f"\n{tag}EHR = (2×{para_hits} - {total_hits}) / {n_total} = {ehr:+.4f}")
    print(f"{tag}  para hit_rate  = {para.get('hit_rate',0):.3f}")
    print(f"{tag}  hchn FP_rate   = {hchn.get('fp_rate',0):.3f}")
    print(f"{tag}  hn   FP_rate   = {hn.get('fp_rate',0):.3f}")
    print(f"  (pred2 baseline: EHR=0.1603, para=0.953, hchn_FP=0.883)")
    print(f"  (gate_abcd:      EHR=0.0472, para=0.398, hchn_FP=0.881)")


if __name__ == "__main__":
    main()
