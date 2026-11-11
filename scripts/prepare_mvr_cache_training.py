#!/usr/bin/env python
"""Prepare source-only, group-disjoint splitter data; target text is used only for decontamination."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pyarrow as pa
import pyarrow.parquet as pq
from baseline.mvr_cache.common import sha256, write_json


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", re.sub(r"^\s*>\s*", "", text))).strip().casefold()


def lexical_key(text):
    return re.sub(r"[^\w]", "", normalize(text))


def select_rows(groups, limit, rng):
    names = sorted(groups)
    rng.shuffle(names)
    selected = []
    for label in names:
        values = list(groups[label])
        rng.shuffle(values)
        # Keep whole groups with at least two prompts; no singleton training positives.
        if len(values) >= 2 and len(selected) + 2 <= limit:
            selected.extend(values[:min(len(values), max(2, min(8, limit-len(selected))))])
    if len(selected) < min(limit, 100):
        raise ValueError("Insufficient non-singleton source groups")
    return selected[:limit]


def make_pairs(rows, count, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[int(row["ID_Set"])].append(row)
    labels = sorted(groups)
    pairs = []
    # Validation/test labels are fixed and balanced. This is a source diagnostic,
    # not an estimate of the target streaming prior.
    for i in range(count):
        label = rng.choice(labels)
        a = rng.choice(groups[label])
        if i % 2 == 0:
            options = [b for b in groups[label] if b["prompt"] != a["prompt"]]
            if not options:
                raise ValueError("Pair group needs two distinct prompts")
            b = rng.choice(options)
        else:
            other = rng.choice([x for x in labels if x != label])
            b = rng.choice(groups[other])
        pairs.append({"sentence_1": a["prompt"], "sentence_2": b["prompt"],
                      "correct": int(i % 2 == 0)})
    rng.shuffle(pairs)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/mvr_cache_training")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    source = ROOT / "data/vCache_SemBenchmarkLmArena/train.parquet"
    target = ROOT / "data/AnswerReuse-Arena/train.parquet"
    rows = pq.read_table(source, columns=["id", "prompt", "ID_Set"]).to_pylist()
    target_texts = pq.read_table(target, columns=["prompt"])["prompt"].to_pylist()
    keys = {normalize(t) for t in target_texts}
    lexical = {lexical_key(t) for t in target_texts}
    exact_rows = [r for r in rows if normalize(r["prompt"]) in keys]
    blocked = {r["ID_Set"] for r in rows if lexical_key(r["prompt"]) in lexical}
    prompt_labels = defaultdict(set)
    for r in rows:
        prompt_labels[normalize(r["prompt"])].add(r["ID_Set"])
    conflicts = {k for k, labels in prompt_labels.items() if len(labels) > 1}
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = normalize(row["prompt"])
        if row["ID_Set"] in blocked or key in conflicts or key in seen:
            continue
        seen.add(key)
        groups[row["ID_Set"]].append(row)
    groups = {label: values for label, values in groups.items() if len(values) >= 2}
    labels = sorted(groups)
    rng = random.Random(2026)
    rng.shuffle(labels)
    n = len(labels)
    cuts = [labels[:int(0.8*n)], labels[int(0.8*n):int(0.9*n)], labels[int(0.9*n):]]
    chosen = {}
    args.out.mkdir(parents=True)
    for name, label_list, limit in zip(["train", "val", "test"], cuts, [10000, 1000, 1000]):
        selected = select_rows({k: groups[k] for k in label_list}, limit, rng)
        chosen[name] = selected
        pq.write_table(pa.Table.from_pylist(selected), args.out / f"{name}.parquet")
        if name != "train":
            write_json(args.out / f"{name}_pairs.json", make_pairs(selected, 2000, rng))
    # Small source-only pilot. All pilot queries belong to their final source split.
    small = defaultdict(list)
    for row in chosen["train"]:
        small[row["ID_Set"]].append(row)
    pilot = select_rows(small, 128, random.Random(2026))
    pq.write_table(pa.Table.from_pylist(pilot), args.out / "pilot_train.parquet")
    pairs = json.loads((args.out / "val_pairs.json").read_text())
    write_json(args.out / "pilot_val_pairs.json", pairs[:64])
    split_keys = {s: {normalize(r["prompt"]) for r in rr} for s, rr in chosen.items()}
    split_lexical = {s: {lexical_key(r["prompt"]) for r in rr} for s, rr in chosen.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not split_keys[a] & split_keys[b]
        assert not split_lexical[a] & split_lexical[b]
    assert not set.union(*split_keys.values()) & keys
    write_json(args.out / "manifest.json", {
        "seed": 2026, "source": str(source), "source_sha256": sha256(source),
        "target_text_decontamination_only": str(target), "target_sha256": sha256(target),
        "exact_normalized_overlap_rows": len(exact_rows), "excluded_groups": sorted(blocked),
        "conflicting_normalized_prompts_removed": len(conflicts),
        "near_duplicate_check": "NFKC, casefold, leading quote, whitespace, punctuation-insensitive exact keys",
        "near_duplicate_limitation": "Lexical screening; does not guarantee absence of semantic paraphrases",
        "split_unit": "complete source ID_Set group before prompt subsampling",
        "label_source": "source SemBenchmark equivalence-group IDs; no target labels used",
        "splits": {s: {"rows": len(rr), "groups": len({r['ID_Set'] for r in rr}),
                       "group_ids": sorted({r['ID_Set'] for r in rr})} for s, rr in chosen.items()},
        "files": {p.name: sha256(p) for p in sorted(args.out.iterdir()) if p.is_file()},
    })
    print(json.dumps({s: len(r) for s, r in chosen.items()}))


if __name__ == "__main__":
    main()
