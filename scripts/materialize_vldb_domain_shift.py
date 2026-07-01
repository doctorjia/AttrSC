"""Materialize VLDB domain-shift splits for DS1 experiments.

The CRAG Repeat v2 test rows do not store `domain` directly, but paraphrase and
hard-negative rows carry `src_qid`.  This script recovers domain from
warmup_620.jsonl and writes self-contained experiment directories that can be
fed to experiments.exp_v7_main.

Examples
--------
  python -m scripts.materialize_vldb_domain_shift \
    --data-dir cache/crag_repeat_v2 \
    --out-dir cache/crag_repeat_v2/domain_shift

  python -m scripts.materialize_vldb_domain_shift --include-pairwise
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Iterable

log = logging.getLogger("materialize_vldb_domain_shift")

DOMAINS = ("movie", "music", "open", "finance", "sports")
LOW_VOL_DOMAINS = {"movie", "music", "open"}
HIGH_VOL_DOMAINS = {"finance", "sports"}


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def warmup_domain(row: dict) -> str:
    return str((row.get("meta") or {}).get("domain") or "")


def source_domain(row: dict, qid_to_domain: dict[str, str]) -> str:
    src_qid = str(row.get("src_qid") or row.get("qid") or "")
    return qid_to_domain.get(src_qid, "")


def filter_base(rows: list[dict], keep: set[str]) -> list[dict]:
    return [r for r in rows if warmup_domain(r) in keep]


def filter_derived(rows: list[dict], keep: set[str], qid_to_domain: dict[str, str]) -> list[dict]:
    return [r for r in rows if source_domain(r, qid_to_domain) in keep]


def emit_variant(
    out_dir: Path,
    name: str,
    *,
    train_domains: set[str],
    test_domains: set[str],
    base_rows: list[dict],
    calib_para_rows: list[dict],
    calib_hn_rows: list[dict],
    test_para_rows: list[dict],
    test_hn_rows: list[dict],
    test_novel_rows: list[dict],
    qid_to_domain: dict[str, str],
) -> dict:
    variant_dir = out_dir / name
    warmup_base = filter_base(base_rows, train_domains)
    warmup_paras = filter_derived(calib_para_rows, train_domains, qid_to_domain)
    warmup_hn = filter_derived(calib_hn_rows, train_domains, qid_to_domain)
    test_para = filter_derived(test_para_rows, test_domains, qid_to_domain)
    test_hn = filter_derived(test_hn_rows, test_domains, qid_to_domain)
    test_novel = filter_derived(test_novel_rows, test_domains, qid_to_domain)

    counts = {
        "variant": name,
        "train_domains": sorted(train_domains),
        "test_domains": sorted(test_domains),
        "warmup_base": write_jsonl(variant_dir / "warmup_620.jsonl", warmup_base),
        "calib_paras": write_jsonl(variant_dir / "warmup" / "calibration_paras.jsonl", warmup_paras),
        "calib_hn": write_jsonl(variant_dir / "warmup" / "calibration_hn.jsonl", warmup_hn),
        "test_paraphrase": write_jsonl(variant_dir / "test" / "test_paraphrase.jsonl", test_para),
        "test_hn": write_jsonl(variant_dir / "test" / "test_hn.jsonl", test_hn),
        "test_novel": write_jsonl(variant_dir / "test" / "test_novel.jsonl", test_novel),
    }
    (variant_dir / "variant.json").write_text(json.dumps(counts, indent=2, ensure_ascii=False))
    return counts


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Materialize VLDB DS1 domain-shift splits")
    p.add_argument("--data-dir", default="cache/crag_repeat_v2")
    p.add_argument("--out-dir", default="cache/crag_repeat_v2/domain_shift")
    p.add_argument("--include-pairwise", action="store_true",
                   help="Also write the full 5x5 source-domain to target-domain matrix")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_rows = read_jsonl(data_dir / "warmup_620.jsonl")
    calib_para_rows = read_jsonl(data_dir / "warmup" / "calibration_paras.jsonl")
    calib_hn_rows = read_jsonl(data_dir / "warmup" / "calibration_hn.jsonl")
    test_para_rows = read_jsonl(data_dir / "test" / "test_paraphrase.jsonl")
    test_hn_rows = read_jsonl(data_dir / "test" / "test_hn.jsonl")
    test_novel_rows = read_jsonl(data_dir / "test" / "test_novel.jsonl")

    qid_to_domain = {str(r["qid"]): warmup_domain(r) for r in base_rows}
    domain_counts = Counter(qid_to_domain.values())
    missing = [d for d in DOMAINS if domain_counts[d] == 0]
    if missing:
        raise SystemExit(f"Missing expected warmup domains: {missing}")
    log.info("Warmup domains: %s", dict(domain_counts))

    manifest: list[dict] = []
    all_domains = set(DOMAINS)
    manifest.append(emit_variant(
        out_dir, "balanced_control",
        train_domains=all_domains, test_domains=all_domains,
        base_rows=base_rows, calib_para_rows=calib_para_rows, calib_hn_rows=calib_hn_rows,
        test_para_rows=test_para_rows, test_hn_rows=test_hn_rows, test_novel_rows=test_novel_rows,
        qid_to_domain=qid_to_domain,
    ))

    for domain in DOMAINS:
        manifest.append(emit_variant(
            out_dir, f"leaveout_{domain}_test_{domain}",
            train_domains=all_domains - {domain}, test_domains={domain},
            base_rows=base_rows, calib_para_rows=calib_para_rows, calib_hn_rows=calib_hn_rows,
            test_para_rows=test_para_rows, test_hn_rows=test_hn_rows, test_novel_rows=test_novel_rows,
            qid_to_domain=qid_to_domain,
        ))
        manifest.append(emit_variant(
            out_dir, f"indomain_{domain}",
            train_domains={domain}, test_domains={domain},
            base_rows=base_rows, calib_para_rows=calib_para_rows, calib_hn_rows=calib_hn_rows,
            test_para_rows=test_para_rows, test_hn_rows=test_hn_rows, test_novel_rows=test_novel_rows,
            qid_to_domain=qid_to_domain,
        ))

    manifest.append(emit_variant(
        out_dir, "lowvol_to_highvol",
        train_domains=set(LOW_VOL_DOMAINS), test_domains=set(HIGH_VOL_DOMAINS),
        base_rows=base_rows, calib_para_rows=calib_para_rows, calib_hn_rows=calib_hn_rows,
        test_para_rows=test_para_rows, test_hn_rows=test_hn_rows, test_novel_rows=test_novel_rows,
        qid_to_domain=qid_to_domain,
    ))

    if args.include_pairwise:
        for src in DOMAINS:
            for dst in DOMAINS:
                manifest.append(emit_variant(
                    out_dir, f"pair_{src}_to_{dst}",
                    train_domains={src}, test_domains={dst},
                    base_rows=base_rows, calib_para_rows=calib_para_rows, calib_hn_rows=calib_hn_rows,
                    test_para_rows=test_para_rows, test_hn_rows=test_hn_rows, test_novel_rows=test_novel_rows,
                    qid_to_domain=qid_to_domain,
                ))

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    log.info("Wrote %d variants under %s", len(manifest), out_dir)
    log.info("Manifest: %s", manifest_path)


if __name__ == "__main__":
    main()
