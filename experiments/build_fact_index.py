"""Offline script: extract facts from Loong financial chunks and build FactIndex.

Usage
-----
# With Loong document files (requires --doc-dir pointing to Loong financial/ folder):
python -m experiments.build_fact_index \\
    --doc-dir /path/to/Loong/data/financial \\
    --loong-jsonl datasets/Loong/data/loong.jsonl \\
    --level 2 --domain financial \\
    --extractor hybrid \\
    --llm-backend openai_compat --llm-model gpt-4.1-nano \\
    --llm-base-url https://api.openai.com/v1 \\
    --out results/fact_index/loong_financial_l2.json

# With synthetic data (for testing without real documents):
python -m experiments.build_fact_index --synthetic \\
    --out results/fact_index/synthetic.json

The output is a JSON file loadable via FactIndex.load(path).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Iterator

from attrhc.config import LLMConfig
from attrhc.llm.base import build_llm
from attrhc.retrieval.fact_extractor import HybridFactExtractor, LLMFactExtractor, extract_facts_regex
from attrhc.retrieval.fact_index import FactIndex
from attrhc.utils import ensure_dir

log = logging.getLogger("build_fact_index")


# ── Document loading ──────────────────────────────────────────────────────────

def load_loong_financial_docs(
    loong_jsonl: str,
    doc_dir: str,
    level: int = 2,
    domain: str = "financial",
) -> Iterator[tuple[str, str, str]]:
    """Yield (chunk_id, entity, text) from Loong financial documents.

    Parameters
    ----------
    loong_jsonl : path to loong.jsonl
    doc_dir     : path to the Loong financial/ document folder (txt files)
    level       : Loong level to filter (2 = Comparison)
    domain      : "financial" | "legal" | "paper"
    """
    import glob
    doc_dir_p = Path(doc_dir)

    with open(loong_jsonl) as f:
        records = [json.loads(l) for l in f
                   if json.loads(l).get("level") == level
                   and json.loads(l).get("type") == domain]

    seen: set[str] = set()
    for rec in records:
        for company_name in rec.get("doc", []):
            if company_name in seen:
                continue
            seen.add(company_name)

            # Loong financial files: *2024-{company_name}*.txt
            pattern = str(doc_dir_p / f"*2024-{company_name}*.txt")
            matches = glob.glob(pattern)
            if not matches:
                # Try without year prefix
                pattern2 = str(doc_dir_p / f"*{company_name}*.txt")
                matches = glob.glob(pattern2)
            if not matches:
                log.warning("No document found for company: %s", company_name)
                continue

            doc_path = matches[0]
            try:
                text = Path(doc_path).read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                log.warning("Failed to read %s: %s", doc_path, e)
                continue

            chunk_id = f"loong_fin_{company_name}"
            yield chunk_id, company_name, text


# ── Chunking ──────────────────────────────────────────────────────────────────

# Financial report section headers (Chinese)
_SECTION_HEADERS = re.compile(
    r"(资产负债表|利润表|现金流量表|股东权益变动表|主要财务指标|"
    r"Balance Sheet|Income Statement|Cash Flow Statement|"
    r"Profit and Loss|Financial Highlights)",
    re.IGNORECASE,
)


def chunk_financial_doc(
    chunk_id_prefix: str,
    entity: str,
    text: str,
    max_chars: int = 3000,
) -> list[tuple[str, str, str]]:
    """Split a financial report into section-level chunks.

    Returns list of (chunk_id, entity, chunk_text).
    """
    # Try section-based chunking first
    splits = _SECTION_HEADERS.split(text)
    if len(splits) > 2:
        chunks = []
        for i in range(0, len(splits) - 1, 2):
            header = splits[i + 1] if i + 1 < len(splits) else ""
            body = splits[i + 2] if i + 2 < len(splits) else splits[i + 1]
            chunk_text = header + "\n" + body
            cid = f"{chunk_id_prefix}__sec{i // 2}"
            chunks.append((cid, entity, chunk_text[:max_chars]))
        return chunks

    # Fallback: fixed-size chunks
    chunks = []
    for i in range(0, len(text), max_chars):
        cid = f"{chunk_id_prefix}__chunk{i // max_chars}"
        chunks.append((cid, entity, text[i: i + max_chars]))
    return chunks


# ── Synthetic dataset ─────────────────────────────────────────────────────────

SYNTHETIC_COMPANIES = [
    ("Alpha Corp",    100_000_000,  8_000_000, 500_000_000, 200_000_000, 30_000_000),
    ("Beta Ltd",      250_000_000, 20_000_000, 900_000_000, 400_000_000, 75_000_000),
    ("Gamma Inc",      80_000_000,  5_000_000, 300_000_000, 120_000_000, 15_000_000),
    ("Delta SA",      500_000_000, 45_000_000,1_500_000_000,600_000_000,150_000_000),
    ("Epsilon GmbH",  320_000_000, 28_000_000,1_100_000_000,450_000_000, 90_000_000),
    ("Zeta PLC",       60_000_000,  2_000_000, 200_000_000,  80_000_000,  8_000_000),
    ("Eta Holdings",  180_000_000, 14_000_000, 700_000_000, 300_000_000, 45_000_000),
    ("Theta Group",   420_000_000, 38_000_000,1_200_000_000,500_000_000,120_000_000),
    ("Iota Ventures",  45_000_000,  1_500_000, 150_000_000,  60_000_000,  5_000_000),
    ("Kappa Partners",280_000_000, 22_000_000, 950_000_000, 380_000_000, 80_000_000),
]
# Columns: revenue, net_profit, total_assets, total_liabilities, operating_cash_flow


def make_synthetic_chunk(company: str, revenue: float, net_profit: float,
                          total_assets: float, total_liabilities: float,
                          op_cash: float) -> str:
    return f"""\
《{company} Annual Report 2024》

Company: {company}
Fiscal Year: 2024

Income Statement:
  Total Revenue (total_revenue):   {revenue:,.0f} CNY
  Net Profit (net_profit):         {net_profit:,.0f} CNY
  Income Tax:                      {net_profit * 0.25:,.0f} CNY

Balance Sheet:
  Total Assets (total_assets):     {total_assets:,.0f} CNY
  Total Liabilities:               {total_liabilities:,.0f} CNY
  Shareholders Equity:             {total_assets - total_liabilities:,.0f} CNY

Cash Flow Statement:
  Operating Cash Flow:             {op_cash:,.0f} CNY
"""


def build_synthetic_index(out_path: Path) -> FactIndex:
    """Build a FactIndex from synthetic company data (no LLM needed)."""
    index = FactIndex()
    for row in SYNTHETIC_COMPANIES:
        company, revenue, net_profit, total_assets, total_liab, op_cash = row
        chunk_id = f"syn_{company.lower().replace(' ', '_')}"
        text = make_synthetic_chunk(company, revenue, net_profit, total_assets, total_liab, op_cash)
        facts = extract_facts_regex(chunk_id, company, text)
        # Supplement with known-correct facts (regex may miss some)
        from attrhc.retrieval.fact_extractor import Fact
        known = [
            Fact(chunk_id=chunk_id, entity=company, attribute_raw="Total Revenue",
                 attribute="total_revenue", value=revenue, unit="CNY", period="2024",
                 confidence=1.0, source_type="synthetic"),
            Fact(chunk_id=chunk_id, entity=company, attribute_raw="Net Profit",
                 attribute="net_profit", value=net_profit, unit="CNY", period="2024",
                 confidence=1.0, source_type="synthetic"),
            Fact(chunk_id=chunk_id, entity=company, attribute_raw="Total Assets",
                 attribute="total_assets", value=total_assets, unit="CNY", period="2024",
                 confidence=1.0, source_type="synthetic"),
            Fact(chunk_id=chunk_id, entity=company, attribute_raw="Total Liabilities",
                 attribute="total_liabilities", value=total_liab, unit="CNY", period="2024",
                 confidence=1.0, source_type="synthetic"),
            Fact(chunk_id=chunk_id, entity=company, attribute_raw="Operating Cash Flow",
                 attribute="operating_cash_flow", value=op_cash, unit="CNY", period="2024",
                 confidence=1.0, source_type="synthetic"),
        ]
        index.add_facts(facts + known)

    ensure_dir(out_path.parent)
    index.save(out_path)
    log.info("Synthetic index saved: %s (%d facts)", out_path, index.n_facts)
    return index


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true",
                   help="Build index from synthetic data (no real docs needed)")
    p.add_argument("--loong-jsonl", default="datasets/Loong/data/loong.jsonl")
    p.add_argument("--doc-dir",
                   help="Path to Loong financial/ document folder (txt files)")
    p.add_argument("--level",  type=int, default=2,
                   help="Loong level to process (2=Comparison)")
    p.add_argument("--domain", default="financial",
                   choices=["financial", "legal"])
    p.add_argument("--extractor", default="hybrid",
                   choices=["regex", "llm", "hybrid"])
    p.add_argument("--llm-backend",     default="openai_compat")
    p.add_argument("--llm-model",       default="gpt-4.1-nano")
    p.add_argument("--llm-base-url",    default="https://api.openai.com/v1")
    p.add_argument("--llm-api-key-env",    default="OPENAI_API_KEY")
    p.add_argument("--llm-max-new-tokens", type=int, default=2048,
                   help="Max output tokens for LLM extraction (default 2048)")
    p.add_argument("--max-chunk-chars",    type=int, default=3000)
    p.add_argument("--out", default="results/fact_index/loong_l2.json")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    out_path = Path(args.out)

    if args.synthetic:
        log.info("Building synthetic fact index...")
        index = build_synthetic_index(out_path)
        report = index.coverage_report()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if not args.doc_dir:
        log.error("--doc-dir is required unless --synthetic is set")
        sys.exit(1)

    # Build LLM for extraction
    llm = None
    if args.extractor in ("llm", "hybrid"):
        llm_cfg = LLMConfig(
            backend=args.llm_backend,
            model_id=args.llm_model,
            base_url=args.llm_base_url,
            api_key_env=args.llm_api_key_env,
            max_new_tokens=args.llm_max_new_tokens,
        )
        llm = build_llm(llm_cfg)

    extractor = (
        HybridFactExtractor(llm=llm) if args.extractor == "hybrid"
        else LLMFactExtractor(llm) if args.extractor == "llm"
        else None  # regex only
    )

    index = FactIndex()
    n_docs = 0

    for chunk_id, entity, text in load_loong_financial_docs(
        args.loong_jsonl, args.doc_dir, args.level, args.domain
    ):
        chunks = chunk_financial_doc(chunk_id, entity, text, args.max_chunk_chars)
        for cid, ent, ctext in chunks:
            if extractor is not None:
                facts = extractor.extract(cid, ent, ctext)
            else:
                facts = extract_facts_regex(cid, ent, ctext)
            index.add_facts(facts)
            log.debug("  %s: %d facts", cid, len(facts))
        n_docs += 1
        if n_docs % 10 == 0:
            log.info("Processed %d documents, %d facts so far", n_docs, index.n_facts)

    log.info("Total: %d documents, %d facts", n_docs, index.n_facts)
    ensure_dir(out_path.parent)
    index.save(out_path)

    report = index.coverage_report()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    log.info("Index saved to %s", out_path)


if __name__ == "__main__":
    main()
