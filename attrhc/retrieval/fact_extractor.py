"""Offline structured fact extraction from document chunks.

Extracts (entity, attribute, value, unit, period) tuples from text chunks
using an LLM with schema-constrained output. These facts are stored in a
FactIndex and used at query time to evaluate numerical constraints without
reading full chunk content.

Two extraction paths:
  - ``LLMFactExtractor``: general-purpose, works on any prose/table text
  - ``RegexFactExtractor``: fast heuristic for well-structured financial tables
    (CJK number patterns like "营业收入：12,345,678 元")
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

# ── Data types ─────────────────────────────────────────────────────────────────

@dataclass
class Fact:
    """One extracted (entity, attribute, value) triple from a chunk."""
    chunk_id: str
    entity: str
    attribute_raw: str          # exact text from the document
    attribute: str              # normalised canonical key (snake_case English)
    value: float                # numeric value (NaN for categorical facts)
    unit: str                   # "CNY" | "USD" | "%" | "count" | "unknown"
    period: str                 # "2024" | "2024-Q1" | "2023-H2" | "current" | ""
    confidence: float = 1.0    # extraction confidence [0,1]
    source_type: str = "text"  # "table" | "text" | "regex" | "categorical"
    raw_text: str = ""          # source sentence/cell (for debug)
    fact_type: str = "numerical"  # "numerical" | "categorical"
    value_text: str = ""          # text value for categorical facts

    def is_valid(self) -> bool:
        import math
        if self.fact_type == "categorical":
            return bool(self.value_text.strip())
        return not math.isnan(self.value)


# ── Attribute normalisation ────────────────────────────────────────────────────

# Canonical mapping: raw attribute name substring → canonical key
# Covers the most frequent Loong financial metrics.
_CANON_MAP: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(营业总收入|total.*revenue|operating.*revenue|总收入)", re.I), "total_revenue"),
    (re.compile(r"(净利润|net.*profit|net.*income)", re.I), "net_profit"),
    (re.compile(r"(营业总成本|total.*cost|operating.*cost|总成本)", re.I), "total_cost"),
    (re.compile(r"(资产总计|total.*asset|总资产)", re.I), "total_assets"),
    (re.compile(r"(负债合计|total.*liabilit|负债总计)", re.I), "total_liabilities"),
    (re.compile(r"(股东权益|stockholder.*equity|shareholders.*equity|归属.*母公司.*股东权益)", re.I), "shareholders_equity"),
    (re.compile(r"(经营活动现金流[入出]|operating.*cash.*flow|cash.*from.*operat)", re.I), "operating_cash_flow"),
    (re.compile(r"(货币资金|cash.*and.*cash.*equivalent|cash.*equivalent)", re.I), "cash_and_equivalents"),
    (re.compile(r"(应收账款|account.*receivable)", re.I), "accounts_receivable"),
    (re.compile(r"(存货|inventor)", re.I), "inventory"),
    (re.compile(r"(流动资产合计|total.*current.*asset|流动资产总计)", re.I), "total_current_assets"),
    (re.compile(r"(流动负债合计|total.*current.*liabilit)", re.I), "total_current_liabilities"),
    (re.compile(r"(资本公积|capital.*reserve|capital.*surplus)", re.I), "capital_reserve"),
    (re.compile(r"(未分配利润|retained.*earning|undistributed.*profit)", re.I), "retained_earnings"),
    (re.compile(r"(基本每股收益|basic.*eps|basic.*earning.*per.*share)", re.I), "basic_eps"),
    (re.compile(r"(稀释每股收益|diluted.*eps|diluted.*earning.*per.*share)", re.I), "diluted_eps"),
    (re.compile(r"(加权平均.*净资产收益率|weighted.*roe|return.*on.*equity)", re.I), "roe"),
    (re.compile(r"(所得税费用|income.*tax.*expense|税费)", re.I), "income_tax"),
    (re.compile(r"(税金及附加|tax.*surcharge)", re.I), "tax_surcharge"),
    (re.compile(r"(少数股东权益|minority.*interest|non.*controlling)", re.I), "minority_interest"),
    (re.compile(r"(应交税费|tax.*payable)", re.I), "taxes_payable"),
    (re.compile(r"(递延所得税.*负债|deferred.*tax.*liabilit)", re.I), "deferred_tax_liability"),
    (re.compile(r"(公允价值变动.*收益|fair.*value.*gain)", re.I), "fair_value_gain"),
    (re.compile(r"(交易性金融资产|trading.*financial.*asset)", re.I), "trading_financial_assets"),
    (re.compile(r"(非流动资产合计|total.*non.*current.*asset)", re.I), "total_non_current_assets"),
    (re.compile(r"(Total Shares Outstanding|总股本|流通股)", re.I), "total_shares_outstanding"),
    (re.compile(r"(Total.*Liabilit|Total Current Liabilit)", re.I), "total_liabilities"),
    (re.compile(r"(Total.*Asset)", re.I), "total_assets"),
    (re.compile(r"(Cash.*End.*Period|Cash.*Balance)", re.I), "cash_end_of_period"),
    (re.compile(r"(营业收入较上.*变化|revenue.*change|revenue.*growth)", re.I), "revenue_change_rate"),
    (re.compile(r"(支付.*职工.*现金|employee.*compensation.*paid|staff.*payment)", re.I), "staff_payment"),
    (re.compile(r"(收到.*税费返还|tax.*refund.*received)", re.I), "tax_refund_received"),
]


def normalise_attribute(raw: str) -> str:
    """Map a raw attribute string to a canonical snake_case key."""
    for pattern, canonical in _CANON_MAP:
        if pattern.search(raw):
            return canonical
    # Fallback: lowercase + underscore
    cleaned = re.sub(r"[^\w\s]", "", raw.lower().strip())
    return re.sub(r"\s+", "_", cleaned)[:64]


# ── Unit detection ─────────────────────────────────────────────────────────────

def _detect_unit(raw: str, context: str = "") -> str:
    combined = (raw + " " + context).lower()
    if re.search(r"(元|cny|rmb|人民币)", combined):
        return "CNY"
    if re.search(r"(\$|usd|dollar)", combined):
        return "USD"
    if re.search(r"(%|percent|百分|比率|率)", combined):
        return "%"
    if re.search(r"(share|股|件|个|次|条|名|家)", combined):
        return "count"
    return "unknown"


# ── Period extraction ──────────────────────────────────────────────────────────

_QTR_MAP = {"一": 1, "二": 2, "三": 3, "四": 4, "1": 1, "2": 2, "3": 3, "4": 4}


def _fmt_qtr(m: re.Match) -> str:
    q = _QTR_MAP.get(m.group(2), 1)
    return f"{m.group(1)}-Q{q}"


_PERIOD_PATTERNS = [
    (re.compile(r"(\d{4})年?第([一二三四1-4])季度"), _fmt_qtr),
    (re.compile(r"(\d{4})[-/]Q([1-4])"), lambda m: f"{m.group(1)}-Q{m.group(2)}"),
    (re.compile(r"(\d{4})年?上半年"), lambda m: f"{m.group(1)}-H1"),
    (re.compile(r"(\d{4})年?下半年"), lambda m: f"{m.group(1)}-H2"),
    (re.compile(r"(\d{4})年"), lambda m: m.group(1)),
]


def _extract_period(text: str) -> str:
    for pat, fmt in _PERIOD_PATTERNS:
        m = pat.search(text)
        if m:
            try:
                return fmt(m)
            except Exception:
                return m.group(0)
    return "current"


# ── Number parsing ─────────────────────────────────────────────────────────────

_NUM_SCALE = {"亿": 1e8, "万": 1e4, "千": 1e3, "百": 1e2, "million": 1e6, "billion": 1e9, "trillion": 1e12}


def _parse_number(s: str) -> float:
    """Parse Chinese/English number strings to float."""
    import math
    s = s.strip().replace(",", "").replace("，", "").replace(" ", "")
    if not s or s in ("-", "—", "N/A", "NA", "null"):
        return float("nan")
    # Handle scale words
    for word, scale in _NUM_SCALE.items():
        if word in s:
            s = s.replace(word, "")
            try:
                return float(s) * scale
            except ValueError:
                return float("nan")
    # Handle percentage
    if s.endswith("%"):
        try:
            return float(s[:-1])
        except ValueError:
            return float("nan")
    # Handle parenthesised negatives (accounting convention)
    if s.startswith("(") and s.endswith(")"):
        try:
            return -float(s[1:-1])
        except ValueError:
            return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


# ── Regex-based extractor ──────────────────────────────────────────────────────

# Pattern: "指标名称：数值 [unit]"  or table column-value pairs
_REGEX_FACT_PATTERNS = [
    # "营业总收入：12,345,678 元" or "Total Revenue: 12,345,678 CNY"
    re.compile(
        r"(?P<attr>[^：:\n]{2,30})[：:]\s*(?P<sign>[（(]?)(?P<num>[\d,，\s\.]+)(?P<sign2>[）)]?)\s*(?P<unit>亿?万?元|CNY|USD|RMB|\$|%)?",
        re.UNICODE,
    ),
]


def extract_facts_regex(chunk_id: str, entity: str, text: str) -> list[Fact]:
    """Fast heuristic extraction for structured Chinese financial text."""
    facts: list[Fact] = []
    period = _extract_period(text)

    for pat in _REGEX_FACT_PATTERNS:
        for m in pat.finditer(text):
            attr_raw = m.group("attr").strip()
            num_str = m.group("num").strip()
            unit_str = (m.group("unit") or "").strip()
            # Skip obvious non-metrics
            if len(attr_raw) < 2 or re.match(r"^\d", attr_raw):
                continue
            value = _parse_number(num_str)
            import math
            if math.isnan(value):
                continue
            # Negative if wrapped in 括号
            if m.group("sign") in ("(", "（"):
                value = -value
            unit = _detect_unit(unit_str, attr_raw)
            canonical = normalise_attribute(attr_raw)
            facts.append(Fact(
                chunk_id=chunk_id,
                entity=entity,
                attribute_raw=attr_raw,
                attribute=canonical,
                value=value,
                unit=unit,
                period=period,
                confidence=0.7,
                source_type="regex",
                raw_text=m.group(0)[:120],
            ))
    return facts


# ── LLM-based extractor ────────────────────────────────────────────────────────

_EXTRACTION_SYSTEM = """\
You are a structured information extractor for financial and legal documents.
Extract numerical facts from the provided document chunk.

For each fact output a JSON object with these fields:
  entity        : string — the company name, case ID, or subject
  attribute_raw : string — the exact field name as it appears in the document
  value         : number — the numeric value (no commas, no units)
  unit          : string — one of "CNY", "USD", "%", "count", or "unknown"
  period        : string — fiscal period, e.g. "2024", "2024-Q1", "2023-H2", or "current"
  confidence    : float 0-1 — how confident you are in the extraction

Rules:
- Only extract facts with explicit numeric values (not "increased" without a value).
- For amounts in 万元, multiply by 10000 and set unit="CNY".
- For amounts in 亿元, multiply by 100000000 and set unit="CNY".
- Values in parentheses "()" or "（）" are negative.
- If the document does not contain numeric facts, return an empty array.

Output format: {"facts": [...]}
"""

_EXTRACTION_USER_TMPL = """\
Document chunk (entity: {entity}):
---
{text}
---

Extract all numerical facts as JSON."""


class LLMFactExtractor:
    """Extract structured facts from chunks using an LLM backend."""

    def __init__(self, llm, max_chunk_tokens: int = 2000) -> None:
        self._llm = llm
        self._max_chunk_tokens = max_chunk_tokens

    @staticmethod
    def _parse_json(text: str) -> dict:
        """Robust JSON parser: strips fences, think-blocks, trailing commas.

        Falls back to extracting individual fact objects when the overall
        JSON array is malformed (e.g. truncated or mid-content format error).
        """
        # Remove <think>...</think> blocks (reasoning models)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        # Strip markdown fences
        m = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.S)
        if m:
            text = m.group(1)
        else:
            # Try to find outermost { } or [ ]
            for start_ch, end_ch in [('{', '}'), ('[', ']')]:
                s = text.find(start_ch)
                e = text.rfind(end_ch)
                if s != -1 and e > s:
                    text = text[s:e + 1]
                    break
        # Remove trailing commas before ] or } (common LLM mistake)
        text = re.sub(r",\s*([}\]])", r"\1", text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Final fallback: extract individual fact objects one by one.
        # Handles mid-array formatting errors or truncated output.
        objects = re.findall(r'\{[^{}]+\}', text)
        if objects:
            facts_list = []
            for obj in objects:
                obj = re.sub(r",\s*([}\]])", r"\1", obj)
                try:
                    facts_list.append(json.loads(obj))
                except Exception:
                    continue
            return {"facts": facts_list}

        return {"facts": []}

    def extract(self, chunk_id: str, entity: str, text: str) -> list[Fact]:
        # Truncate extremely long chunks
        text_trunc = text[: self._max_chunk_tokens * 4]  # rough char estimate
        prompt = _EXTRACTION_USER_TMPL.format(entity=entity, text=text_trunc)
        try:
            resp = self._llm.generate(prompt, system=_EXTRACTION_SYSTEM, json_mode=True)
            raw = self._parse_json(resp.text)
        except Exception as e:
            log.warning("fact extraction failed for chunk %s: %s", chunk_id, e)
            return []

        facts: list[Fact] = []
        period_from_text = _extract_period(text)
        for d in raw.get("facts", []):
            try:
                try:
                    value = float(d.get("value", float("nan")))
                except (TypeError, ValueError):
                    continue
                import math
                if math.isnan(value):
                    continue
                attr_raw = str(d.get("attribute_raw", ""))
                facts.append(Fact(
                    chunk_id=chunk_id,
                    entity=str(d.get("entity", entity)),
                    attribute_raw=attr_raw,
                    attribute=normalise_attribute(attr_raw),
                    value=value,
                    unit=str(d.get("unit", "unknown")),
                    period=str(d.get("period", period_from_text)),
                    confidence=float(d.get("confidence", 0.9)),
                    source_type="llm",
                    raw_text="",
                ))
            except Exception:
                continue
        return facts

    def extract_batch(
        self,
        items: list[tuple[str, str, str]],  # (chunk_id, entity, text)
    ) -> dict[str, list[Fact]]:
        """Extract facts for multiple chunks; returns {chunk_id: [Fact, ...]}."""
        result: dict[str, list[Fact]] = {}
        for chunk_id, entity, text in items:
            result[chunk_id] = self.extract(chunk_id, entity, text)
        return result


# ── CJK legal categorical extractor ───────────────────────────────────────────

_CASE_TYPE_PATTERNS = [
    re.compile(r"案由[：:]\s*(.+?)(?:\n|$)", re.UNICODE),
    re.compile(r"案件类型[：:]\s*(.+?)(?:\n|$)", re.UNICODE),
]


class CJKLegalExtractor:
    """Extract case-type categorical facts from Chinese legal documents."""

    def extract(self, chunk_id: str, entity: str, text: str) -> list[Fact]:
        facts: list[Fact] = []
        for pat in _CASE_TYPE_PATTERNS:
            for m in pat.finditer(text):
                value_text = m.group(1).strip()
                if not value_text:
                    continue
                facts.append(Fact(
                    chunk_id=chunk_id,
                    entity=entity,
                    attribute_raw="案由",
                    attribute="case_type",
                    value=float("nan"),
                    unit="",
                    period="",
                    confidence=0.9,
                    source_type="categorical",
                    raw_text=m.group(0)[:120],
                    fact_type="categorical",
                    value_text=value_text,
                ))
        return facts


# ── Hybrid extractor (regex first, LLM fallback) ──────────────────────────────

class HybridFactExtractor:
    """Run regex + CJK legal extraction first; fall back to LLM for sparse results."""

    def __init__(self, llm=None, min_facts: int = 3) -> None:
        self._llm_extractor = LLMFactExtractor(llm) if llm is not None else None
        self._legal_extractor = CJKLegalExtractor()
        self._min_facts = min_facts

    def extract(self, chunk_id: str, entity: str, text: str) -> list[Fact]:
        facts = extract_facts_regex(chunk_id, entity, text)
        facts += self._legal_extractor.extract(chunk_id, entity, text)
        if len(facts) < self._min_facts and self._llm_extractor is not None:
            llm_facts = self._llm_extractor.extract(chunk_id, entity, text)
            llm_attrs = {f.attribute for f in llm_facts}
            extra = [f for f in facts if f.attribute not in llm_attrs]
            facts = llm_facts + extra
        return facts
