"""Tests for CARA unified constraint framework."""
import math
import pytest
from attrhc.retrieval.fact_extractor import Fact


def _num_fact(**kw) -> Fact:
    defaults = dict(chunk_id="c1", entity="A", attribute_raw="x",
                    attribute="total_revenue", value=1_000_000.0,
                    unit="CNY", period="2024")
    defaults.update(kw)
    return Fact(**defaults)


def _cat_fact(**kw) -> Fact:
    defaults = dict(chunk_id="c1", entity="Doc1", attribute_raw="案由",
                    attribute="case_type", value=float("nan"),
                    unit="", period="", fact_type="categorical",
                    value_text="行政行为-行政登记")
    defaults.update(kw)
    return Fact(**defaults)


def test_numerical_fact_valid():
    assert _num_fact().is_valid()


def test_numerical_fact_nan_invalid():
    assert not _num_fact(value=float("nan")).is_valid()


def test_categorical_fact_valid():
    assert _cat_fact().is_valid()


def test_categorical_fact_empty_text_invalid():
    assert not _cat_fact(value_text="").is_valid()


def test_fact_default_fact_type_is_numerical():
    f = _num_fact()
    assert f.fact_type == "numerical"
    assert f.value_text == ""


from attrhc.retrieval.fact_index import ConstraintSpec


def test_constraint_spec_lookup():
    spec = ConstraintSpec(attribute="case_type", operator="lookup",
                          lookup_value="行政行为-行政登记")
    assert spec.is_lookup()
    assert not spec.is_threshold()
    assert not spec.is_partition()
    assert not spec.is_categorical()


def test_constraint_spec_partition():
    spec = ConstraintSpec(
        attribute="total_assets", operator="partition",
        partition_boundaries=[("高", 1e9), ("中", 5e8), ("低", 0.0)]
    )
    assert spec.is_partition()
    assert len(spec.partition_boundaries) == 3


def test_constraint_spec_categorical():
    spec = ConstraintSpec(
        attribute="case_type", operator="categorical",
        target_categories=["行政行为-行政登记", "执行案由-刑事"]
    )
    assert spec.is_categorical()
    assert "行政行为-行政登记" in spec.target_categories


def test_existing_operators_unchanged():
    spec = ConstraintSpec(attribute="total_revenue", operator="max")
    assert spec.is_comparative()
    spec2 = ConstraintSpec(attribute="total_revenue", operator=">=", threshold=1e8)
    assert spec2.is_threshold()


from attrhc.retrieval.fact_index import FactIndex


def _make_index_with_cats():
    idx = FactIndex()
    from attrhc.retrieval.fact_extractor import Fact
    idx.add_facts([
        Fact(chunk_id="c1", entity="Doc1", attribute_raw="案由", attribute="case_type",
             value=float("nan"), unit="", period="", fact_type="categorical",
             value_text="行政行为-行政登记"),
        Fact(chunk_id="c2", entity="Doc2", attribute_raw="案由", attribute="case_type",
             value=float("nan"), unit="", period="", fact_type="categorical",
             value_text="执行案由-刑事"),
        Fact(chunk_id="c3", entity="Doc3", attribute_raw="案由", attribute="case_type",
             value=float("nan"), unit="", period="", fact_type="categorical",
             value_text="合同纠纷"),
    ])
    return idx


def test_add_categorical_facts_counted():
    idx = _make_index_with_cats()
    assert idx.n_facts == 3


def test_query_lookup_match():
    idx = _make_index_with_cats()
    results = idx.query_lookup("case_type", "行政行为-行政登记")
    assert len(results) == 1
    assert results[0].chunk_id == "c1"


def test_query_lookup_no_match():
    idx = _make_index_with_cats()
    assert idx.query_lookup("case_type", "不存在的案由") == []


def test_query_categorical_returns_matching_groups():
    idx = _make_index_with_cats()
    result = idx.query_categorical("case_type", ["行政行为-行政登记", "执行案由-刑事"])
    assert set(result.keys()) == {"行政行为-行政登记", "执行案由-刑事"}
    assert result["行政行为-行政登记"][0].chunk_id == "c1"
    assert result["执行案由-刑事"][0].chunk_id == "c2"


def test_query_categorical_missing_category_omitted():
    idx = _make_index_with_cats()
    result = idx.query_categorical("case_type", ["行政行为-行政登记", "不存在"])
    assert "不存在" not in result


def test_query_partition_assigns_buckets():
    from attrhc.retrieval.fact_extractor import Fact
    idx = FactIndex()
    idx.add_facts([
        Fact(chunk_id="c1", entity="A", attribute_raw="x", attribute="total_assets",
             value=2e9, unit="CNY", period="2024"),
        Fact(chunk_id="c2", entity="B", attribute_raw="x", attribute="total_assets",
             value=7e8, unit="CNY", period="2024"),
        Fact(chunk_id="c3", entity="C", attribute_raw="x", attribute="total_assets",
             value=1e8, unit="CNY", period="2024"),
    ])
    buckets = idx.query_partition("total_assets",
                                  [("高", 1e9), ("中", 5e8), ("低", 0.0)])
    assert buckets["高"][0].chunk_id == "c1"
    assert buckets["中"][0].chunk_id == "c2"
    assert buckets["低"][0].chunk_id == "c3"


def test_query_partition_empty_bucket_absent():
    from attrhc.retrieval.fact_extractor import Fact
    idx = FactIndex()
    idx.add_facts([
        Fact(chunk_id="c1", entity="A", attribute_raw="x", attribute="revenue",
             value=5e9, unit="CNY", period="2024"),
    ])
    buckets = idx.query_partition("revenue", [("高", 1e9), ("中", 5e8), ("低", 0.0)])
    assert "高" in buckets
    assert "中" not in buckets
    assert "低" not in buckets


def test_phi_meta_lookup_match():
    idx = _make_index_with_cats()
    spec = ConstraintSpec(attribute="case_type", operator="lookup",
                          lookup_value="行政行为-行政登记")
    assert idx.phi_meta("c1", spec) == 1.0
    assert idx.phi_meta("c2", spec) == 0.0


def test_phi_meta_lookup_unknown_chunk():
    idx = _make_index_with_cats()
    spec = ConstraintSpec(attribute="case_type", operator="lookup",
                          lookup_value="行政行为-行政登记")
    assert idx.phi_meta("c_unknown", spec) == 0.5


def test_phi_meta_categorical_match():
    idx = _make_index_with_cats()
    spec = ConstraintSpec(attribute="case_type", operator="categorical",
                          target_categories=["行政行为-行政登记"])
    assert idx.phi_meta("c1", spec) == 1.0
    assert idx.phi_meta("c2", spec) == 0.0


def test_phi_meta_partition_hit():
    from attrhc.retrieval.fact_extractor import Fact
    idx = FactIndex()
    idx.add_facts([
        Fact(chunk_id="c1", entity="A", attribute_raw="x", attribute="total_assets",
             value=2e9, unit="CNY", period="2024"),
    ])
    spec = ConstraintSpec(attribute="total_assets", operator="partition",
                          partition_boundaries=[("高", 1e9), ("低", 0.0)])
    assert idx.phi_meta("c1", spec) == 1.0


def test_phi_meta_partition_miss():
    idx = FactIndex()
    spec = ConstraintSpec(attribute="total_assets", operator="partition",
                          partition_boundaries=[("高", 1e9), ("低", 0.0)])
    assert idx.phi_meta("c_missing", spec) == 0.5


from attrhc.retrieval.fact_extractor import CJKLegalExtractor


def test_cjk_legal_extractor_finds_case_type():
    ext = CJKLegalExtractor()
    text = "案件名称：某某合同纠纷案\n案由：合同，无因管理，不当得利纠纷\n当事人：张某"
    facts = ext.extract("chunk1", "Doc1", text)
    assert len(facts) == 1
    f = facts[0]
    assert f.fact_type == "categorical"
    assert f.attribute == "case_type"
    assert "合同" in f.value_text
    assert f.chunk_id == "chunk1"
    assert f.entity == "Doc1"


def test_cjk_legal_extractor_no_match_returns_empty():
    ext = CJKLegalExtractor()
    text = "这是一份没有案由信息的普通文本。"
    assert ext.extract("c1", "E1", text) == []


def test_cjk_legal_extractor_colon_variant():
    ext = CJKLegalExtractor()
    text = "案由:行政行为-行政登记"
    facts = ext.extract("c1", "E1", text)
    assert facts and facts[0].value_text == "行政行为-行政登记"


from attrhc.retrieval.constraint_retriever import parse_constraint_regex


def test_parse_lookup_chinese():
    spec = parse_constraint_regex("银河电子的'交易性金融资产'是多少？")
    assert spec is not None
    assert spec.operator == "lookup"
    assert spec.attribute == "trading_financial_assets"


def test_parse_lookup_english():
    spec = parse_constraint_regex("What is the Basic Earnings Per Share of Alpha Corp?")
    assert spec is not None
    assert spec.operator == "lookup"


def test_parse_partition():
    spec = parse_constraint_regex(
        "请按照'total_assets'将公司分组：高（10亿以上），中（5亿以上），低（5亿以下）"
    )
    assert spec is not None
    assert spec.operator == "partition"
    assert len(spec.partition_boundaries) >= 2


def test_parse_categorical():
    spec = parse_constraint_regex(
        "按照'行政行为-行政登记''执行案由-刑事'这2种案由对判决文书进行分类"
    )
    assert spec is not None
    assert spec.operator == "categorical"
    assert "行政行为-行政登记" in spec.target_categories
    assert "执行案由-刑事" in spec.target_categories


def test_existing_max_min_unchanged():
    spec = parse_constraint_regex("请回答'营业总收入'最高的公司是哪一个？")
    assert spec is not None
    assert spec.operator == "max"
