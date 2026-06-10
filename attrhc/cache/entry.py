"""Cache entry data structures (PDF slide 15).

A CacheEntry C stores:
- attribute buckets keyed by AttrType (entity/category/time/numeric/geo) plus a
  raw textual bucket for unparsed sub-goals
- evidence pointers I(C) into the content database
- the textual answer / response a_C
- the 4-dim static feature vector phi(C) = (r, c, b, e):
    r = recency (exp decay over time since last hit)
    c = confidence (EWMA-updated by evaluator feedback)
    b = breadth (#distinct attribute types covered, normalized)
    e = evidence richness (#evidence docs, log-normalized)
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..decompose.schema import AttrType
from .online_learner_v8 import _SignalLearner


@dataclass
class AttrPayload:
    """One concrete attribute value attached to a cache entry."""

    value: Any
    embedding: np.ndarray  # type-specific vector (text/time/numeric/geo)
    raw_text: str = ""

    def __post_init__(self) -> None:
        if self.embedding is not None:
            self.embedding = np.asarray(self.embedding, dtype=np.float32)


@dataclass
class AttributeBucket:
    """Per-type collection of attribute payloads attached to one cache entry."""

    attr_type: AttrType
    payloads: list[AttrPayload] = field(default_factory=list)

    def add(self, payload: AttrPayload) -> None:
        self.payloads.append(payload)

    def matrix(self) -> np.ndarray:
        if not self.payloads:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([p.embedding for p in self.payloads])


@dataclass
class CacheEntry:
    """Single cached question-answer with attribute decomposition + evidence."""

    query: str
    answer: str
    query_embedding: np.ndarray
    buckets: dict[AttrType, AttributeBucket] = field(default_factory=dict)
    evidence_ids: list[str] = field(default_factory=list)  # I(C)
    created_at: float = field(default_factory=time.time)
    last_hit_at: float = field(default_factory=time.time)
    hit_count: int = 0
    confidence: float = 0.7  # EWMA-updated; seed value
    answer_embedding: np.ndarray | None = None  # encoded answer text; set at write-back
    # v7-main redesign: priority hint for eviction.
    # 'original' = a user-injected warmup query (high priority, evict last)
    # 'derived' = paraphrase / hard_neg / LLM-generated (low priority, evict first)
    # Default 'derived' is conservative — a derivation that *wasn't* explicitly
    # marked gets no eviction privilege.
    priority: str = "derived"
    # v2 fields for per-type φ computation
    time_ranges: list[tuple[float, float]] = field(default_factory=list)  # Unix ts pairs
    numeric_vals: list[float] = field(default_factory=list)  # raw numeric values
    answer_token_len: int = 0  # for Set-Cover cost
    # v2: lemmatized content tokens (NOUN/PROPN/VERB/ADJ minus stopwords).
    # Used by hard gate's noun-overlap Jaccard check to compare warmup vs
    # test query when typed-attribute extraction is sparse.  Independent
    # of sub_goals — kept here as a flat set for O(1) lookup.
    content_tokens: set[str] = field(default_factory=set)
    # Structural op class detected at insert time (matches Op enum values).
    # "lookup" = default fact retrieval; "ranking" = superlative/ordinal
    # ("first", "most recent", etc.); "comparison" = explicit comparison
    # ("more than", "A or B"); "aggregation" = counting ("how many").
    # Used by tau_v5 Ψ_struct to detect structural mismatch between entry and query.
    query_op: str = "lookup"
    # Predicate lemma extracted from the warmup query via spaCy dep parse.
    # ROOT verb lemma for active/passive constructions (e.g. "direct", "star",
    # "write", "bear", "release"); empty string when the ROOT is a copula
    # ("be"/"have") and no content verb is present.
    # Used by hard gate predicate check: if both entry and query have a
    # non-empty predicate and they differ, the entry is rejected.
    predicate: str = ""
    # True when the warmup query contained a deictic (utterance-time-relative)
    # temporal expression ("last week", "current", "yesterday", etc.).
    # Such entries are time-sensitive and must never be served from cache;
    # Check 7 in _passes_hard_gate rejects any lookup against them.
    has_deictic: bool = False
    # Polar-vocabulary tokens committed by the warmup query (first/last,
    # born/died, revenue/income, home/away, etc.).  If the test query commits
    # to a DIFFERENT member of the same polar pair, the cached answer is
    # categorically wrong — Category D + B gate in _passes_hard_gate.
    # See rule_based.extract_polar_tokens / _polar_tokens_conflict.
    polar_tokens: frozenset = field(default_factory=frozenset)
    # Answer-type head noun extracted from the object NP for copula-ROOT queries
    # (e.g. "date of birth" → "date", "amount of dividend" → "amount").
    # Used by Category A gate: if both entry and query have a non-empty
    # answer_head and they differ, the query is asking for a different answer
    # type about the same entity.
    answer_head: str = ""
    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    # vCache-style: observations stored on the entry itself
    # list of ((omega, phi_attr, phi_pres), label) tuples
    learner_observations: list[tuple[tuple[float, float, float], int]] = field(default_factory=list)
    # per-entry fitted model coefficients: (gamma1, gamma2, gamma3, beta, n) or None
    learner_coefs: tuple[float, float, float, int] | None = None
    # monotonic counter for refit scheduling (replaces learner._pending[entry_id])
    learner_pending: int = 0
    # v8 per-signal stacking learners (backward-compatible; old fields kept above)
    learner_v8_cos: _SignalLearner = field(default_factory=lambda: _SignalLearner("cos"))
    learner_v8_attr: _SignalLearner = field(default_factory=lambda: _SignalLearner("attr"))
    learner_v8_pres: _SignalLearner = field(default_factory=lambda: _SignalLearner("pres"))

    def __post_init__(self) -> None:
        self.query_embedding = np.asarray(self.query_embedding, dtype=np.float32)
        if self.answer_embedding is not None:
            self.answer_embedding = np.asarray(self.answer_embedding, dtype=np.float32)

    def add_attribute(self, attr_type: AttrType, payload: AttrPayload) -> None:
        bucket = self.buckets.setdefault(attr_type, AttributeBucket(attr_type=attr_type))
        bucket.add(payload)

    def types_covered(self) -> set[AttrType]:
        return {t for t, b in self.buckets.items() if b.payloads}

    def _attr_dist(self) -> np.ndarray:
        """5-dim normalized attribute-type distribution vector.

        Order: [entity, time, numeric, geo, category].
        Returns zero vector when no attributes are set.
        """
        type_order = [AttrType.ENTITY, AttrType.TIME, AttrType.NUMERIC, AttrType.GEO, AttrType.CATEGORY]
        vec = np.array(
            [float(bool(self.buckets.get(t) and self.buckets[t].payloads)) for t in type_order],
            dtype=np.float64,
        )
        n = vec.sum()
        return vec / n if n > 1e-9 else vec

    def semantic_signals(
        self,
        *,
        centroid: "np.ndarray | None" = None,
        answer_centroid: "np.ndarray | None" = None,
        kw_centroid: "np.ndarray | None" = None,
    ) -> np.ndarray:
        """Return (s_q, s_a, s_k) in [0,1]^3, each cosine-similarity mapped to [0,1].

        s_q -- query embedding vs running query centroid
        s_a -- answer embedding vs running answer centroid
        s_k -- mean attribute-payload embedding vs running keyword centroid

        Falls back to 0.5 (neutral) when the corresponding centroid or embedding
        is unavailable.
        """
        def _cosine_to_01(u: np.ndarray, v: np.ndarray) -> float:
            un = u / (np.linalg.norm(u) + 1e-9)
            vn = v / (np.linalg.norm(v) + 1e-9)
            return (float(np.dot(un, vn)) + 1.0) / 2.0

        # s_q
        if centroid is not None and centroid.size > 0:
            s_q = _cosine_to_01(
                self.query_embedding.astype(np.float64),
                np.asarray(centroid, dtype=np.float64),
            )
        else:
            s_q = 0.5

        # s_a
        if self.answer_embedding is not None and answer_centroid is not None and answer_centroid.size > 0:
            s_a = _cosine_to_01(
                self.answer_embedding.astype(np.float64),
                np.asarray(answer_centroid, dtype=np.float64),
            )
        else:
            s_a = 0.5

        # s_k -- mean of text-space attribute payload embeddings only.
        # Specialized encoders (TimeEncoder=6d, NumericEncoder=8d) produce
        # incompatible low-dim vectors; filter to ≥64-dim to stay in text space.
        kw_parts = [
            p.embedding
            for bk in self.buckets.values()
            for p in bk.payloads
            if p.embedding is not None and p.embedding.ndim == 1 and p.embedding.size >= 64
        ]
        if kw_parts and kw_centroid is not None and kw_centroid.size > 0:
            kw_emb = np.mean(np.stack(kw_parts), axis=0).astype(np.float64)
            s_k = _cosine_to_01(kw_emb, np.asarray(kw_centroid, dtype=np.float64))
        else:
            s_k = 0.5

        return np.array([s_q, s_a, s_k], dtype=np.float64)

    def touch(self) -> None:
        self.last_hit_at = time.time()
        self.hit_count += 1

    def update_confidence(self, signal: float, beta: float = 0.3) -> None:
        signal = float(max(0.0, min(1.0, signal)))
        self.confidence = (1.0 - beta) * self.confidence + beta * signal

    def recency(self, *, now: float | None = None, decay_lambda: float = 1e-4) -> float:
        """Hit-weighted recency: r = exp(-λ · age / (1 + log(1 + hit_count))).

        Entries with more hits decay slower, analogous to LRU-K.
        With hit_count=0 this reduces to plain exp(-λ·age).
        """
        now = time.time() if now is None else now
        dt = max(0.0, now - self.last_hit_at)
        effective_dt = dt / (1.0 + math.log1p(self.hit_count))
        return math.exp(-decay_lambda * effective_dt)

    def phi(
        self,
        *,
        now: float | None = None,
        decay_lambda: float = 1e-4,
        evidence_norm: float = 50.0,
        n_types: int = 5,
    ) -> np.ndarray:
        """4-dim static feature vector phi(C) = (r, c, b, e), each in [0,1].

        Higher is better in every dimension (Pareto-maximization sense).
        Kept for backward-compatibility; prefer task_phi() for the linear skyline.
        """
        now = time.time() if now is None else now
        # r: recency
        dt = max(0.0, now - self.last_hit_at)
        r = math.exp(-decay_lambda * dt)
        # c: confidence (already in [0,1])
        c = float(max(0.0, min(1.0, self.confidence)))
        # b: breadth — number of distinct attribute types covered, normalized
        n_cov = sum(1 for bk in self.buckets.values() if bk.payloads)
        b = n_cov / max(1, n_types)
        # e: evidence richness — log(1+n_ev) / log(1+evidence_norm)
        e = math.log1p(len(self.evidence_ids)) / max(1e-9, math.log1p(evidence_norm))
        e = min(1.0, e)
        return np.array([r, c, b, e], dtype=np.float32)

    def task_phi(
        self,
        *,
        centroid: "np.ndarray | None" = None,
        answer_centroid: "np.ndarray | None" = None,
        kw_centroid: "np.ndarray | None" = None,
        global_attr_dist: "np.ndarray | None" = None,
        hit_norm: float = 10.0,
        evidence_norm: float = 50.0,
    ) -> np.ndarray:
        """4-dim task-aware feature vector (tau_conf, b, e, alpha_attr).

        Dimensions
        ----------
        tau_conf  -- geometric-mean semantic confidence (Product-of-Experts):
                  c x (s_q * s_a * s_k)^{1/3}  with eps-floor on each signal.
                  Both min/max extremes are skyline-worthy.

        b       -- attribute breadth  = n_covered_types / 5

        e       -- evidence richness  = log(1+n_ev) / log(1+evidence_norm)

        alpha_attr  -- attribute-type distribution affinity:
                  cosine(coverage_vec(C), global_attr_dist) -> [0,1].
                  Max = matches typical query attribute mix; Min = rare-type specialist.
        """
        _EPS = 1e-6

        # ---- tau_conf via geometric mean of semantic signals ----------------------
        s_q, s_a, s_k = self.semantic_signals(
            centroid=centroid,
            answer_centroid=answer_centroid,
            kw_centroid=kw_centroid,
        )
        geo_mean = (max(s_q, _EPS) * max(s_a, _EPS) * max(s_k, _EPS)) ** (1.0 / 3.0)
        c = float(max(0.0, min(1.0, self.confidence)))
        tau_conf = float(min(1.0, c * (0.5 + geo_mean * 0.5)))

        # ---- breadth ------------------------------------------------------------
        n_cov = sum(1 for bk in self.buckets.values() if bk.payloads)
        b = n_cov / 5.0

        # ---- evidence richness --------------------------------------------------
        e = min(1.0, math.log1p(len(self.evidence_ids)) / math.log1p(max(evidence_norm, 1.0)))

        # ---- alpha_attr -- attribute-type distribution affinity ----------------------
        if global_attr_dist is not None:
            my_dist = self._attr_dist()
            gd = np.asarray(global_attr_dist, dtype=np.float64)
            my_n = np.linalg.norm(my_dist)
            gd_n = np.linalg.norm(gd)
            if my_n > 1e-9 and gd_n > 1e-9:
                alpha_attr = (float(np.dot(my_dist / my_n, gd / gd_n)) + 1.0) / 2.0
            else:
                alpha_attr = 0.5
        else:
            alpha_attr = 0.5

        return np.array([tau_conf, b, e, alpha_attr], dtype=np.float32)

    @property
    def attr_coverage(self) -> AttrCoverage:
        """返回多维AttrType覆盖度向量"""
        return AttrCoverage.from_buckets(self.buckets)

    def coverage_vector(self) -> np.ndarray:
        """返回5维覆盖度向量 [entity, time, numeric, geo, category]"""
        ac = self.attr_coverage
        return np.array([
            ac.entity,
            ac.time,
            ac.numeric,
            ac.geo,
            ac.category,
        ], dtype=np.float32)

    def coverage_report(self) -> dict[str, Any]:
        """返回每个维度的详细覆盖状态（用于诊断）"""
        ac = self.attr_coverage
        return {
            "entity": {"coverage": ac.entity, "payloads": len(self.buckets.get(AttrType.ENTITY, AttributeBucket(AttrType.ENTITY)).payloads)},
            "time": {"coverage": ac.time, "payloads": len(self.buckets.get(AttrType.TIME, AttributeBucket(AttrType.TIME)).payloads)},
            "numeric": {"coverage": ac.numeric, "payloads": len(self.buckets.get(AttrType.NUMERIC, AttributeBucket(AttrType.NUMERIC)).payloads)},
            "geo": {"coverage": ac.geo, "payloads": len(self.buckets.get(AttrType.GEO, AttributeBucket(AttrType.GEO)).payloads)},
            "category": {"coverage": ac.category, "payloads": len(self.buckets.get(AttrType.CATEGORY, AttributeBucket(AttrType.CATEGORY)).payloads)},
            "b_scalar": ac.b_scalar,
            "diversity_score": ac.diversity_score,
            "covered_types": [t.value for t in ac.covered_types],
        }


@dataclass
class AttrCoverage:
    """多维AttrType覆盖度向量（P0优化）

    每个维度计算该类型的覆盖深度：
    - 存在性覆盖：0/1 是否覆盖该类型
    - 深度覆盖：payload数量的对数归一化

    用于：
    1. Cache Entry诊断 - 分析每个维度的覆盖情况
    2. Lookup决策 - 判断entry是否匹配特定类型的sub-goal
    3. Skyline多样性计算 - 基于多维向量计算多样式度量
    """

    entity: float = 0.0
    time: float = 0.0
    numeric: float = 0.0
    geo: float = 0.0
    category: float = 0.0

    # 每种类型的payload数量上限（用于归一化）- 类常量
    ENTITY_NORM: float = 10.0
    TIME_NORM: float = 10.0
    NUMERIC_NORM: float = 10.0
    GEO_NORM: float = 10.0
    CATEGORY_NORM: float = 10.0

    @classmethod
    def from_buckets(cls, buckets: dict[AttrType, AttributeBucket]) -> AttrCoverage:
        """从bucket字典计算覆盖度"""
        def calc_coverage(bucket: AttributeBucket | None, norm: float) -> float:
            if bucket is None or not bucket.payloads:
                return 0.0
            n_payloads = len(bucket.payloads)
            return min(1.0, math.log1p(n_payloads) / math.log1p(norm))

        return cls(
            entity=calc_coverage(buckets.get(AttrType.ENTITY), cls.ENTITY_NORM),
            time=calc_coverage(buckets.get(AttrType.TIME), cls.TIME_NORM),
            numeric=calc_coverage(buckets.get(AttrType.NUMERIC), cls.NUMERIC_NORM),
            geo=calc_coverage(buckets.get(AttrType.GEO), cls.GEO_NORM),
            category=calc_coverage(buckets.get(AttrType.CATEGORY), cls.CATEGORY_NORM),
        )

    @property
    def b_scalar(self) -> float:
        """转换为标量breadth，用于兼容现有phi()

        等于 n_covered / 5，即被覆盖类型数量 / 总类型数
        """
        return self.n_covered / 5

    @property
    def covered_types(self) -> list[AttrType]:
        """返回被覆盖的类型列表"""
        covered = []
        if self.entity > 0:
            covered.append(AttrType.ENTITY)
        if self.time > 0:
            covered.append(AttrType.TIME)
        if self.numeric > 0:
            covered.append(AttrType.NUMERIC)
        if self.geo > 0:
            covered.append(AttrType.GEO)
        if self.category > 0:
            covered.append(AttrType.CATEGORY)
        return covered

    @property
    def n_covered(self) -> int:
        """返回被覆盖的类型数量"""
        return len(self.covered_types)

    @property
    def diversity_score(self) -> float:
        """计算覆盖多样性分数（用于skyline）

        使用熵的概念：覆盖类型越均匀，分数越高
        如果所有类型都被覆盖且均匀，返回1.0
        如果只有一个类型被覆盖（极端情况），返回接近0
        """
        coverages = [self.entity, self.time, self.numeric, self.geo, self.category]
        total = sum(coverages)
        if total == 0:
            return 0.0

        # 如果只有一种类型被覆盖，多样性为0（极端情况）
        n_nonzero = sum(1 for c in coverages if c > 0)
        if n_nonzero <= 1:
            return 0.0

        # 归一化
        probs = [c / total for c in coverages]
        # 计算熵
        entropy = -sum(p * math.log(p + 1e-9) for p in probs if p > 0)
        # 归一化到[0, 1]，最大熵是log(5)
        max_entropy = math.log(5)
        return min(1.0, entropy / max_entropy)
