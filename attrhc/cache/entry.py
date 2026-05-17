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
from typing import Any

import numpy as np

from ..decompose.schema import AttrType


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
    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])

    def __post_init__(self) -> None:
        self.query_embedding = np.asarray(self.query_embedding, dtype=np.float32)
        if self.answer_embedding is not None:
            self.answer_embedding = np.asarray(self.answer_embedding, dtype=np.float32)

    def add_attribute(self, attr_type: AttrType, payload: AttrPayload) -> None:
        bucket = self.buckets.setdefault(attr_type, AttributeBucket(attr_type=attr_type))
        bucket.add(payload)

    def types_covered(self) -> set[AttrType]:
        return {t for t, b in self.buckets.items() if b.payloads}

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
        hit_norm: float = 10.0,
        evidence_norm: float = 50.0,
    ) -> np.ndarray:
        """4-dim task-aware feature vector for the linear skyline: (c_eff, b, e, diversity).

        Recency is NOT a dimension here; it is applied externally as an eviction filter
        via CacheEntry.recency().

        Dimensions
        ----------
        c_eff  — effective confidence: evaluator score × task-relevance
            task-relevance = 0.5 × semantic_centrality + 0.5 × freq_score
            semantic_centrality = cosine(query_emb, global_centroid) mapped to [0, 1]
            freq_score           = log(1 + hit_count) / log(1 + hit_norm) ∈ [0, 1]
            Combining both: entries are valuable if they are *central* to the known
            query distribution (serve most queries) OR *frequently hit* (empirically
            useful).  A new entry with 0 hits gets c_eff from centrality alone.

        b      — attribute breadth = n_covered_types / 5  ∈ [0, 1]

        e      — evidence richness = log(1+n_ev) / log(1+evidence_norm)  ∈ [0, 1]

        diversity — attribute-type entropy within this entry  ∈ [0, 1]
            (from AttrCoverage.diversity_score)

        Linear-skyline semantics: BOTH the minimum and maximum in each dimension are
        the most representative boundary points.  The min extreme is kept because it
        covers the "other end" of the spectrum — specialized single-attribute entries,
        sparse-evidence entries, or niche peripheral queries that no other cached
        entry can answer.
        """
        # ---- semantic centrality ------------------------------------------------
        if centroid is not None and centroid.size > 0:
            q = self.query_embedding.astype(np.float64)
            c_vec = np.asarray(centroid, dtype=np.float64)
            qn = q / (np.linalg.norm(q) + 1e-9)
            cn = c_vec / (np.linalg.norm(c_vec) + 1e-9)
            cosine = float(np.dot(qn, cn))
            semantic_centrality = (cosine + 1.0) / 2.0  # map [-1,1] -> [0,1]
        else:
            semantic_centrality = 0.5  # neutral prior when centroid is unavailable

        # ---- frequency score ----------------------------------------------------
        freq_score = min(1.0, math.log1p(self.hit_count) / math.log1p(hit_norm))

        # ---- effective confidence -----------------------------------------------
        c = float(max(0.0, min(1.0, self.confidence)))
        task_relevance = 0.5 * semantic_centrality + 0.5 * freq_score
        c_eff = float(min(1.0, c * (0.5 + task_relevance * 0.5)))
        # Breakdown: c anchors quality; task_relevance scales it up by up to 50%.
        # An entry with c=0.7 and perfect task relevance → c_eff = 0.7 × 1.0 = 0.7.
        # An entry with c=0.7 and zero relevance → c_eff = 0.7 × 0.5 = 0.35.

        # ---- breadth ------------------------------------------------------------
        n_cov = sum(1 for bk in self.buckets.values() if bk.payloads)
        b = n_cov / 5.0

        # ---- evidence richness --------------------------------------------------
        e = min(1.0, math.log1p(len(self.evidence_ids)) / math.log1p(max(evidence_norm, 1.0)))

        # ---- attribute-type diversity -------------------------------------------
        diversity = self.attr_coverage.diversity_score

        return np.array([c_eff, b, e, diversity], dtype=np.float32)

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
