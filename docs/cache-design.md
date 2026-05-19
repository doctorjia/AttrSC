# AttrHC Cache 设计文档

> **更新时间：** 2026-05-18  
> **对应代码：** `attrhc/cache/`

---

## 1. Cache Entry Schema

每个 `CacheEntry` 代表一条被缓存的 query-answer 对，存储以下字段：

```python
@dataclass
class CacheEntry:
    # 核心内容
    query: str                           # 原始问题文本
    answer: str                          # 缓存的答案文本
    query_embedding: np.ndarray          # 问题的文本 embedding（用于 ω 计算）
    answer_embedding: np.ndarray | None  # 答案的文本 embedding（用于 semantic_signals）

    # 属性桶（核心结构）
    buckets: dict[AttrType, AttributeBucket]  # 按类型分组的属性值 + embedding

    # 证据引用
    evidence_ids: list[str]              # 指向 ContentDB 的 doc_id 列表

    # 生命周期
    entry_id: str                        # UUID hex (16 chars)
    created_at: float                    # Unix 时间戳
    last_hit_at: float                   # 最近一次命中时间
    hit_count: int                       # 总命中次数
    confidence: float                    # EWMA 置信度，初始值 0.7，范围 [0,1]

    # v2 字段（per-type φ 计算用）
    time_ranges: list[tuple[float, float]]  # Unix 时间戳区间对，用于 TIME φ_τ
    numeric_vals: list[float]               # 原始数值，用于 NUMERIC φ_τ
    answer_token_len: int                   # 答案 token 数，用于 Set-Cover 代价
```

### 1.1 AttributeBucket 结构

每个 `AttrType`（ENTITY / TIME / NUMERIC / GEO / CATEGORY）对应一个 bucket：

```python
@dataclass
class AttributeBucket:
    attr_type: AttrType
    payloads: list[AttrPayload]   # 该类型下所有属性值

@dataclass
class AttrPayload:
    value: Any           # 实际值（字符串/数值/时间等）
    embedding: np.ndarray  # 类型专用 embedding 向量
    raw_text: str          # 原始文本（fallback 用）
```

**Embedding 维度说明：**
- ENTITY / CATEGORY / GEO：`text-embedding-3-small` (1536d) 或 `bge-base` (768d)
- TIME：`TimeEncoder` 输出的低维向量（< 64d）
- NUMERIC：`NumericEncoder` 输出的低维向量（< 64d）
- 只有 `≥ 64d` 的 embedding 被视为文本空间向量，参与语义中心计算

---

## 2. Cache 大小定义

### 2.1 配置参数

```python
CacheConfig.max_capacity = 1000   # 默认最大条目数
```

- **计量单位：条目数（entry 数）**，不是 token 数、字节数或 pair 数
- 每个 entry 对应一个 query-answer 对
- `len(self.entries)` 超过 `max_capacity` 时触发 dropout

### 2.2 实验观察

在 HotpotQA 1000 条 Cache ON 实验（gpt-4o-mini）中，最终 `cache_size = 531`，说明：
- 平均每 1.88 条 query 写入 1 条新 entry（约 53% 写入率）
- `write_back_threshold = 0.3`：evaluator 评分 ≥ 0.3 才写入，门槛较低

---

## 3. Cache 写入（Write-Back）

写入流程（在 `pipeline.py` 中）：

1. Pipeline 运行完成 → Evaluator 打分 → 返回 `evaluator_signal ∈ [0,1]`
2. 若 `evaluator_signal >= write_back_threshold (0.3)` → 构造 `CacheEntry` → 调用 `cache.insert()`
3. `insert()` 内部：
   - 更新三个运行中心（query / answer / keyword centroid）
   - 将 entry 存入 `self.entries` dict
   - 将 entry 加入 `PlanIndex`（属性类型倒排索引）
   - 若 `len(entries) > max_capacity` → 立即触发 `_dropout()`

---

## 4. Lookup 机制（三态模型）

### 4.1 三种状态

| 状态 | 含义 | 处理方式 |
|------|------|----------|
| `cache_all` | 所有 sub-goal 均被覆盖 | 直接返回缓存答案，不走 RAG |
| `cache_partial` | 部分 sub-goal 被覆盖 | 用缓存证据 + 对残余 sub-goal 走 RAG |
| `cache_none` | 无有效覆盖 | 完整走 RAG |

### 4.2 Lookup 流程（pareto 模式）

```
decompose(Q) → sub_goals G = {g_1, ..., g_m}
    ↓
PlanIndex.candidates_for_types(active_types) → 候选 entries C
    ↓
confidence 过滤（min_serve_confidence, 默认 0.0）
    ↓
_coverage_matrix(C, G) → bool [n_cands × n_goals]
  每格 M[i,j] = _covers_subgoal(entry_i, goal_j)
    ↓
set_cover_greedy(cands, goals, cost_fn)
  cost_fn = (1 - confidence) + diversity_bonus
    ↓
覆盖情况 → ALL / PARTIAL / NONE
```

### 4.3 Sub-goal 覆盖判断（per-type）

| 类型 | 匹配逻辑 | 阈值 |
|------|---------|------|
| ENTITY | cosine(bucket payload embs, goal_emb) ≥ sim_threshold | 0.8 |
| TIME | cosine(time encoding, goal_emb) ≥ 0.85 | 0.85 |
| NUMERIC | cosine(numeric encoding, goal_emb) ≥ 0.85 | 0.85 |
| GEO | cosine(geo encoding, goal_emb) ≥ 0.85 | 0.85 |
| CATEGORY | 先查 CATEGORY bucket，再 fallback 到 ENTITY bucket | 0.8 |

---

## 5. Dropout / Eviction 机制

AttrHC 有三种 dropout 模式，由 `skyline_mode` 参数控制：

### 5.1 pareto 模式（默认，当前实验使用）

**触发条件：** `len(entries) > max_capacity`（每次 insert 后检查）

**策略：** Pareto skyline + 贪心超体积（Hypervolume）dropout

```
φ(C) = (r, c, b, e)  ← 4 维特征向量，每维 ∈ [0,1]

r = exp(-λ · Δt)                           # 时间衰减 recency
c = confidence                              # EWMA 置信度
b = n_covered_types / 5                     # 属性类型覆盖广度
e = log(1 + n_evidence) / log(1 + 50)      # 证据丰富度
```

1. 计算所有 entries 的 `φ(C)` 矩阵
2. 保留 Pareto skyline 上的所有点（非被支配点）
3. 若 skyline 点 ≥ `max_size`，对 skyline 点本身做贪心 HV dropout
4. 否则用边际 HV 增益从非 skyline 点中补足配额

**特点：** 保留极端点（单一维度最优）+ 多样内点，淘汰冗余近邻。

### 5.2 linear 模式

**策略：** 基于 `task_phi` 的线性边界追踪（`BoundaryTracker`）

```
task_phi(C) = (τ_conf, b, e, α_attr)

τ_conf = confidence × (0.5 + geo_mean(s_q, s_a, s_k) × 0.5)
  s_q = cosine(query_emb, query_centroid)   # 查询语义中心性
  s_a = cosine(answer_emb, answer_centroid)  # 答案语义中心性
  s_k = cosine(keyword_emb, kw_centroid)     # 关键词中心性

b = n_covered_types / 5
e = log(1 + n_evidence) / log(1 + evidence_norm)
α_attr = cosine(coverage_vec, global_attr_dist)  # 属性分布匹配度
```

保留每个维度的边界极值点，`fusion = "geometric"` 时用几何平均合并多维信号。

### 5.3 v2 模式（新设计）

**策略：** 置信度加权 LRU

```python
eviction_priority(E) = -age + α × confidence × Λ
```

- `age = time.time() - last_hit_at`（秒）
- `α = eviction_alpha = 0.3`
- `Λ = 3600.0`（1小时等效加权）
- **优先级越低，越先被淘汰**（低置信度 + 长时间未命中 → 先删）

实现：`evict_to_capacity()` 对 entries 按优先级排序，直接移除超额的最低优先级 entries。

---

## 6. v2 Typed Skyline Retrieval

### 6.1 Per-type 属性得分 φ_τ

| 类型 | 计算方式 |
|------|---------|
| ENTITY / CATEGORY / GEO | `max_cosine(bucket_payloads, goal_emb)` → mapped to [0,1] |
| TIME | `Jaccard(entry.time_ranges, goal_time_range)` |
| NUMERIC | `1 / (1 + |goal_val - entry_numeric_val| / scale)` |

### 6.2 语义得分 ω（带 Score Plateau）

```python
ω = round(cosine_to_01(entry.query_emb, query_emb) × B) / B
```

- `B = score_plateau_bins = 10`（离散化 bin 数）
- `round()` 而非 `int()`：确保 cos≈1.0 的近似相同向量落入同一 bin

**Score Plateau 的意义：** 微小的 cosine 差异不应将几乎相同的 entry 分入不同 Pareto 层级。

### 6.3 Pareto 支配关系

E_j 支配 E_i iff `φ_j ≥ φ_i AND ω_j ≥ ω_i` 且至少一个严格成立。

### 6.4 Greedy Batch Cache Merge

对批量查询的所有 `(query_idx j, subgoal_idx k)` pair 做加权集合覆盖：

```
覆盖条件：φ_τ(E, j, k) ≥ θ_τ  AND  ω(E, j) ≥ θ_ω

得分函数：score(E) = |新覆盖的 pair 数| / max(1, E.answer_token_len)

贪心选择：每轮选得分最高的 entry，直到所有 pair 被覆盖
```

**关键参数：**
- `θ_τ = 0.5`：属性匹配最低门槛
- `θ_ω = 0.7`：语义相似最低门槛
- `lookup_batch_size = 16`：每批处理的 query 数

---

## 7. PlanIndex（候选预筛选）

```python
class PlanIndex:
    _index: dict[AttrType, set[str]]  # AttrType → entry_id 集合
```

- insert 时：对 entry 每个非空 bucket 类型注册索引
- lookup 时：`candidates_for_types(active_types)` 返回至少覆盖一种 active type 的 entry ID 集合
- 作用：O(1) 粗筛，避免遍历全部 entries

---

## 8. 关键超参数汇总

| 参数 | 默认值 | 含义 |
|------|-------|------|
| `max_capacity` | 1000 | 最大缓存条目数 |
| `sim_threshold` | 0.8 | pareto 模式文本覆盖阈值 |
| `decay_lambda` | 1e-4 | recency 衰减速率（/秒） |
| `ewma_beta` | 0.3 | 置信度 EWMA 更新率 |
| `write_back_threshold` | 0.3 | evaluator 评分最低写入门槛 |
| `theta_tau` | 0.5 | v2 属性覆盖门槛 φ_τ |
| `theta_omega` | 0.7 | v2 语义覆盖门槛 ω |
| `score_plateau_bins` | 10 | v2 ω 离散化 bin 数 B |
| `eviction_alpha` | 0.3 | v2 eviction 置信度权重 α |
| `lookup_batch_size` | 16 | v2 批量 lookup 大小 |

---

## 9. 实验发现（E0 / GPT-4o-mini 1000 条）

### 9.1 E0（qwen2.5 + local embedding，n=200）

| 状态 | n | F1 |
|------|---|----|
| `cache_partial` | 53 | 0.018 |
| `cache_none` | 147 | 0.186 |

### 9.2 GPT-4o-mini 实验（n=1000，pareto 模式）

| 指标 | Cache OFF | Cache ON |
|------|-----------|----------|
| F1 | ~0.38 | ~0.30 |
| cache hit rate | — | 25.8% |
| F1（命中时） | — | 0.036 |
| F1（未命中时） | — | 0.392 |
| 延迟加速 | — | +5.1% |

### 9.3 核心问题诊断

**Partial hit 质量极差（F1 ≈ 0.036）** 是 pareto 模式的根本缺陷：

- pareto 模式使用 uniform cosine 作为覆盖判断，不区分属性类型
- 导致语义相近但属性类型不匹配的 entry 被错误地判定为"覆盖"
- 结果：生成答案基于不相关的缓存证据，质量严重下降

**v2 typed skyline 的预期改进：**
- 分类型计算 φ_τ，TIME 用 Jaccard overlap，NUMERIC 用 proximity
- θ_τ = 0.5 的硬门槛过滤假阳性 partial hit
- Score plateau 防止近似相同 entry 被分到不同 Pareto 层级

---

## 10. 待优化点（E5 待验证）

1. **θ_τ / θ_ω 敏感性**：当前默认值 0.5/0.7 未经系统调优，E5 计划扫描 {0.3, 0.5, 0.7, 0.9} × {0.5, 0.7, 0.8, 0.9}
2. **write_back_threshold = 0.3 过低**：大量低质量 entry 写入，污染 cache；建议提升至 0.5–0.6
3. **Hit rate vs Quality trade-off**：26% hit rate 但命中质量极差，说明覆盖判断过于宽松
4. **Cache 容量与 HotpotQA 特性的匹配**：多跳问题天然难以复用，容量 1000 可能偏大（531 条写入后仍未命中 `cache_all`）
