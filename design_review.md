# AttrHC 系统设计综述

> 生成日期：2026-05-19  
> 基于当前 `main` 分支代码分析，覆盖全部核心模块、实验设置与已知问题。

---

## 目录

1. [项目定位](#1-项目定位)
2. [整体架构与运行流程](#2-整体架构与运行流程)
3. [模块详细设计](#3-模块详细设计)
   - 3.1 [查询分解（decompose/）](#31-查询分解模块)
   - 3.2 [类型编码器（encoders/）](#32-类型编码器模块)
   - 3.3 [缓存条目（cache/entry.py）](#33-缓存条目-cacheentrypy)
   - 3.4 [Skyline 维护（cache/skyline/）](#34-skyline-维护模块)
   - 3.5 [缓存核心（cache/attrhc.py）](#35-缓存核心-cacheattrhcpy)
   - 3.6 [检索模块（retrieval/）](#36-检索模块)
   - 3.7 [评估器（evaluator/）](#37-评估器模块)
   - 3.8 [端到端流水线（rag/pipeline.py）](#38-端到端流水线)
   - 3.9 [LLM 适配层（llm/）](#39-llm-适配层)
   - 3.10 [基线方法（baselines/）](#310-基线方法)
4. [实验设置](#4-实验设置)
5. [实验计划](#5-实验计划)
6. [当前已知问题](#6-当前已知问题)

---

## 1. 项目定位

**AttrHC**（Attribute Historical Cache for RAG）是一个面向检索增强生成（RAG）的语义缓存系统。

核心思路：将 LLM 生成的答案连同其**结构化属性**（实体、时间、数值、地理、类别）一并缓存。后续相似查询通过三态匹配（ALL / PARTIAL / NONE）决定是否复用缓存，从而减少 LLM 调用次数和端到端延迟。

与 GPTCache 等传统语义缓存的核心区别：

| 能力 | 传统语义缓存 | AttrHC |
|------|-------------|--------|
| 匹配粒度 | 整句嵌入余弦相似度 | 分解后的结构化子目标逐类型匹配 |
| 部分命中 | 不支持 | 支持 PARTIAL：只复用已覆盖子目标的答案片段 |
| 缓存淘汰 | LRU/LFU | Skyline 维护：保留四维特征空间的"代表性边界"条目 |
| 答案质量追踪 | 无 | LLM-as-judge + EWMA 置信度更新 |

---

## 2. 整体架构与运行流程

```
Query Q
   │
   ▼
┌─────────────────────────────────────────────────────────┐
│  STEP 1  Decomposer                                     │
│  Q → Decomposition { sub_goals: [g₁, g₂, …, gₘ] }     │
│  类型: ENTITY / TIME / NUMERIC / GEO / RAW / SEMANTIC  │
└─────────────────────────┬───────────────────────────────┘
                          │ Decomposition
                          ▼
┌─────────────────────────────────────────────────────────┐
│  STEP 2  Type-specific Sub-goal Encoding               │
│  EntitySubGoal  → TextEncoder (BGE 768d)               │
│  TimeSubGoal    → TimeEncoder (6d)                     │
│  NumericSubGoal → NumericEncoder (8d)                  │
│  GeoSubGoal     → GeoEncoder (3d + hash)               │
└─────────────────────────┬───────────────────────────────┘
                          │ sg_embeddings: {idx → ndarray}
                          ▼
┌─────────────────────────────────────────────────────────┐
│  STEP 3  AttrHC.lookup(decomp, sg_embeddings)          │
│                                                         │
│  PlanIndex 候选过滤 → Coverage Matrix → Greedy Set Cover│
│                                                         │
│  ┌─────────┐    ┌──────────────┐    ┌───────────────┐  │
│  │  ALL    │    │   PARTIAL    │    │     NONE      │  │
│  │ 答案直用 │    │ 残差子目标   │    │ 完全检索      │  │
│  └─────────┘    └──────┬───────┘    └───────┬───────┘  │
└────────────────────────┼────────────────────┼──────────┘
                         │ (PARTIAL/NONE)      │
                         ▼                    ▼
              ┌──────────────────────────────────────┐
              │  STEP 4  SkylineRetriever            │
              │  按子目标类型检索文档                  │
              │  PARTIAL: 已有证据 + 残差目标检索     │
              │  NONE: 全量密集检索                  │
              └──────────────────┬───────────────────┘
                                 │ evidence_snippets
                                 ▼
              ┌──────────────────────────────────────┐
              │  STEP 5  LLM Generation              │
              │  prompt = cached_answers + evidence  │
              │  → answer: str                       │
              └──────────────────┬───────────────────┘
                                 │
                                 ▼
              ┌──────────────────────────────────────┐
              │  STEP 6  Evaluator (LLM-as-judge)    │
              │  → ASR (sub-goal满足率)              │
              │  → HCVR (硬约束违反率)               │
              │  → overall (综合得分)                │
              └──────────────────┬───────────────────┘
                                 │ overall score
                                 ▼
              ┌──────────────────────────────────────┐
              │  STEP 7  Write-back (if overall ≥ τ) │
              │  CacheEntry = (Q, A, attrs, evidence)│
              │  → AttrHC.insert()                   │
              │  → EWMA 更新命中条目的 confidence    │
              └──────────────────────────────────────┘
```

---

## 3. 模块详细设计

### 3.1 查询分解模块

**文件：** `attrhc/decompose/`

**目的：** 将自然语言查询结构化为若干**类型化子目标**，后续每个子目标独立匹配缓存。

#### Schema（`schema.py`）

```python
class AttrType(Enum):
    ENTITY   # 命名实体（人、组织、产品、事件）
    CATEGORY # 类别（通用）
    TIME     # 时间区间
    NUMERIC  # 数值
    GEO      # 地理位置
    RAW      # 兜底文本
    SEMANTIC # 语义相似型

class EntitySubGoal:   value: str, op: Op, confidence: float
class TimeSubGoal:     start: str, end: str, granularity: str, confidence: float
class NumericSubGoal:  value: float, unit: str, confidence: float
class GeoSubGoal:      lat: float|None, lon: float|None, name: str, confidence: float
class RawSubGoal:      description: str, confidence: float
class SemanticSubGoal: description: str, confidence: float

class Decomposition:
    sub_goals: list[SubGoal]
    raw_query: str
    active_types: set[AttrType]  # 属性类型集合（property）
```

#### Decomposer（`decomposer.py`）

| | |
|---|---|
| **输入** | `query: str` |
| **输出** | `Decomposition` |

**执行流程：**

1. **Schema-constrained LLM 抽取**：构建 2-shot ICL 提示，以 JSON mode 调用 LLM，得到 `sub_goals` 列表
2. **Pydantic 验证**：逐个解析子目标类型，校验失败的跳过
3. **自适应精炼**：若子目标数量不在 `[m_min, m_max]` 范围或置信度低于阈值，重新调用 LLM
4. **spaCy 兜底**：LLM 调用失败时，用 spaCy NER 提取实体/时间/数值/地理作为子目标

**关键参数：** `m_min=1`, `m_max=6`, `confidence_threshold=0.5`, `max_refinement=1`

**设计要点：** `<think>…</think>` 标签过滤（支持 DeepSeek-R1 等推理模型）；JSON 结果提取容错（正则去掉 markdown 代码块）

---

### 3.2 类型编码器模块

**文件：** `attrhc/encoders/`

每种子目标类型有独立编码器，输出**类型特定的固定维度向量**用于相似度匹配。

| 编码器 | 输入 | 输出 | 模型/方法 |
|--------|------|------|----------|
| `TextEncoder` | `texts: list[str]` | `(N, 768) float32` | SentenceTransformer BGE-base-en-v1.5 |
| `OpenAIEmbedding` | `texts: list[str]` | `(N, D) float32` | OpenAI-compatible API |
| `TimeEncoder` | `start: str, end: str` | `(6,) float32` | ISO8601 → `[start_norm, end_norm, mid_norm, span_log, sin(year), cos(year)]` |
| `NumericEncoder` | `value: float, unit: str` | `(8,) float32` | 对数特征 + 单位 hash |
| `GeoEncoder` | `name, lat, lon` | `(4,) float32` | (lat,lon) → 3D 单位向量 + 名称 hash |

**设计要点：** 文本编码器支持批量编码（一次 `encode()` 处理所有同类子目标），减少推理次数。专用编码器（TimeEncoder、NumericEncoder、GeoEncoder）产生低维向量（≤8d），**不参与文本空间的相似度计算**（keyword centroid 过滤条件：`embedding.size >= 64`）。

---

### 3.3 缓存条目（cache/entry.py）

**核心数据结构 `CacheEntry`：**

```python
@dataclass
class CacheEntry:
    query: str                                   # 原始查询文本
    answer: str                                  # 缓存答案
    query_embedding: np.ndarray                  # 查询的文本嵌入
    buckets: dict[AttrType, AttributeBucket]     # 按类型分桶的属性载荷
    evidence_ids: list[str]                      # 证据文档 ID 列表 I(C)
    confidence: float = 0.7                      # EWMA 置信度
    answer_embedding: np.ndarray | None          # 答案文本嵌入（write-back 时编码）
    hit_count: int = 0                           # 命中次数
    time_ranges: list[tuple[float, float]]       # v2 时间范围（Unix timestamp 对）
    numeric_vals: list[float]                    # v2 数值列表
    entry_id: str                                # UUID 短串（16字符）
```

**`AttributeBucket`：** 单个类型的所有属性载荷的集合；`matrix()` 方法将所有 embedding 堆叠成矩阵，供批量余弦相似度计算。

**关键方法：**

| 方法 | 输出 | 用途 |
|------|------|------|
| `phi()` | `(4,) [r, c, b, e]` | Pareto 模式的4维特征向量（已弃用为主要路径） |
| `task_phi()` | `(4,) [τ_conf, b, e, α_attr]` | Linear Skyline 的4维任务感知向量 |
| `semantic_signals()` | `(3,) [s_q, s_a, s_k]` | 三路余弦相似度信号（查询/答案/关键词 vs 全局中心） |
| `recency()` | `float ∈ [0,1]` | 命中加权衰减：`exp(-λ·age/(1+log(1+hit_count)))` |
| `update_confidence()` | — | EWMA 更新：`c ← (1-β)·c + β·signal` |
| `touch()` | — | 更新 `last_hit_at` 和 `hit_count` |
| `attr_coverage` | `AttrCoverage` | 多维属性覆盖度（用于 diversity 计算） |

**`phi()` 中4个维度的含义（Pareto 兼容）：**

- `r`：时间新鲜度（时间衰减）
- `c`：评估器置信度（EWMA）
- `b`：属性广度（覆盖类型数 / 5）
- `e`：证据丰富度（`log(1+n_ev) / log(1+evidence_norm)`）

**`task_phi()` 中4个维度（Linear Skyline 新设计）：**

- `τ_conf`：无超参置信度 = `c × (0.5 + geo_mean(s_q, s_a, s_k) × 0.5)`
- `b`：属性广度（同上）
- `e`：证据丰富度（同上）
- `α_attr`：属性类型分布亲和度 = `cosine(my_attr_dist, global_attr_dist)`

---

### 3.4 Skyline 维护模块

**文件：** `attrhc/cache/skyline/`

#### 设计演进背景

**早期设计（Pareto Skyline）：**

Pareto Skyline 在4维向量 `φ(C) = (r, c, b, e)` 上维护 Pareto 前沿：即所有"不被任何其他条目同时在所有维度上支配"的条目。

**问题（导致 v2 重设计）：**

1. 新鲜条目 `r ≈ 1.0` 在 recency 维度几乎无法被支配，新插入的条目大概率进入 Skyline，使 recency 成为"免费通行证"
2. CRAG 数据集上 diversity 熵近似常数，退化为 3 维 Skyline
3. `is_extreme()` 是 O(n·d) 全表扫描，随缓存增大线性变慢
4. 缓存命中后 F1 下降 3pp（Pareto 服务的答案质量低于重新生成）

---

#### 当前设计（Linear / Extremal Skyline）

**核心思想：保留在至少一个维度上处于极值（最大或最小）的条目。**

```
Pareto:  条目不被任何其他条目在所有维度上同时支配 → 保留
Linear:  条目在至少一个维度上是最大或最小值 → 保留
```

每个维度保留 min 和 max 两个极值，各维度独立贡献，兼顾"最强"与"最特殊"：

| 维度 | Max 极值含义 | Min 极值含义 |
|------|-------------|-------------|
| `τ_conf` | 高置信、高通用的主力条目 | 不确定/冷门，覆盖稀有需求 |
| `b` | 属性广度高（复杂多跳查询） | 专精单属性（聚焦查询） |
| `e` | 证据丰富（权威性强） | 证据简洁精确（低 overhead） |
| `α_attr` | 属性分布与全局查询典型 | 稀有属性专家 |

**Recency 改为外部过滤器（不进入 Skyline 维度）：** 淘汰时先剔除 `recency < eviction_floor` 的条目，再对剩余条目计算 Skyline。

---

#### `BoundaryTracker`（`linear.py`）

| | |
|---|---|
| **目的** | O(d) 增量极值检测，替代 O(n·d) 全表扫描 |
| **数据结构** | 每维度的 `min_val, max_val` + 对应的 `entry_id` 集合 |

操作复杂度：

- `is_extreme(id, phi)` → O(d)：检查 phi 是否在任意维度超越现有极值
- `update(id, phi)` → O(d)：插入时更新边界
- `remove(id, phi)` → O(d) 均摊；仅当极值集合变空时触发 O(n) 完整重建

---

#### `LinearSkylineMaintainer.maybe_dropout()`

淘汰算法三步：

```
Step 1: 贪心 Recency 淘汰
   recency = exp(-λ·age/(1+log(1+hit_count)))
   淘汰 recency < eviction_floor 的条目
   安全下限：保留 max(max_size//2, 1) 个最新鲜的条目

Step 2: 计算 task_phi 矩阵 → linear_skyline_mask
   mask[i] = True iff entry i 在某维度取最大或最小值

Step 3: 填充剩余配额
   非 Skyline 条目按 τ_conf 降序排列，填满剩余配额
   (可选) 也可按边际超体积增益填充
```

---

#### `WelfordVarianceTracker`（消融变体）

在线追踪三路语义信号 `(s_q, s_a, s_k)` 的方差，将历史方差用作加权系数替代几何均值：

```python
weights_i = σ²_i / Σⱼ σ²ⱼ
τ_conf_var = c × (0.5 + Σᵢ wᵢ · sᵢ × 0.5)
```

目的：方差越大的信号区分力越强，自动获得更高权重。

---

### 3.5 缓存核心（cache/attrhc.py）

**类 `AttrHC`：**

| | |
|---|---|
| **输入（构造）** | `max_capacity`, `sim_threshold`, `skyline_mode`, `fusion`, `min_serve_confidence`, 等参数 |
| **内部状态** | `entries: dict[str, CacheEntry]`，`index: PlanIndex`，三路 centroid 累加器，`_lock: threading.Lock` |

#### 关键方法

**`insert(entry)`**

1. 更新三路 centroid 累加器（query / answer / keyword）
2. 更新属性类型全局分布 `_attr_dist_sum`
3. 将 entry 加入 `entries` 字典和 `PlanIndex`
4. 更新 `BoundaryTracker`（linear 模式）
5. 若超容量则触发 `_dropout()`

**`lookup(decomp, sub_goal_embeddings)`**

```
输入: Decomposition + 各子目标的类型特定编码向量
输出: LookupResult(state, chosen_entries, covered_goal_idx, residual_goals, evidence_ids, answer)
```

执行步骤：

1. 更新查询属性类型分布统计（用于 α_attr 计算）
2. 从 `PlanIndex` 获取候选 entry 集合（按 active_types 过滤）
3. 若设置了 `min_serve_confidence`，过滤低置信度 entry
4. 构建 Coverage Matrix（n_cands × n_goals 的布尔矩阵）
5. Greedy Set Cover → 选出最小 entry 集合覆盖所有子目标
6. 判断状态：`ALL`（全覆盖）/ `PARTIAL`（部分覆盖）/ `NONE`（无覆盖）

**覆盖判断逻辑（`_covers_subgoal`）：**

- `SemanticSubGoal`：直接用 `entry.query_embedding` 与目标 embedding 做余弦相似度
- `EntitySubGoal`：桶内 embedding 矩阵 max 余弦相似度 ≥ `sim_threshold`（默认 0.8）
- `TimeSubGoal / NumericSubGoal / GeoSubGoal`：同上，阈值 0.85

**`lookup_batch(decomps, query_embeddings)`（v2 模式）**

批量查询路径，核心是 `compute_phi` + `compute_omega` + `greedy_batch_merge`：

- `phi(entry, j, k)`：entry 对第 j 个查询的第 k 个子目标的类型匹配分
- `omega(entry, j)`：entry 对第 j 个查询的全局相关性分（基于 score_plateau_bins）
- 贪心合并选出一组 entry，使被覆盖的 (query, subgoal) 对最多

---

### 3.6 检索模块

**文件：** `attrhc/retrieval/`

#### `ContentDB`（`content_db.py`）

| | |
|---|---|
| **输入** | `add(doc_id, text, embedding)` 或 `add_attributed(doc)` |
| **输出** | `search(query_emb, top_k) → list[(Document, score)]` |
| **实现** | 内存字典 + 可选 FAISS 索引；纯 numpy 余弦相似度（默认） |

**`Document`** 字段：`doc_id`, `text`, `embedding`, `entity_embs`, `time_ranges`, `numeric_vals`, `geo_embs`（typed 字段由 `DocEnricher` 填充）

#### `SkylineRetriever`（`skyline_retriever.py`）

| | |
|---|---|
| **输入** | `sub_goals: list[SubGoal]`, `sg_embeddings: dict[int, ndarray]`, `query_emb: ndarray`, `top_k: int` |
| **输出** | `list[(Document, score)]`，按子目标类型感知相似度排序 |

**检索逻辑：**

1. 对每个子目标类型调用类型特定的 `φ_τ` 相似度函数（entity 用余弦，time 用区间重叠等）
2. 贪心 Set Cover：最小化文档数量，覆盖所有子目标
3. 返回 `top_k` 个最具覆盖力的文档

#### `DocEnricher`（`doc_enricher.py`）

在 ContentDB 插入前从文档文本中提取结构化属性（实体/时间/数值/地理），填充到 `Document` 的 typed 字段，使 `SkylineRetriever` 能做类型感知的 phi 评分。

---

### 3.7 评估器模块

**文件：** `attrhc/evaluator/evaluator.py`

| | |
|---|---|
| **输入** | `query: str`, `decomp: Decomposition`, `answer: str`, `evidence_snippets: list[str]` |
| **输出** | `EvalReport` 包含 `ASR`（Attribute Satisfaction Rate）、`HCVR`（Hard Constraint Violation Rate）、`overall` |

**LLM-as-judge：** 构建评估 prompt，让 LLM 对每个子目标打分（是否被答案满足），并检测硬约束违反（如时间约束不一致）。

**与缓存的耦合：**

- 评估完成后，`overall` 分数通过 `cache.update_feedback()` 以 EWMA 更新命中 entry 的 `confidence`
- 当 `overall ≥ write_back_threshold` 且答案非空时，触发 write-back 将当前 (Q, A) 插入缓存

**优化：** 高置信度 cache_all（所有命中 entry 的 confidence ≥ 0.7）时跳过 LLM 评估，直接用 entry 的平均置信度作为 ASR。

---

### 3.8 端到端流水线

**文件：** `attrhc/rag/pipeline.py`

**类 `AttrHCPipeline`：**

| 依赖组件 | 作用 |
|----------|------|
| `Decomposer` | 查询分解 |
| `AttrHC` | 缓存 lookup/insert |
| `SkylineRetriever` | 文档检索 |
| `LLMBackend` (gen_llm) | 答案生成 |
| `Evaluator` | LLM-as-judge 打分 |
| `TextEncoder` | 文本嵌入 |
| `TimeEncoder / NumericEncoder / GeoEncoder` | 子目标编码 |

**`run(query, warmup_mode=False)` 输出：**

```python
@dataclass
class PipelineResult:
    query: str
    answer: str
    state: str          # "cache_all" | "cache_partial" | "cache_none"
    decomposition: Decomposition | None
    evidence_ids: list[str]
    asr: float          # Attribute Satisfaction Rate
    hcvr: float         # Hard Constraint Violation Rate
    overall: float      # 综合得分
    latency_ms: float
    decomp_time_ms: float
    lookup_time_ms: float
    retrieve_time_ms: float
    generate_time_ms: float
```

**关键优化：**

1. **分解结果缓存**：`_decomp_cache` 对完全相同的查询复用分解结果（LRU，容量 200）
2. **批量子目标编码**：同类子目标合并为单次 `encode()` 调用
3. **高置信度 cache_all 跳过评估**：节省一次 LLM 调用
4. **异步 write-back**：`ThreadPoolExecutor` 将 embedding 编码 + 缓存插入从响应路径解耦
5. **non-answer 过滤**：答案包含"no information"、"I don't know"等短语时不写入缓存

**`run_batch(queries)` —— v2 批量路径：**

1. 批量分解所有查询
2. 批量编码查询 embedding
3. 调用 `cache.lookup_batch()` 做共享 Skyline lookup
4. 逐查询调用 `run()` 时注入预计算的 `LookupResult`

---

### 3.9 LLM 适配层

**文件：** `attrhc/llm/`

统一接口 `LLMBackend.generate(prompt, system, json_mode) → LLMResponse(text, usage)`

| 后端 | 文件 | 适用场景 |
|------|------|---------|
| `MockLLM` | `base.py` | 单测 / 冒烟测试 |
| `QwenLocal` | `qwen_local.py` | 本地 Qwen2.5-7B-Instruct（HuggingFace） |
| `OpenAICompat` | `openai_compat.py` | OpenAI / DeepSeek / vLLM 兼容接口 |
| `Minimax` | `minimax.py` | MiniMax API |
| `OllamaLLM` | `ollama.py` | Ollama 本地服务 |

---

### 3.10 基线方法

**文件：** `baselines/cache/`

| 基线 | 文件 | 策略 |
|------|------|------|
| LRU | `lru.py` | 最近最少使用淘汰 |
| LFU | `lfu.py` | 最低频率使用淘汰 |
| FIFO | `fifo.py` | 先进先出 |
| FIFO+Diversity | `fifo_div.py` | FIFO + 余弦多样性启发 |
| SemanticCache | `semantic.py` | GPTCache 风格：整句嵌入余弦相似度查找 |
| ProximityCache | `proximity.py` | 基于 query 相似度的 KV 复用 |

所有基线实现统一接口 `CacheBaseline`，供 `exp2_cache.py` 在相同 retriever/generator 下对比。

---

## 4. 实验设置

### 数据集

| 数据集 | 规模 | 特点 |
|--------|------|------|
| CRAG | 2,706 | 时效性强（"今天"类问题），含噪声 |
| PopQA | 14,267 | 实体中心，答案稳定 |
| HotpotQA | 203,109 | 多跳推理，需多个子目标 |
| TimeQA | 41,172 | 时间推理专项 |
| Loong | 1,600 | 长文档理解 |
| Natural Questions | — | 开放域问答 |
| MS MARCO | — | 信息检索 QA |
| TriviaQA | — | 知识问答 |
| PubMed QA | — | 生物医学领域 |

### 评估指标

| 指标 | 定义 |
|------|------|
| EM (Exact Match) | 预测答案与金标准完全一致的比例 |
| F1 | Token 级别的 F1 分数（SQuAD 风格） |
| ASR | Attribute Satisfaction Rate：子目标被满足的比例（LLM-as-judge） |
| HCVR | Hard Constraint Violation Rate：硬约束违反的比例 |
| Cache Hit Rate | `(cache_all + cache_partial) / n` |
| P50 / P95 Latency | 端到端延迟分位数（ms） |
| Cost (USD) | API token 消耗估算（gpt-4o-mini 定价） |

### 关键超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_capacity` | 1000 | 缓存最大条目数 |
| `sim_threshold` | 0.8 | 子目标匹配余弦相似度门槛 |
| `decay_lambda` | 1e-4 | Recency 衰减率 |
| `ewma_beta` | 0.3 | 置信度 EWMA 更新率 |
| `write_back_threshold` | 0.7 | 触发 write-back 的最低 overall 分数 |
| `eviction_min_recency` | 0.05 | 低于此 recency 的条目被淘汰 |
| `top_k` | 8 | 检索返回文档数 |
| `warmup` | 50 | 预热查询数 |

### 实验运行命令示例

```bash
# 端到端实验，Linear Skyline
python -m experiments.exp1_e2e \
  --dataset hotpotqa --limit 200 \
  --skyline-mode linear \
  --warmup-split 0.3 \
  --warmup-strategy pipeline \
  --backend openai_compat \
  --model deepseek-chat \
  --decomp-model deepseek-chat

# 关闭缓存（纯 RAG 基线）
python -m experiments.exp1_e2e \
  --dataset crag --cache off --limit 200

# Skyline 消融实验（4 个变体）
python -m experiments.exp_ablation_skyline \
  --dataset hotpotqa --limit 200
```

---

## 5. 实验计划

### 已规划的实验（PLAN.md）

| 实验 | 主要变量 | 数据集 | 输出 |
|------|---------|--------|------|
| **Exp1 端到端** | AttrHC vs RAG-only vs 各基线 | 全部5个 | 性能表 + 效率柱状图 |
| **Exp2 缓存策略** | LRU/LFU/SemanticCache/PROXIMITY/AttrHC 7种 | 全部5个 | 对比表 + hit-rate vs latency |
| **Exp3 鲁棒性** | 5类解析噪声 × 3-4比例 | 全部5个 | 退化曲线 |
| **Exp4 生成器** | 4个 LLM 模型（DeepSeek/Qwen/GPT-4o/Qwen2.5-7B） | CRAG/PopQA | 生成器敏感度表 |
| **Exp5 HSSP 缩放** | n × d_hv 矩阵，Skyline 规模效应 | 全部5个 | 缩放曲线 |
| **Exp6 参数扫描** | k / α / λ 参数网格 | 全部5个 | 参数曲线图 |

### Skyline 消融实验（`exp_ablation_skyline.py`，已实现）

4个变体对比：

| 变体 | `τ_conf` 计算 | `α_attr` | Recency |
|------|--------------|----------|---------|
| `full` | geometric mean | ✅ | eviction filter |
| `no_alpha` | geometric mean | ❌（0.5） | eviction filter |
| `variance_adaptive` | Welford 加权 | ✅ | eviction filter |
| `no_plateau` | geometric mean | ✅ | 维度之一（旧设计） |

---

## 6. 当前已知问题

### 6.1 实验偏差问题（最高优先级）

**问题：`warmup_split=0.0` 导致评估污染**

当前默认设置使用全部 200 条例子同时做 warmup 和 test。缓存中存储了这些查询的（可能是错误的）答案，test 时直接复用，产生虚高的命中率但实际 F1 下降。

**现象：**
```
[0–49]:    F1=0.191, hit_rate=26%
[50–99]:   F1=0.158, hit_rate=42%
[100–199]: F1=0.150, hit_rate=57%
```
命中率升高 → F1 下降，说明缓存答案质量低于重新生成。

**解决方案：** 使用 `--warmup-split 0.3`，将 warmup 语料与 test 语料隔离。

---

### 6.2 CRAG 时效性问题

CRAG 数据集中大量问题具有强时效性（"今天道琼斯表现最好的公司"），缓存的历史答案对这类查询天然过期。

**影响：** 时效性查询产生 false positive 命中，服务过期答案。

**缓解：** 需要针对 TIME 类型子目标增加时间过期检测（比较缓存时间与查询时间窗口）。目前缺乏此机制。

---

### 6.3 PARTIAL 命中质量问题

CRAG 实验中 `cache_partial` 占主导（86/200=43%），部分命中时将缓存的错误属性子答案注入 LLM prompt，导致生成质量下降。

**根本原因：** Linear Skyline 保留边界条目的判定宽松（任意维度极值即保留），导致低质量条目仍被服务。

**解决方案：** 分离 retention 策略（宽松）与 serving 策略（严格），在 serve 时用全局 `τ_conf` 分位数过滤。`min_serve_confidence` 参数已实现，但默认值为 0.0 未启用。

---

### 6.4 τ_conf 冷启动问题

缓存初始为空时，所有 centroid 为 None，`semantic_signals()` 返回中性值 `(0.5, 0.5, 0.5)`，所有条目的 `τ_conf` 趋于相同。冷启动期间 Skyline 维护无法区分条目质量。

**影响：** 前 N 条 write-back 后，大量"质量未经验证"的条目占据 Skyline。

**建议：** 冷启动期间（条目数 < 阈值）降低新条目的 serve 优先级，或使用 `direct_gold` 模式预热。

---

### 6.5 Pareto vs Linear 性能对比尚不完整

当前主要实验结果是 CRAG 上的对比，且存在 warmup_split 偏差。HotpotQA（多跳、答案稳定）、PopQA（实体中心、答案稳定）的公平对比实验尚未完成。

**预期：** 在时效性较弱的数据集上，AttrHC 缓存收益应显著高于 CRAG。

---

### 6.6 θ_tau / θ_omega 的 v2 参数未充分调优

`lookup_batch()` 的 `theta_tau=0.5`（子目标匹配阈值）和 `theta_omega=0.7`（查询相关性阈值）为默认值，尚未在目标数据集上做参数搜索。

---

### 总结表

| 问题 | 严重度 | 状态 | 解决方案 |
|------|--------|------|---------|
| warmup_split=0.0 污染 | 高 | 已识别，待实验 | 使用 `--warmup-split 0.3` |
| CRAG 时效性缓存失效 | 高 | 已识别，无对应机制 | 需实现时间过期检测 |
| cache_partial 低质量命中 | 中 | 已识别 | 启用 `--min-serve-confidence 0.5` |
| τ_conf 冷启动偏差 | 中 | 已识别 | 用 `direct_gold` 预热或降低初期 serve 优先级 |
| HotpotQA/PopQA 公平对比缺失 | 中 | 实验进行中 | — |
| v2 参数未调优 | 低 | 未开始 | 参数扫描实验 |
