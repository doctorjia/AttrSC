# AttrHC 系统设计文档

> 最后更新：2026-05-28

---

## 整体架构

```
Query
  │
  ▼
Decomposer (LLM)
  │  typed sub-goals [entity, time, numeric, geo, semantic]
  ▼
Encoder (text / time / numeric / geo)
  │  type-specific embeddings per sub-goal
  ├──────────────────────────────────────────┐
  ▼                                          ▼
SkylineRetriever                        AttrHC Cache
(DocumentSkylineCache 可选快速路径)     get_cache_candidates()
doc_cands (source="doc")               cache_cands (source="cache")
  └──────────────────┬───────────────────────┘
                     ▼
            unified_set_cover()
                     │ selected items (doc + cache 混合)
                     ▼
            Evidence extraction
                     │
                     ▼
            LLM generation
                     │
                     ▼
            Evaluator → ASR score
                     │
                     ├─→ update_feedback() 更新 cache entry confidence (EWMA)
                     └─→ write_back() 插回 AttrHC（可选）
```

---

## 一、离线构建阶段

### 1. 构建 ContentDB

```
documents → TextEncoder.encode() → embedding vectors
          → DocEnricher.enrich_batch()  （--enrich 开启时）
              spaCy NER → entity_embs
              日期识别  → time_ranges
              数字识别  → numeric_vals
              地名识别  → geo_embs
          → ContentDB.add_attributed(doc)
```

每个文档存储为 `Document(doc_id, text, embedding, entity_embs, time_ranges, numeric_vals, geo_embs)`。

### 2. 构建 DocumentSkylineCache（可选，`--doc-skyline-k > 0`）

从 ContentDB 中用贪心 FPS（Farthest-Point Sampling）选出 K 个"属性空间代表性文档"：

```
richness(doc) = len(entity_embs) + len(time_ranges) + len(numeric_vals) + len(geo_embs)

seed = argmax(richness)
循环 K-1 次:
    score_i = min_dist(doc_i, 已选集合) × log(1 + richness_i)
    next = argmax(score_i)
    更新 min_dist

→ 构建 mini ContentDB，供查询时替换全量检索器
```

选择目标：多样性（FPS 最大化最小距离）与属性丰富度（log richness）的乘积最大化，保证 K 个文档在属性空间中均匀分布且每个都有较多属性标注。

### 3. 预热 AttrHC 缓存（可选）

- **`direct_inject_warmup()`**：对 warmup 样本跑 Decomposer + Encoder，直接构造 `CacheEntry` 插入 AttrHC，跳过 LLM 生成。
- 每个 `CacheEntry` 存储：`query_embedding`、`answer`、各类型 `AttributeBucket`（entity/time/numeric/geo payload）、`evidence_ids`、`confidence`。

---

## 二、在线查询阶段（`pipeline.run(query)`）

### Step 1：查询分解

```
query → Decomposer(LLM) → Decomposition
    sub_goals = [EntitySubGoal("Apple Inc"), TimeSubGoal("2023"), ...]
```

结果按 query 字符串缓存（LRU 200 条），相同查询复用。

### Step 2：子目标编码

| 类型 | 编码器 | 输出 |
|------|--------|------|
| `EntitySubGoal` | `TextEncoder` | 1536-dim 向量 |
| `TimeSubGoal` | 不编码 | 用 ISO 时间字符串做 Jaccard 匹配 |
| `NumericSubGoal` | 不编码 | 用原始数值做邻近度匹配 |
| `GeoSubGoal` | `GeoEncoder` | 地理坐标向量 |
| `SemanticSubGoal` | `TextEncoder` | 1536-dim 向量 |

### Step 3：候选文档检索（`SkylineRetriever`）

对每个 sub-goal `g_k` 计算 `phi(doc, g_k)`：

| 类型 | phi 计算 | 无 attribute 时 fallback |
|------|----------|--------------------------|
| ENTITY | `max cosine(doc.entity_embs, g_k.emb)` | 全文 cosine |
| TIME | `max Jaccard(doc.time_ranges, [g_k.start, g_k.end])` | omega |
| NUMERIC | `max proximity(doc.numeric_vals, g_k.value)` | omega |
| GEO | `max cosine(doc.geo_embs, g_k.emb)` | 全文 cosine |
| SEMANTIC | `cosine(doc.embedding, g_k.emb)` | — |

```
omega(doc) = cosine(doc.embedding, query_emb)，量化为 B=10 bins

覆盖条件: phi >= theta_tau(0.5) AND omega >= theta_omega(0.7)

贪心 set-cover:
  每步选覆盖最多未覆盖 sub-goal 的文档，omega 作 tiebreaker
  剩余配额用 omega 排名填满
  → 返回 top_k 个 (Document, score)
```

DocumentSkylineCache 启用时，此步对 mini ContentDB（K 文档）做快速路径检索，替代全量 ContentDB。

### Step 4：候选缓存条目检索（`AttrHC.get_cache_candidates()`）

```
用 PlanIndex 按 active_types 过滤候选 CacheEntry
对每个候选 entry:
    min_phi = min over sub-goals of compute_phi(sg.type, entry, sg)
    omega   = compute_omega(entry, query_emb)
    score   = min_phi × omega     ← 瓶颈 (bottleneck) 机制

按 score 降序排列，取 top-20
```

`min_phi` 确保只有所有属性维度都匹配的 entry 才能排名靠前；任何一个维度失配即 score 崩溃。`cache_mode=DISABLED` 时跳过此步。

### Step 5：统一 set-cover（`unified_set_cover()`）

```
输入: doc_cands (source="doc") + cache_cands (source="cache") 混合池
对每个 candidate item，计算覆盖矩阵
贪心选择，直到所有 sub-goal 被覆盖或达到 top_k 上限
输出: selected items 列表
```

### Step 6：确定状态与提取证据

```
n_cache = selected 中 source=="cache" 的数量
n_doc   = selected 中 source=="doc"  的数量

state:
  n_cache>0 AND n_doc==0  → "cache_all"     (全部来自缓存)
  n_cache>0 AND n_doc>0   → "cache_partial"  (缓存+文档混合)
  n_cache==0              → "cache_none"    (全部来自文档检索)
```

`--no-partial` 标志会把 `cache_partial` 强制降级为 `cache_none`（剔除缓存条目，只用文档）。

从 `selected.doc_ids` 查 ContentDB，拼接 evidence 文本片段。

### Step 7：LLM 生成

```
prompt = GEN_USER_TMPL.format(query=query, evidence="[0] ... [1] ...")
answer = gen_llm.generate(prompt, system=GEN_SYSTEM)
```

### Step 8：评估与反馈

```
Evaluator(LLM) → report.asr (Answer Support Rate):
    hcvr    = 每个 sub-goal 在 evidence 中的覆盖率
    asr     = answer 与 evidence 的一致性分
    overall = 综合得分

→ update_feedback(entry_id, overall):
    entry.confidence = (1-β)×confidence + β×overall  (EWMA, β=0.3)
    entry.last_hit_at = now
    entry.hit_count += 1
```

### Step 9：write-back（可选）

```
if write_back AND overall >= 0.7 AND not is_non_answer(answer):
    构造新 CacheEntry(query, answer, evidence_ids, attribute buckets)
    AttrHC.insert(entry)
    若 len(entries) > max_capacity: 触发 eviction
```

Eviction 策略由 `skyline_mode` 决定：

| 模式 | 策略 |
|------|------|
| `pareto` | 维护 Pareto 前沿（phi 向量），剔除非 skyline 的条目 |
| `linear` | LinearSkylineMaintainer，O(d) 边界追踪 |
| `v2` | 基于 recency 和 confidence 的 alpha 加权驱逐 |

---

## 三、数据结构

```
AttrHC
├── entries: dict[entry_id → CacheEntry]
│   └── CacheEntry
│       ├── query_embedding (1536-dim)
│       ├── answer_embedding (1536-dim)
│       ├── buckets: {ENTITY: [payload1, ...], TIME: [...], ...}
│       │   └── AttrPayload(value, embedding, raw_text)
│       ├── evidence_ids → ContentDB doc_ids
│       ├── confidence   (EWMA 更新)
│       └── time_ranges / numeric_vals (v2 direct fields)
├── index: PlanIndex (active_types → entry_ids 倒排索引)
└── maintainer: SkylineMaintainer / LinearSkylineMaintainer

ContentDB
├── _docs: dict[doc_id → Document]
│   └── Document(text, embedding, entity_embs, time_ranges, numeric_vals, geo_embs)
└── _matrix: (N, dim) row-normalized embedding matrix

DocumentSkylineCache
├── doc_ids: [K selected doc_ids]
└── _mini_db: ContentDB (仅含 K 个文档)
    └── make_retriever() → SkylineRetriever 指向 mini_db
```

---

## 四、关键设计决策

| 设计点 | 当前实现 | 原因 |
|--------|----------|------|
| cache hit 判断 | **min_phi bottleneck**：所有 sub-goal 的最小 phi | 防止"entity 对但 time 错"的 FP |
| lookup 结果 | **ALL-or-NONE**：单 entry 必须覆盖全部 sub-goal | 杜绝多 entry 融合答案引入的错误 |
| 文档检索 phi | 按 sub-goal 类型分别计算，非纯 cosine | 时间/数值约束无法用 cosine 度量 |
| DocumentSkylineCache | 从 ContentDB 选 K 个代表性文档 | 无历史查询即可建缓存，无 FP 答案风险 |
| write-back 阈值 | overall ≥ 0.7 且非"无法回答"类响应 | 只缓存高质量答案 |
| 分解结果缓存 | LRU 200 条，按 query 字符串命中 | 避免重复调用 LLM 做相同分解 |

---

## 五、主要代码文件索引

| 文件 | 职责 |
|------|------|
| `attrhc/rag/pipeline.py` | `AttrHCPipeline`：端到端 run() 编排 |
| `attrhc/cache/attrhc.py` | `AttrHC`：insert / lookup / get_cache_candidates / eviction |
| `attrhc/cache/entry.py` | `CacheEntry` / `AttrPayload` / `AttributeBucket` 数据结构 |
| `attrhc/cache/skyline/typed_skyline.py` | `compute_phi` / `compute_omega` 各类型 phi 计算 |
| `attrhc/retrieval/content_db.py` | `ContentDB` / `Document` 文档存储 |
| `attrhc/retrieval/skyline_retriever.py` | `SkylineRetriever`：typed phi + greedy set-cover 文档检索 |
| `attrhc/retrieval/doc_enricher.py` | `DocEnricher`：spaCy NER 批量属性标注 |
| `attrhc/retrieval/doc_skyline_cache.py` | `DocumentSkylineCache`：FPS 选 K 代表性文档 |
| `attrhc/retrieval/set_cover.py` | `unified_set_cover`：混合候选池 set-cover |
| `attrhc/decompose/` | `Decomposer`：LLM 分解 + typed sub-goal schema |
| `experiments/common.py` | `build_pipeline` / `seed_db_from_examples` / warmup 工具函数 |
| `experiments/exp_cache_modes.py` | cache 模式消融实验脚本 |
| `attrhc/cache/three_signal.py` | canonical (ω, φ_attr, φ_pres) 三信号计算，含静态代理 |

---

## 六、待研究事项

### VOCAB_NORM 参数标定 (TODO)

**位置：** `attrhc/cache/three_signal.py:29` — `_VOCAB_NORM = 8`

**背景：** `phi_pres_static()` 用词汇丰富度代理 key-term 覆盖率，作为 dropout 路径中 φ_pres 的静态代理：

```python
def phi_pres_static(entry):
    content_tokens = {t for t in tokens if len(t) > 2 and t not in _STOP_WORDS}
    return min(len(content_tokens) / _VOCAB_NORM, 1.0)
```

**问题：** `_VOCAB_NORM = 8` 是拍脑袋定的，未经实验验证。该值直接影响 dropout 时 Pareto 前沿的形状：
- 值太小 → 大多数 entry 的 φ_pres_static 趋向 1.0，导致该维度在 Pareto 比较中几乎无区分力
- 值太大 → 短查询（3-5个词）的 entry 被系统性低估，可能被不恰当地淘汰

**计划实验：** 在固定缓存下扫描 VOCAB_NORM ∈ {4, 6, 8, 10, 12, 16}，测量：
1. Pareto 前沿平均大小（区分力代理）
2. dropout 前后 hit rate 变化
3. φ_pres_static 分布的方差

**受影响范围：** 仅 dropout 路径（`SkylineMaintainer.maybe_dropout()`），live lookup 用 φ_pres(live) 不受影响。
