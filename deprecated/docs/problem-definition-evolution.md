# AttrHC 问题定义演化报告

> 最后更新：2026-05-28

---

## 背景：我们想解决的问题

RAG（检索增强生成）管道中，每条查询需要经历两个耗时步骤：

```
Query → [Retrieval: ~100–400ms] → [LLM Generation: ~800–1500ms] → Answer
```

**目标**：通过缓存机制跳过其中一个或两个步骤，降低端到端延迟和 token 成本，同时不损失答案质量。

baseline 数据（HotpotQA, 300 queries, gpt-4.1-mini）：

| 步骤 | 耗时 |
|------|------|
| Cosine 检索（全量） | 0.7ms |
| LLM 生成 | ~900ms |
| 端到端 P50 | 917ms |

---

## Pivot 1：Query Cache — 复用历史答案，跳过生成

### 设计

存储历史 `(query, answer)` 对。新查询到来时，若与某历史查询语义相似（cosine ≥ threshold），直接返回缓存答案，**完全跳过 LLM 生成**。

```
Query → [Embedding] → cosine match → cache hit → return cached answer
                                   ↘ cache miss → Retrieval + LLM → answer → insert cache
```

这是 GPTCache 的标准设计。

### 实验结果（motivation.md Claim 2）

**HotpotQA**（多跳复杂问题）：

| Threshold | HitRate | F1(hits) | F1(all) |
|-----------|---------|----------|---------|
| 0.60 | 6.9% | 0.070 | **0.936** |
| 0.85 | **0.0%** | — | 1.000 |

**PopQA**（模板型单跳问题）：

| Threshold | HitRate | F1(hits) | F1(all) |
|-----------|---------|----------|---------|
| 0.60 | **95.6%** | 0.130 | **0.168** |
| 0.85 | 1.6% | 0.286 | 0.989 |

### 失败原因

**硬性 accuracy-efficiency tradeoff**：

- 低阈值 → 命中率高 → 大量 false positive → 精度崩塌
- 高阈值 → 命中率趋零 → 缓存形同虚设

根本问题（motivation.md Claim 3b）：cosine similarity **对 attribute 差异不敏感**。"What is X's occupation?" 和 "What is Y's occupation?" 在嵌入空间中几乎重叠（cos ≈ 0.85），但若 X ≠ Y，答案完全不同。HotpotQA 中 ENTITY mismatch 造成 93–100% FP rate；PopQA 中 ENTITY mismatch 是唯一的 FP 驱动因素。

**结论**：Pivot 1 在两种失败模式间没有可用的中间地带。

---

## Pivot 2：Query Cache — 复用历史检索结果，跳过检索

### 设计

退一步：不直接复用答案，而是复用历史问题命中的 **doc_ids**。cache hit 时提供缓存的相关文档集合，**跳过检索步骤**，但仍调用 LLM 生成答案。

```
Query → cosine match → cache hit → cached doc_ids → LLM generate → answer
                     ↘ cache miss → Retrieval → doc_ids → LLM generate → answer → insert cache
```

### 为何仍然失败

表面上规避了"答案直接复用"的 false positive 问题，但 **匹配决策本身仍依赖 cosine similarity**：

- 相同结构、不同 entity 的查询（如 "Who founded X?" vs "Who founded Y?"）依然会被判定为 cache hit
- 缓存的 doc_ids 对应的是 X 的文档，不是 Y 的文档 → 送给 LLM 的 context 错误 → 答案仍然错误
- AttrHC 实验证实：对 HotpotQA 启用缓存后命中率接近 0%（threshold 守住准确性，代价是永不命中）

本质问题未变：**缓存匹配的粒度是"语义相似度"，而非"属性是否相同"**。跳过的步骤从生成换成了检索，但 false positive 的根源（cosine 对 attribute blind）一字未改。

---

## Pivot 3：Document Skyline Cache — 离线抽取高频文档，小范围检索

### 设计

彻底放弃 query-level 缓存（无历史问答存储、无 false positive 答案风险）。转为**文档层面**的缓存：

1. **离线**：从 ContentDB 中用贪心 FPS 选出 K 个"属性空间代表性文档"（多样性 × 属性丰富度）
2. **在线**：查询先在这 K 个文档上做快速检索，miss 时再回落到全量 ContentDB

```
Query → DocumentSkylineCache(K docs) → hits? → found enough? → LLM generate
                                            ↘ fallback → full ContentDB search → LLM generate
```

### 实验结果（HotpotQA, 300 queries, K=500, N≈3000）

| Config | EM | F1 | Retr-P50 | 相对 cosine_full |
|---|---|---|---|---|
| cosine_full | **0.173** | **0.360** | 0.7ms | baseline |
| skyline_full | 0.173 | 0.337 | 407ms | +580× slower |
| doc_skyline (K=500) | 0.070 | 0.165 | 128ms | EM −60%, +183× slower |
| doc_skyline_fallback | 0.067 | 0.165 | 124ms | EM −61%, +177× slower |

### 失败原因 1：精度损失

K=500（占全量 17%）无法覆盖 HotpotQA 的多跳需求。多跳问题需要多个互补文档，缩小检索范围直接造成 recall 崩塌（EM −60%）。

fallback 模式未能弥补：mini_db 的命中已占满 top-k 位置，full_db 的补充文档无空间进入结果集。

### 失败原因 2：Typed Skyline Retrieval 存在结构性性能劣势

`skyline_full`（全量 typed phi 检索）比 `cosine_full` 慢 **581 倍**（407ms vs 0.7ms），虽然精度相当。这不是工程优化问题，而是**算法结构决定的**：

| 操作 | 计算模型 | N=3000, d=1536 |
|------|----------|----------------|
| cosine_full | 单次 BLAS `M @ q`，硬件向量化，所有文档并行 | 1 次 BLAS 调用 |
| skyline phi | Python for-loop: N docs × K_sg sub-goals × 属性列表迭代 | 9,000 次 Python 迭代 |

**关键约束**：phi 计算无法被 BLAS 化：
- **ENTITY phi**：`max cosine(doc.entity_embs, g.emb)`，每文档属性列表长度不等，无法构成规整矩阵
- **TIME phi**：Jaccard over time_ranges，逻辑运算，无法表达为矩阵乘法
- **NUMERIC phi**：近邻距离，同上

即使将 phi 逻辑移入 C 扩展，N × K_sg 次函数分发开销依然存在，无法收敛到单次 BLAS 调用的量级。实验观测（581×）已接近理论上限。

`doc_skyline`（K=500）检索仍需 128ms——比 cosine 全量检索慢 183 倍——因为 typed phi 的结构性开销与 K 线性相关，K 缩小 6× 仅带来 3× 提速。

**结论**：typed skyline retrieval 在延迟敏感场景中不具备竞争力，应放弃。

---

## 三个 Pivot 的共同问题

| Pivot | 匹配机制 | 跳过步骤 | 失败根因 |
|-------|----------|----------|----------|
| Query cache（答案） | cosine similarity | 检索 + 生成 | attribute blind → FP → 精度崩塌 |
| Query cache（检索） | cosine similarity | 检索 | attribute blind → 错误 doc_ids |
| Document Skyline Cache | typed phi（skyline） | 减少检索范围 | 结构性 500× 性能劣势；K 不足导致 recall 崩塌 |

三个方向的共同失败模式：**匹配粒度停留在语义层面，未能感知 attribute 约束**。

---

## 核心 Assumption：Attribute 信息对于匹配是必要的

上述所有失败都指向同一个根本缺陷：

> **当两个查询在语义结构相同、但关键 attribute（entity、time、numeric）不同时，cosine similarity 无法区分它们——而这恰好是绝大多数实际查询的情形。**

实验数据支撑（motivation.md Claim 3b）：

- HotpotQA：所有 FP 中，ENTITY mismatch 占 65%，TIME mismatch 占 28%
- PopQA：ENTITY mismatch 是唯一的 FP 驱动因素（cosine=0.88 的命中仍有 80% FP rate）
- 极端案例：`cos=1.000` 的完全重复查询，因知识库多值性依然返回错误答案

**Assumption**：如果缓存/检索系统能**显式感知并匹配 attribute**（entity、time、numeric、geo），则可以在保持高命中率的同时大幅降低 false positive rate。

这一 assumption 是进一步设计的基础，但目前尚未有任何一个 Pivot 在检索侧验证过它——因为：
- Pivot 1/2 在 query matching 层面使用 cosine，未分解 attribute
- Pivot 3 在 phi 计算中引入 typed attribute，但代价是结构性性能劣势，且在 HotpotQA 上 typed phi 与纯 cosine 精度相当（skyline_full EM=0.173 = cosine_full EM=0.173），尚未证明 attribute 感知带来精度提升

---

## 当前开放问题

1. **Attribute 感知是否真正提升检索精度？** 现有实验（无 `--enrich`）中 typed phi 退化为 cosine fallback，尚未验证"attribute 信息有用"这一核心 assumption。需要在 enriched corpus 上重测。

2. **如何在不引入结构性性能劣势的前提下感知 attribute？** Typed phi 的循环结构是死路；是否可以将 attribute 编码为额外的 embedding 维度，从而保留 BLAS 路径？

3. **缓存目标应该是什么？** 若生成耗时（~900ms）远大于检索耗时（<1ms），则跳过检索几乎没有意义——缓存的最大价值仍然是跳过生成。但跳过生成的前提是 attribute-level 精确匹配，这是当前 cosine cache 无法提供的。

---

## 验证实验：Enriched Corpus 下的检索精度对比

> **目的**：验证核心 assumption——在 DocEnricher 真正填充 attribute 字段（entity_embs/time_ranges/numeric_vals/geo_embs）后，typed phi 是否优于纯 cosine 检索。

### 实验设计

**Pivot 3 无 enrichment 实验的问题**：上一轮实验未启用 `--enrich`，导致所有文档的 attribute 字段均为空列表。此时 typed phi 完全 fallback 到 cosine similarity，`skyline_full` 与 `cosine_full` 等价，`doc_skyline`（K=500）因文档数不足导致精度崩塌——实验并未真正测试 attribute 感知。

**本轮修改**：

| 变更点 | 说明 |
|--------|------|
| `--enrich` 启用 | DocEnricher 用 spaCy NER 为每个文档提取并嵌入 entity/time/numeric/geo attribute |
| `--db-cache cache/hotpotqa_enriched.pkl` | 首次运行保存 enriched ContentDB，后续跳过重新 enrich |
| `--doc-skyline-k -1`（自动模式） | FPS 持续添加文档直至下一候选 cosine dist < 0.05，由数据自然决定缓存大小，不依赖超参数 K |
| DocumentSkylineCache 终止条件 | `min_dist < min_diversity`（默认 0.05）：当剩余文档与已选文档最近距离 < 0.05 时，认为属性空间已被充分覆盖，停止 |

**对比配置（4 configs，与上轮一致）**：

| Config | 检索方式 | 文档范围 |
|--------|----------|----------|
| `cosine_full` | 纯 cosine `M @ q` | 全量 ContentDB（~3000 docs） |
| `skyline_full` | Typed phi（entity/time/numeric/geo） | 全量 ContentDB |
| `doc_skyline` | Typed phi | DocumentSkylineCache（自动大小） |
| `doc_skyline_fallback` | Typed phi + cosine 补全 | DocumentSkylineCache 优先，全量补足 top-k |

**实验参数**：

| 参数 | 值 |
|------|-----|
| 数据集 | HotpotQA（多跳复杂问题） |
| 规模 | limit=300, seed=42 |
| 生成模型 | gpt-4.1-mini |
| 嵌入模型 | text-embedding-3-small (1536d) |
| Enrichment | ✅ spaCy NER + TextEncoder entity embeddings |
| ContentDB 缓存 | `cache/hotpotqa_enriched.pkl` |
| doc_skyline 终止 | auto（min_diversity=0.05） |
| 预计成本 | ~$1.00（LLM + embedding） |
| 预计时间 | ~76 min 首次（含 spaCy 约 46 min）；后续约 30 min |
| 结果目录 | `results/exp_retrieval_hotpotqa_300_enriched/` |

### 验证结果

**完整对比（两轮实验，HotpotQA, 300 queries）**：

| Config | EM（无 enrich） | EM（有 enrich） | F1（无 enrich） | F1（有 enrich） | Retr-P50（有 enrich） |
|---|---|---|---|---|---|
| `cosine_full` | **0.173** | **0.173** | **0.360** | 0.351 | **0.7ms** |
| `skyline_full` | 0.173 | 0.170 | 0.337 | 0.333 | 409ms |
| `doc_skyline` | 0.070 | 0.143 | 0.165 | 0.314 | 401ms |
| `doc_skyline_fallback` | 0.067 | 0.133 | 0.165 | 0.307 | 399ms |

*doc_skyline（有 enrich）自动选出 2918/2971 docs（98.2%），richness nonzero=100%*

**结论：**

1. **Enrich 对 `skyline_full` 无精度提升**：EM 0.173 → 0.170，与 cosine_full 持平。typed phi（entity embedding cosine、time Jaccard）没有带来精度收益，但检索耗时仍高 580×（409ms vs 0.7ms）。"attribute 感知提升检索精度"这一 assumption 在当前 phi 实现下**未被证实**。

2. **Enrich 对 doc_skyline 构建有帮助**：EM 0.070 → 0.143（+104%）——attribute 信息对**离线文档选择**有用，使 FPS 能选出属性更丰富的代表性文档。但精度仍低于 cosine_full，因 phi 阈值限制了有效召回。

3. **`doc_skyline_fallback` 在大 K 下适得其反**：mini_db 已接近全量（2918/2971），fallback 不仅无益，反而引入更多低分文档，EM 进一步下降（0.143 → 0.133）。

4. **当前 typed phi 是死路**：精度不优于 cosine，延迟劣 580×，两头均不占优势。根本原因见"结构性性能劣势"一节。

**下一步**：放弃当前 vector-based typed phi，改用 RAG-Sketch 启发的三维标量 phi（Attributes + Presence + Semantics），详见 `docs/skyline-retrieval-redesign.md`。

---

## 实验元数据（基线实验，无 enrichment）

| 参数 | 值 |
|------|-----|
| 数据集 | HotpotQA（多跳），PopQA（单跳模板型） |
| 规模 | limit=300, seed=42 |
| 生成模型 | gpt-4.1-mini |
| 嵌入模型 | text-embedding-3-small (1536d) |
| Enrichment | 无（typed phi 退化为 cosine fallback） |
| DocumentSkylineCache K | 500（占全量约 17%） |
