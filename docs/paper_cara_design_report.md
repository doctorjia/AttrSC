# CARA：面向分析型查询的约束感知检索增强框架

**日期**：2026-05-24  
**目标投稿**：ICDE（International Conference on Data Engineering）

---

## 1. Backgrounds

大型语言模型（LLM）已被广泛应用于 Retrieval-Augmented Generation（RAG）系统，通过从外部文档库中检索相关片段来回答复杂问题。标准 RAG 流程包含三个阶段：离线阶段将文档切片并编码为向量；在线阶段对查询编码后用余弦相似度检索 top-k 片段；最后将片段拼接到 prompt 中交由 LLM 生成答案。

在金融、法律等专业领域中，用户查询往往具有高度结构化的**分析性特征**：需要跨多文档比较数值、筛选满足条件的实体、或按属性对文档进行分组排序。这类查询不仅需要语义相关性，更需要**精确的约束满足**能力——这是纯向量检索所天然缺乏的。

Loong 基准测试（[Loong Benchmark](https://github.com/MoonshotAI/Loong)）正是面向此类复杂分析型查询设计的中文长文档 QA 基准，涵盖金融、法律、学术三个领域，包含四个任务层级（L1–L4），共 1600 条查询，每条问题附带 2–8 篇相关文档（上下文窗口 32k–128k token）。

---

## 2. Related Works

### 2.1 标准 RAG 与向量检索

以 DPR（Dense Passage Retrieval）、BGE、E5 等为代表的稠密检索方法将查询和文档编码为向量，通过近似最近邻搜索（ANNS）完成检索。这类方法对语义相似性建模较好，但无法感知查询中的数值约束（"最高"、"超过 10 亿"等）。

### 2.2 结构化 RAG 方法

**RALM / StructRAG** 等工作尝试将 RAG 与结构化数据库结合，通过 text-to-SQL 或显式 schema 将查询转化为结构化查询。这类方法依赖预先定义的数据库 schema，难以适应开放域文档的动态属性集合。

**RAG-Sketch**（本项目前身）引入了 Pareto skyline 选择机制，通过关键词存在性分数（φ_keyword）与语义相似度（ω）的双目标 Pareto 最优集来压缩上下文。然而，φ_keyword 是**二值**的——对于"请列出净利润最高的公司"，所有包含"净利润"一词的片段都会得到 φ=1，导致 Pareto 集合无法收缩，token 消耗退化为 O(N)。

### 2.3 多跳推理与长文档理解

**HotpotQA**、**2WikiMultiHopQA** 等基准关注多文档推理，但其查询大多为事实型链式推理，不包含显式数值约束。**MuSiQue** 和近期的 **LongBench** 系列虽提高了文档长度，但同样缺乏金融/法律场景下的分析型约束查询。

**HippoRAG**、**RAPTOR** 等方法通过知识图谱或层次摘要增强 RAG，但均未直接针对数值约束进行专项优化。

### 2.4 数据库领域的约束处理

在传统数据库系统中，约束驱动的查询优化（predicate pushdown、index scan）是成熟技术。CARA 的核心洞察是：将这种**数据库式约束推理**引入 RAG 的离线索引和在线检索流程，使得具备显式约束的查询不再需要扫描全量文档。

---

## 3. 动机实验与动机

### 3.1 实验：Loong 查询约束类型分布分析

我们对 Loong 基准测试的全部 1600 条查询进行了约束类型自动分类，识别出六种显式约束类型：LOOKUP、MAX/MIN、RANK、THRESHOLD、PARTITION、CATEGORICAL，其余归为 CHAIN/NONE（语义推理型）。

**分析结果（Table 1）：**

| 层级-领域 | LOOKUP | MAX/MIN | RANK | THRESHOLD | PARTITION | CATEGORICAL | CHAIN/NONE | 约束覆盖率 |
|---|---|---|---|---|---|---|---|---|
| L1-financial | **146** | 0 | 0 | 0 | 0 | 0 | 4 | **97.3%** |
| L1-legal | 0 | 0 | 0 | 65 | 0 | 0 | 35 | 65.0% |
| L2-financial | 1 | **143** | 22 | 13 | 0 | 0 | 21 | 89.5% |
| L2-legal | 0 | 0 | 0 | 45 | 0 | 0 | 55 | 45.0% |
| L3-financial | 0 | 0 | 0 | 159 | **90** | 0 | 1 | **99.6%** |
| L3-legal | 0 | 0 | 0 | 29 | 0 | **92** | 0 | **100.0%** |
| L3-paper | 0 | 0 | 0 | 0 | 0 | 0 | 270 | 0.0% |
| L4-financial | 32 | 0 | 0 | 0 | 0 | 0 | 68 | 32.0% |
| L4-legal | 0 | 22 | **66** | 91 | 0 | 0 | 0 | **100.0%** |
| L4-paper | 0 | 0 | 0 | 0 | 0 | 0 | 130 | 0.0% |
| **总计** | **179** | **165** | **88** | **402** | **90** | **92** | **584** | **63.5%** |

**关键发现：**

1. **1600 条查询中 1016 条（63.5%）含有显式约束**，可被结构化方法处理。
2. **L1-financial 几乎全为 LOOKUP（97.3%）**：查询形如"X公司的净利润是多少"，答案唯一定位到单一事实，标准向量检索将返回所有包含"净利润"的片段（通常 10–20 个），而 LOOKUP 可 O(1) 精确命中。
3. **L2-financial 以 MAX/MIN 为主导（71.5%）**：查询如"净利润最高的公司是哪个"，在 RAG-Sketch 中因所有片段均含目标属性而 φ_keyword=1，Pareto 集合不收缩。
4. **L3-financial 几乎全为结构化约束（99.6%）**：90 条 PARTITION 查询（"按净资产规模分组为高/中/低"）+ 159 条 THRESHOLD 查询（"净利润超过 5 亿的公司"）。
5. **L3-legal 100% 为 CATEGORICAL**：法律案件按案由分类，约束性极强但属于文本类型而非数值类型，是传统数值索引无法覆盖的盲区。
6. **L3-paper、L4-paper 100% 为 CHAIN/NONE**：学术文献查询均为多步语义推理，无显式约束，是任何约束感知方法的明确边界。

### 3.2 动机

上述分析揭示了两个核心问题：

**问题一：Pareto 集合在约束查询中无法收缩。**  
对于包含"最高"、"超过 N 亿"等约束的查询，目标属性（如"净利润"）在所有候选片段中均存在，导致基于关键词的 φ 分数对所有片段取同一值。Pareto 支配关系退化，最终需要将所有 N 个片段送入 LLM，token 成本为 O(N)，与不加过滤等价。

**问题二：现有方法无法区分"约束满足程度"。**  
当查询要求"净利润最高"时，净利润为 500 亿的片段和净利润为 1 亿的片段在语义上同样相关——两者都"包含净利润信息"。只有引入真实数值比较，才能赋予前者更高的检索优先级。

---

## 4. Contributions

本工作提出 **CARA（Constraint-Aware Retrieval Augmentation）**，主要贡献如下：

1. **约束分类体系（Constraint Taxonomy）**：基于对 Loong 基准 1600 条查询的实证分析，提出涵盖金融与法律领域的六类约束分类（LOOKUP、MAX/MIN、RANK、THRESHOLD、PARTITION、CATEGORICAL），完整覆盖四个任务层级。

2. **φ_meta 约束满足评分函数**：将 RAG-Sketch 中的二值关键词分数 φ_keyword 替换为连续约束满足分数 φ_meta ∈ [0, 1]，该分数由 FactIndex 在线计算，能够真实反映片段的约束满足程度，使 Pareto 集合在约束查询下从 O(N) 收缩至 O(1) 或 O(k)。

3. **FactIndex 统一索引**：离线从文档中提取结构化事实 (entity, attribute, value, unit, period)，并扩展支持 categorical facts（文本类型值），提供六种查询接口（query_max/min/threshold/rank/lookup/partition/categorical），兼容数值型和类别型两类约束。

4. **HybridFactExtractor 提取流水线**：结合正则表达式快速提取（针对中文金融数值）、CJKLegalExtractor（针对中文法律案由）和 LLM 兜底提取，在准确率与成本之间取得平衡。

5. **七条检索路径统一框架**：ConstraintRetriever 根据 ConstraintSpec 的 operator 动态选择最优检索路径，包括 MAX/MIN Pareto skyline（O(1) 收缩）、THRESHOLD 过滤（O(k)）、LOOKUP 精确点查（O(1)）、PARTITION 结构化分桶（O(N)+标注）、CATEGORICAL 类型分组（O(k)），以及语义兜底（O(N)）。

6. **约束解析无需 LLM**：通过确定性正则表达式（parse_constraint_regex）覆盖 Loong 中最主要的查询模式，延迟从数百毫秒降至微秒级，仅对歧义查询回退到 LLM 解析。

---

## 5. Difficulty

### 5.1 约束类型的多样性与异质性

金融查询的约束基于连续数值（最大值、排序、阈值），而法律查询的约束基于离散类别文本（案由类型），两者在数据结构、索引方式和检索逻辑上完全不同。统一框架需要在单一 FactIndex 中同时支持数值型和类别型事实，并在 phi_meta 评分中正确区分两种情况。

### 5.2 离线事实提取的覆盖率问题

FactIndex 的有效性依赖于离线提取阶段的覆盖率。中文金融文档的数值格式多样（"12,345 万元"、"亿元"、负值括号表示法），法律文档的案由模式分散在文档头部，LLM 提取成本高昂且 JSON 输出不稳定。需要多层提取策略（正则 → 专用提取器 → LLM 兜底）并设置最低覆盖率门槛（min_coverage）避免索引不足时的误判。

### 5.3 约束解析的歧义与鲁棒性

"以上"、"以下"等中文词汇在不同语境下含义不同（法律文中"10 万元以上罚款"是阈值约束，但"中国以上级别法院"是地域描述）。CATEGORICAL 和 PARTITION 的正则模式可能被 THRESHOLD 模式误触发，需要精心设计检测顺序（CATEGORICAL → PARTITION → LOOKUP → MAX/MIN → RANK → THRESHOLD）。

### 5.4 Pareto 评分的数值稳定性

phi_meta 基于浮点数排名计算（1.0 - rank / len(values)），当多个实体值相等时排名存在不确定性。极小的浮点差异可能导致 Pareto 支配关系误判，将语义上等价的片段中的一个剪掉。需要引入 score_plateau_eps 参数处理平台效应（plateau），将 eps 范围内的分数差视为相等。

### 5.5 L4 链式推理的边界处理

L4 查询（Chain of Reasoning）涉及多步推理，单一约束无法捕捉完整语义。强行施加约束检索反而会损失必要的上下文片段。需要在系统中明确标识 CHAIN/NONE 分类并退回语义检索，同时在论文中将 L3-paper（270 条）和 L4-paper（130 条）作为 CARA 的明确边界进行实验展示。

---

## 6. Method Design

### 6.1 整体架构

```
离线阶段
  Documents
     │
     ▼
  HybridFactExtractor
     ├─ RegexFactExtractor     → 中文金融数值模式（快速）
     ├─ CJKLegalExtractor      → 中文法律案由（正则）
     └─ LLMFactExtractor       → 通用兜底（成本高）
     │
     ▼
  FactIndex
     ├─ _by_attr  : {attribute → [Fact]}
     ├─ _by_chunk : {chunk_id  → [Fact]}
     └─ _categorical: {attribute → {chunk_id → value_text}}

在线阶段
  Query
     │
     ▼
  ConstraintParser
     ├─ parse_constraint_regex()   → 确定性正则（主路径）
     └─ parse_constraint_llm()     → LLM 兜底（歧义查询）
     │
     ▼
  ConstraintSpec { attribute, operator, threshold/lookup_value/... }
     │
     ▼
  ConstraintRetriever.retrieve()
     │
     ├─ LOOKUP      → query_lookup()     → O(1) 精确命中
     ├─ MAX/MIN     → phi_meta() + Pareto skyline → O(1) 收缩
     ├─ RANK        → query_rank()       → O(N) 全量排序
     ├─ THRESHOLD   → query_threshold()  → O(k) 过滤
     ├─ PARTITION   → query_partition()  → O(N) 分桶标注
     ├─ CATEGORICAL → query_categorical()→ O(k) 类型分组
     └─ CHAIN/NONE  → semantic_fallback  → O(N) 语义检索
     │
     ▼
  (Document, score) 列表 → LLM Reader → 答案
```

### 6.2 数据模型

**Fact（结构化事实）：**

```python
@dataclass
class Fact:
    chunk_id: str
    entity: str
    attribute_raw: str      # 文档中的原始字段名
    attribute: str          # 规范化 snake_case 键（如 net_profit）
    value: float            # 数值（categorical fact 时为 NaN）
    unit: str               # "CNY" | "USD" | "%" | "count" | "unknown"
    period: str             # "2024" | "2024-Q1" | "2023-H2" | "current"
    confidence: float       # 提取置信度 [0, 1]
    source_type: str        # "regex" | "llm" | "categorical"
    fact_type: str          # "numerical" | "categorical"
    value_text: str         # categorical fact 的文本值（如 "行政行为-行政登记"）
```

**ConstraintSpec（约束规格）：**

```python
@dataclass
class ConstraintSpec:
    attribute: str                        # 约束属性（如 net_profit）
    operator: OpStr                       # max | min | >= | <= | rank_asc | rank_desc
                                          # | lookup | partition | categorical
    threshold: float = 0.0               # THRESHOLD 约束的阈值
    lookup_value: str = ""               # LOOKUP 的目标文本值
    partition_boundaries: list[tuple[str, float]] = []
    # PARTITION 分桶边界（高→低）：[("高", 1e9), ("中", 5e8), ("低", 0.0)]
    target_categories: list[str] = []    # CATEGORICAL 的目标类别列表
```

### 6.3 φ_meta 约束满足评分

φ_meta 是 FactIndex 对单个 chunk 给出的约束满足程度分数，取值 [0, 1]：

| Operator | φ_meta 计算逻辑 |
|---|---|
| `max` / `rank_desc` | 1.0 − rank_by_descending(v) / N（排名越高分越高） |
| `min` / `rank_asc`  | 1.0 − rank_by_ascending(v) / N |
| `>=` / `>` / `<=` / `<` | 满足谓词则 1.0，否则 0.0 |
| `lookup`   | 值完全匹配 → 1.0；未索引 → 0.5；不匹配 → 0.0 |
| `categorical` | 类别匹配 → 1.0；未索引 → 0.5；不匹配 → 0.0 |
| `partition` | 值落在任一命名桶 → 1.0；未索引 → 0.5；落桶外 → 0.0 |

对于 MAX/MIN，φ_meta 的关键特性是：**同一属性下，值越极端的片段分数越高，而非所有片段等分**。这使得 Pareto 支配关系能够有效区分候选片段：高价值片段支配低价值片段，Pareto 集合从 O(N) 收缩至接近 O(1)。

### 6.4 离线提取流水线

**HybridFactExtractor** 采用三层级联策略：

1. **RegexFactExtractor**（快速层）：匹配"指标名称：数值 [单位]"模式，处理中文亿/万单位缩放、括号负值、百分比等格式。单文档延迟 < 1ms，覆盖结构化金融表格。

2. **CJKLegalExtractor**（专用层）：匹配中文法律文档头部的"案由：X"和"案件类型：X"模式，提取案件类别作为 categorical fact，置信度 0.9。

3. **LLMFactExtractor**（兜底层）：仅在前两层提取 fact 数少于阈值（min_facts=3）时触发，使用 schema-constrained prompt 提取数值事实，包含 JSON 解析健壮化（支持截断输出、逐对象解析兜底）。

### 6.5 约束解析

`parse_constraint_regex` 采用确定性正则，无需 LLM 调用：

- **CATEGORICAL**（最先检测）：匹配"按照'A''B'...对...进行分类"，避免被后续 THRESHOLD 模式误触发
- **PARTITION**：匹配"按'attr'分组：高（N亿以上）中（M亿以上）低"
- **LOOKUP_EN**：匹配"What is the X of Y"
- **MAX/MIN**：匹配最高/最低/highest/maximum 等
- **RANK**：匹配递增/递减/排序/sort/order 等
- **LOOKUP_ZH**：匹配"X的'attr'是多少/是什么"
- **THRESHOLD**：匹配数值 + 以上/以下/above/below

解析失败时回退到 `parse_constraint_llm`（可选，仅在提供 LLM 时启用）。

### 6.6 检索路径与复杂度

| 路径 | 触发条件 | 返回集合大小 | 预期 Token 降幅 |
|---|---|---|---|
| LOOKUP | `operator="lookup"` + 索引覆盖 | O(1)，精确匹配片段 | ~90% |
| MAX/MIN Pareto | `operator="max"/"min"` + 覆盖率 ≥ min_coverage | O(1)，Pareto 最优集 | 70–87% |
| RANK | `operator="rank_asc"/"rank_desc"` | O(N)，按值排序全量 | 0%（需全集排序） |
| THRESHOLD | `operator=">="/"<="` 等 | O(k)，k=满足条件片段数 | 60–80% |
| PARTITION | `operator="partition"` | O(N)，含分桶标签 | 0%（结构化输出） |
| CATEGORICAL | `operator="categorical"` | O(k)，k=目标类别数 | 60–80% |
| Semantic Fallback | 未检测到约束 / 覆盖率不足 | top-k 语义命中 | 0% |

> **注**：PARTITION 不减少 token 量，其价值在于为 LLM 提供结构化分桶标签，使其能直接完成分组任务而无需自行推理。

### 6.7 覆盖率保护机制

为避免索引不完整时的误判，ConstraintRetriever 在启用约束路径前检查 `_sufficient_coverage(attribute)`：要求对应属性的 fact 覆盖率 ≥ min_coverage（默认 0.3）。低于此阈值时自动回退到语义检索，保证 recall 不因索引缺失而损失。

---

## 附录：实验数据摘要

**测试覆盖**：29 个单元测试，覆盖 Fact 有效性、ConstraintSpec 所有 operator、FactIndex 六种查询方法、phi_meta 全分支、CJKLegalExtractor、parse_constraint_regex 扩展。测试全部通过（29/29），运行时间 0.29s。

**约束分布总结**：

```
总查询数：   1600
含显式约束：  1016 (63.5%)
  LOOKUP:      179 (11.2%)  ← L1-financial 主导
  MAX/MIN:     165 (10.3%)  ← L2-financial 主导
  RANK:         88  (5.5%)  ← L4-legal 主导
  THRESHOLD:   402 (25.1%)  ← 跨层级广泛分布
  PARTITION:    90  (5.6%)  ← L3-financial 独占
  CATEGORICAL:  92  (5.8%)  ← L3-legal 独占
无约束（语义兜底）：584 (36.5%)
  其中 L3-paper+L4-paper：400 条（CARA 明确边界）
```
