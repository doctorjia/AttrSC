# AttrHC 项目规划方案

> 基于 `AttrHC.pdf`（Attribute Historical Cache for RAG）的设计文档与实验设置，对整体 Python 代码与实验代码进行规划。
> 现有 `~/Documents/AttrRAG/` 提供了部分前置原型（BERT 嵌入、向量库、HSSP-SG 缓存、LLM-judge 评估器、四个数据集 loader），但**未覆盖** AttrHC 的核心新贡献：
> 1) 基于查询分解的 lookup-retrieval 三态规划（ALL / PARTIAL / NONE）；
> 2) 基于属性 Skyline 的缓存淘汰（4 维静态向量 + 贪心 HSSP）；
> 3) 历史查询驱动的内容验证器 + 受预算约束的二次检索回路。

---

## 1. 项目概述

| 项目 | 内容 |
|---|---|
| 目标 | 实现论文 AttrHC 的完整 Python 系统 + 6 个实验脚本，并产出可用于论文的图表/表格 |
| 关键交付物 | (a) `attrhc/` 核心库；(b) `experiments/exp1~exp6/` 实验脚本；(c) 数据预处理流水线；(d) 结果汇总 & 绘图工具 |
| 数据集 | CRAG (2,706) / PopQA (14,267) / HotpotQA (203,109) / TimeQA (41,172) / Loong (1,600) |
| 基线方法 | NaiveRAG, SelfRAG, DeepRAG, GraphRAG, LightRAG; LRU/LFU/Semantic Query Cache/RAGCache/PROXIMITY/Diversity；DeepSeek-V3, Qwen3-Instruct, Qwen2.5-7B-Instruct, GPT-4o |
| 工程量估计 | 约 4-6 周（核心系统 2 周 + 实验 2-3 周 + 调试 & 写作 1 周）|

---

## 2. PDF 关键设计要点（开发依据）

### 2.1 框架（slide 10）
四个阶段：**Query Decomposition → AttrHC（Lookup-ALL / PARTIAL / NONE）→ Content Database（Indexing + Retrieval）→ Evaluator（Content Eval + Cache Dropout）**。

### 2.2 自适应查询分解（slides 11-12）
- 4 阶段：Schema-constrained LLM 抽取 → 类型特定编码 → Active-type masking → 自适应再 prompt（2-shot）。
- 4 类 schema：实体/类别、时间、数值/地理、原始文本兜底。
- 子目标 = `(type_l, a_l, op_l)`，覆盖谓词 `Cover(C, g_l) = 1 ⇔ ∃(d,i,j)∈I(C): type_i=type_l ∧ cos(a_ij, a_l) ≥ λ_cov`。
- 训练目标：typed-set Jaccard + out-of-range 惩罚。

### 2.3 三态查询缓存（slides 13-14）
- **Lookup-ALL**：`S* = argmin |S| s.t. Cover(S) ⊇ G(q̃)` —— Min Set Cover，用 cost-scaled greedy 得 H(|G|)-近似。**完全跳过检索**。
- **Lookup-PARTIAL**：构建 plan 索引 `P(q̃) = {(d_t, i_t, region_t, w_t)}`，仅在 `{d_t} ∩ region_t` 上检索；通过 PMI 扩展 + 子目标一致性重排。
- **Lookup-NONE**：完全检索回退。

### 2.4 Skyline 缓存淘汰（slides 15-19）
- 4 维静态向量 `φ(C) = (r, c, b, e)`：
  - `r = e^(-λ·Δt)` 衰减时新性
  - `c = #accepts/#uses` 评估器接受率
  - `b = |distinct attribute types|` 覆盖宽度
  - `e = |I(C)|` 证据丰度
- 维护准则：`max HV_r(S), |S|≤n` —— HSSP，#P-hard / NP-hard，用 (1−1/e−ε) 贪心。
- 在线快近似：`Δ̂HV(v) ≈ ∏(φ_k(v) − r_k)+ · surv(v, SKY_stat)`，O(1) 每候选。
- d=4 选择基于 4 条公理（A1~A4）+ Bentley-Kung-Thompson 大数定律下的最优 d* ≈ 1+log(n·α⁻¹)/log log n。

### 2.5 Evaluator（slide 9 + 框架图）
- LLM-as-judge 异步运行，反馈到 `c(C)`；
- 至多一次扩大 γ 的二次检索；
- EWMA 更新避免置信震荡。

---

## 3. 仓库结构（建议）

```
AttrHC/
├── PLAN.md                     # 本文档
├── README.md
├── pyproject.toml              # 依赖
├── attrhc/                     # 核心库
│   ├── __init__.py
│   ├── config.py               # 全局配置 (路径/超参)
│   ├── encoders/
│   │   ├── text_encoder.py     # SentenceTransformer / BGE
│   │   ├── time_encoder.py     # 时间区间归一化
│   │   ├── geo_encoder.py      # 地理坐标归一化
│   │   └── numeric_encoder.py  # 数值归一化
│   ├── decompose/
│   │   ├── schema.py           # Pydantic schema (entity/time/numeric/geo/raw)
│   │   ├── prompts.py          # 0/2-shot prompts + ICL example pool
│   │   ├── decomposer.py       # 主入口 f: q̃ → G(q̃)
│   │   └── refiner.py          # 自适应再 prompt 逻辑
│   ├── cache/
│   │   ├── entry.py            # CacheEntry (φ, I, attributes, embeddings)
│   │   ├── attrhc.py           # 主缓存：lookup_all/lookup_partial/lookup_none
│   │   ├── set_cover.py        # 子模贪心 Min Set Cover
│   │   ├── plan_index.py       # M_attr / M_doc + PMI 扩展
│   │   └── skyline/
│   │       ├── dominance.py    # 4 维支配
│   │       ├── hssp.py         # 精确 HSSP（小规模 baseline）
│   │       ├── greedy_hv.py    # 贪心 HV 近似 + bounding-box 加速
│   │       └── maintainer.py   # 增量维护 + EWMA 更新 r,c,b,e
│   ├── retrieval/
│   │   ├── content_db.py       # 复用/重写 vecdb 接口
│   │   ├── retriever.py        # 标准向量检索
│   │   └── plan_retriever.py   # plan-restricted retrieval
│   ├── evaluator/
│   │   ├── judge.py            # LLM-as-judge prompt + 异步队列
│   │   ├── retry.py            # 1-step 二次检索逻辑
│   │   └── feedback.py         # EWMA 更新 c(C)
│   ├── rag/
│   │   ├── pipeline.py         # 端到端 (decompose→AttrHC→retrieve→generate→evaluate)
│   │   └── prompts.py          # 生成 prompt 模板
│   ├── llm/
│   │   ├── base.py             # 统一接口
│   │   ├── deepseek.py
│   │   ├── qwen.py
│   │   ├── openai.py           # GPT-4o
│   │   └── local_hf.py         # Qwen2.5-7B 本地
│   ├── metrics/
│   │   ├── qa.py               # EM / F1
│   │   ├── attr.py             # ASR / HCVR
│   │   ├── recall.py           # Recall@k
│   │   └── latency.py          # P50 / P95
│   └── utils/
│       ├── logging.py
│       ├── timing.py           # 异步定时器
│       └── seed.py
├── baselines/
│   ├── rag/                    # NaiveRAG / SelfRAG / DeepRAG / GraphRAG / LightRAG 适配器
│   ├── cache/                  # LRU / LFU / SemanticCache / RAGCache / PROXIMITY / Diversity
│   └── README.md
├── data_pipeline/
│   ├── load_crag.py            # 复用/适配 AttrRAG/data.py 模式
│   ├── load_popqa.py
│   ├── load_hotpotqa.py
│   ├── load_timeqa.py
│   ├── load_loong.py           # 新增
│   └── perturbation.py         # exp3 噪声注入器
├── experiments/
│   ├── common.py               # runner / config dataclass / sweep helper
│   ├── exp1_e2e.py             # 端到端 QA + 效率
│   ├── exp2_cache.py           # 缓存策略对比
│   ├── exp3_robustness.py      # parser 噪声注入
│   ├── exp4_generator.py       # 生成器灵敏度
│   ├── exp5_hssp_scale.py      # HSSP 维度 & 缓存规模
│   ├── exp6_param_sweep.py     # k / α / λ 扫描
│   └── analyze/                # 结果聚合 + 绘图
│       ├── tables.py
│       └── plots.py
├── configs/                    # YAML 配置（每实验一份）
├── scripts/                    # 一键运行 shell 脚本
├── tests/                      # 关键模块单测
└── results/                    # 实验产物 (csv/json/png) — gitignore
```

---

## 4. 实施路径（分阶段）

### Phase 0 — 准备（0.5 天）
1. 初始化仓库结构 + `pyproject.toml`（torch, transformers, sentence-transformers, sklearn, datasets, pydantic, numpy, scipy, faiss-cpu, openai, vllm/transformers 推理后端，pytest）。
2. 写 `attrhc/config.py`、统一 logging、随机种子。
3. 复制 `AttrRAG/data.py` 作为 loader 的起点（公开数据集、不依赖修改原仓库），并新增 Loong loader。

**里程碑**：`python -m attrhc --version` 可跑；五个数据集均能加载首批样本。

### Phase 1 — 核心模块（约 5-7 天）

**P1.1 编码器与查询分解（2 天）**
- 实现 4 类型编码器：文本（all-MiniLM-L6-v2 / BGE-base，可切换 BERT）、时间（ISO 区间 → 归一化向量）、数值/地理（标量归一化 + 类型嵌入）。
- Schema-constrained LLM 调用（Pydantic schema + JSON mode）；2-shot ICL 池 + 自适应再 prompt（基于置信度 & 子目标计数）。
- 单测：每类 5 个样例 → 期望 schema 正确。

**P1.2 缓存核心（2 天）**
- `CacheEntry` 数据类：embeddings、attributes（按类型分桶）、`I(C)` 证据指针、4 维 φ。
- `attrhc.lookup(q̃)`：先 skyline 候选过滤 → 子模贪心 set cover → 决策 ALL/PARTIAL/NONE。
- `set_cover.py`：`Cover(C, g)` 谓词 + cost-scaled greedy，证书 H(|G|)-近似。
- `plan_index.py`：离线建 `M_attr`（属性→文档倒排）+ `M_doc`（PMI 共现）。

**P1.3 Skyline 维护（1.5 天）**
- 精确 HSSP（小 n，作为 ground truth）：枚举 + Lebesgue 测度精算。
- 贪心 HSSP：bounding-box 边际近似，每候选 O(1)；维护 per-dim skyline 索引。
- 增量更新：插入新 entry 时只重算受影响的 dim；EWMA 更新 c(C)。

**P1.4 Evaluator（1 天）**
- LLM-as-judge prompt（复用 AttrRAG/rag.py 的格式作为参考但独立实现）；异步队列（asyncio + 速率限制）。
- 二次检索：γ 扩大 1.5×；最多 1 轮。
- 反馈写回 c(C)：EWMA β=0.3。

**P1.5 端到端管线（1 天）**
- `rag/pipeline.py` 串起：decompose → AttrHC.lookup → 视情况 retrieve → generate → evaluate → cache.update。
- 统计字段：cache_hit_type, retrieval_latency, gen_latency, e2e_latency。

**Phase 1 验收标准**：单条 query 能跑通 ALL/PARTIAL/NONE 三个分支；缓存大小达上限时能正确淘汰。

### Phase 2 — 基线与基础设施（约 3-4 天）

**P2.1 缓存基线（1 天）**：LRU、LFU、Semantic Query Cache（GPTCache 风格单查找）、Diversity（FIFO + 余弦多样性）、PROXIMITY 适配（基于 query 相似度的 KV/文档复用）、RAGCache 简化版。

**P2.2 RAG 基线（1.5 天）**：NaiveRAG（已有）、SelfRAG（critique tokens 简化版）、DeepRAG（迭代分解）、GraphRAG / LightRAG（图检索，可选 NetworkX 简化）。优先级：NaiveRAG > SelfRAG > DeepRAG > GraphRAG/LightRAG。

**P2.3 LLM 适配层（0.5 天）**：DeepSeek-V3 API、Qwen 系列（API + vLLM）、GPT-4o、本地 Qwen2.5-7B（HF transformers）。

**P2.4 度量 & 实验框架（1 天）**：EM/F1/ASR/HCVR/Recall@k；P50/P95 计时器；YAML 配置 + 实验 runner。

### Phase 3 — 实验运行（约 5-7 天）

| 实验 | 主要变量 | 数据 | 估时 | 输出 |
|---|---|---|---|---|
| Exp1 端到端 | RAG 基线 + AttrRAG 全/Hybrid | 全 5 个 | 2 天 | 性能表 + 效率柱状图 |
| Exp2 缓存策略 | 7 种缓存 | 全 5 个 | 1.5 天 | 对比表 + hit-rate vs latency |
| Exp3 解析鲁棒性 | 5 类噪声 × 3-4 比例 | 全 5 个 | 1 天 | 退化曲线 + case study |
| Exp4 生成器灵敏度 | 4 个模型 | CRAG/PopQA（其余如有时间）| 0.5 天 | 扩展 Table 5 |
| Exp5 HSSP 缩放 | n×d_hv 矩阵 | 全 5 个 | 1.5 天 | 缩放表 + 曲线 |
| Exp6 参数扫描 | k / α / λ | 全 5 个 | 0.5-1 天 | 参数曲线图 |

每个实验脚本结构统一：
```python
def run(cfg) -> ResultRow: ...
def main(): grid_search(cfg) → results_df.to_csv() → plot()
```

### Phase 4 — 收尾（1-2 天）
- 单元测试覆盖核心模块（target ≥60% 覆盖率）。
- 结果聚合脚本（生成论文 ready 的 LaTeX 表 + matplotlib 图）。
- README + 复现指南。

---

## 5. 关键风险与依赖

| 风险 | 影响 | 缓解 |
|---|---|---|
| HotpotQA 20 万 query 跑全量过慢 | Exp1/Exp2 延期 | 分层抽样（每难度 2k）；Loong + CRAG 优先做完整规模 |
| Loong 公开 loader 缺失 | 数据集 4/5 | 优先用 HuggingFace 同名 dataset；如无则跳过并在论文标注 |
| LLM API 配额（GPT-4o, DeepSeek-V3）| Exp4 阻塞 | 用 vllm 跑 Qwen 系列做主力；GPT-4o 只跑核心子集 |
| Schema-constrained LLM 抽取在长尾上脆弱 | Exp3 退化曲线难看 | 严格遵循 PDF：closed schema + type checking + 2-shot 兜底 |
| 精确 HSSP 在 d=4, n>1000 不可计算 | Exp5 baseline 缺失 | 仅在 n≤200 跑精确，n 更大处只对比贪心 vs LRU/LFU |
| 缓存对比公平性（相同 retriever/generator）| Exp2 结论受质疑 | 实现明确的 controlled-variable 装置；写在 `experiments/common.py` |
| 与 AttrRAG/ 的关系 | 可能产生混淆 | AttrHC 作为独立仓库，仅参考 AttrRAG 设计模式，不修改其文件 |

---

## 6. 决定点（请你确认）

为避免方向偏差，以下几个范围/优先级问题需要你拍板：

**Q1. 实施范围**
- A. 先实现核心 AttrHC 系统（Phase 0+1），跑通端到端单条 query；实验代码先搭脚手架，逐个实验后续再补
- B. 同时实现核心系统 + 至少 Exp1 + Exp2（最关键的两个实验）
- C. 一次性把核心 + 6 个实验全实现到可运行（工程量最大）

**Q2. 编码器选型**
- A. 沿用 AttrRAG 的 `bert-base-uncased`（768d）以保持兼容
- B. 升级到 sentence-transformers `all-MiniLM-L6-v2`（384d，更快）或 `BAAI/bge-base-en-v1.5`（768d，更强）

**Q3. LLM 后端**
- A. 全部走 API（DeepSeek/OpenAI），代码最简单，需要 API key
- B. 主力用本地 `transformers` + Qwen2.5-7B，API 仅做 GPT-4o 的少量调用

**Q4. 是否需要参考开源 skyline / semantic cache 项目**
- A. 需要，先 WebFetch 调研（GPTCache, vCache, pymoo 的 HV 实现）再开工
- B. 不需要，按 PDF 公式直接实现

**Q5. 与现有 `~/Documents/AttrRAG/` 的关系**
- A. AttrHC 完全独立新建，不依赖也不修改 AttrRAG（推荐）
- B. AttrHC 直接 import AttrRAG 模块作为部分基线
- C. 把 AttrRAG 的可复用部分（loader、metrics）拷贝并改写到 AttrHC 内

---

## 7. 立即可做的下一步

得到 Q1-Q5 答复后，我会：
1. 创建 `AttrHC/` 仓库骨架 + `pyproject.toml`；
2. 按 P1.1~P1.5 顺序实现核心模块，每个模块附最小单测；
3. 边写边把进度写到 `experiments/exp_*` 的 stub，方便并行追踪。
