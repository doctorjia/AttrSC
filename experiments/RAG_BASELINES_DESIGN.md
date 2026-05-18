# Exp1 RAG 基线比较实验设计

## 1. 实验目标

在 HotpotQA 数据集上，对比 AttrHC 与以下 RAG 基线的端到端性能：
- **NaiveRAG** - 标准向量检索 + 生成
- **SelfRAG** - 按需检索 + 自我反思 (ICLR 2024)
- **DeepRAG** - LLM 驱动检索策略
- **GraphRAG** - 知识图谱增强 (Microsoft)
- **LightRAG** - 港大轻量图结构 RAG (2024)
- **HybridRAG** - 混合检索增强

## 2. 数据集

| 数据集 | 规模 | 特点 |
|--------|------|------|
| HotpotQA | 203,109 | 多跳推理问答 |
| PopQA | 14,267 | 开放域问答 |
| TimeQA | 41,172 | 时间敏感问答 |
| Natural Questions | 30,000+ | 真实用户查询 |

## 3. 评估指标

| 指标 | 描述 |
|------|------|
| **EM** | Exact Match 准确率 |
| **F1** | Token-level F1 分数 |
| **ASR** | Attribute Satisfaction Rate |
| **HCVR** | Hard Constraint Violation Rate |
| **Recall@k** | Top-k 检索召回率 |
| **P50/P95 Latency** | 延迟分布 |
| **Cache Hit Rate** | 缓存命中率 (仅 AttrHC) |

## 4. 基线实现

### 4.1 NaiveRAG (基线)
```
Query → Vector Retrieval (top-k) → LLM Generation → Answer
```
- 无缓存
- 标准密集检索
- 直接生成

### 4.2 SelfRAG 简化版
```
Query → [Is Retrieval Needed?] → If yes: Retrieve → Generate → [Critique Output]
                                                    ↓
                                              [If not useful: Retry]
```
- 使用 reflection tokens 判断检索必要性
- 评估检索内容相关性 (ISREL)
- 评估答案支持度 (ISSUP)
- 评估整体效用 (ISUSE)

### 4.3 DeepRAG 简化版
```
Query → LLM decides retrieval strategy → Multiple retrieval attempts → Critical synthesis
```
- LLM 决定是否需要检索
- 迭代检索直到满意
- 关键点综合

### 4.4 GraphRAG
```
Documents → Entity/Relation Extraction → Knowledge Graph → Graph Query → Generate
```
- 使用 LLM 提取实体和关系
- 构建知识图谱
- 图结构查询增强检索

### 4.5 LightRAG
```
Documents → Graph-based Index (Entity + Relations) → Dual-Level Retrieval → Generate
```
- 图基文本索引
- 局部 + 全局双层检索
- 增量更新

### 4.6 HybridRAG
```
Query → Vector Retrieval + KG Retrieval + BM25 → Score Fusion → Generate
```
- 多路召回融合
- 知识图谱 + 向量 + 关键词

### 4.7 AttrHC (ours)
```
Query → Decomposition → AttrHC Lookup (ALL/PARTIAL/NONE) → Content DB → Evaluator → Generate
```
- 属性级缓存
- 三态查询规划
- Skyline 缓存淘汰

## 5. 实验配置

### 5.1 模型配置（基于本地实际运行的模型列表）

#### Decomposer（查询分解器）
| Backend | Model | 说明 |
|---------|-------|------|
| `ollama` (default) | `qwen2.5:1.5b-instruct` | 本地轻量级分解器，默认配置 |
| `ollama` | `deepseek-r1:7b` | 更强但更慢的分解器 |
| `qwen_local` | `Qwen/Qwen2.5-7B-Instruct` | 本地 HuggingFace 版本 |
| `minimax` | `MiniMax-M2.7` | API 远程分解器 |

#### Generative Model（生成器）
| Backend | Model | 说明 |
|---------|-------|------|
| `ollama` (default) | `qwen2.5:7b-instruct` | 本地主力生成器，默认配置 |
| `ollama` | `deepseek-r1:7b` | 更强但更慢的生成器 |
| `qwen_local` | `Qwen/Qwen2.5-7B-Instruct` | 本地 HuggingFace transformers 版本 |
| `minimax` | `MiniMax-M2.7` | API 远程生成器（M2.7 大杯） |
| `openai_compat` | `gpt-4o-mini` / `gpt-4o` | OpenAI API 兼容端点 |
| `anthropic_compat` | `claude-3-5-sonnet` | Anthropic API 兼容端点 |

#### Embedding / Retriever
| Type | Model | Dim | 说明 |
|------|-------|-----|------|
| `local` (default) | `BAAI/bge-base-en-v1.5` | 768 | 本地 SentenceTransformer |
| `openai` | `text-embedding-3-small` | 1536 | OpenAI API |
| `openai` | `text-embedding-3-large` | 3072 | OpenAI API 高精度 |

#### 完整实验配置示例（本地默认）
```yaml
# Decomposer
decomp_backend: "ollama"
decomp_model: "qwen2.5:1.5b-instruct"
decomp_base_url: "http://127.0.0.1:11434/v1"

# Generator
backend: "ollama"
model: "qwen2.5:7b-instruct"
base_url: "http://127.0.0.1:11434/v1"

# Embedding
encoder_type: "local"
text_model: "BAAI/bge-base-en-v1.5"

# Retrieval
top_k: 8
similarity_threshold: 0.7

# Cache
capacity: 500  # AttrHC 缓存条目上限
```

#### MiniMax API 配置示例
```yaml
backend: "minimax"
model: "MiniMax-M2.7"
api_key_env: "ANTHROPIC_AUTH_TOKEN"
base_url: "https://api.minimaxi.com/anthropic"
```

#### OpenAI-Compatible 配置示例
```yaml
backend: "openai_compat"
model: "gpt-4o-mini"
base_url: "https://api.deepseek.com/v1"
api_key_env: "OPENAI_API_KEY"
```

### 5.2 数据集采样
```bash
# HotpotQA: 1000 条样本 (分层采样保证多跳难度分布)
--limit 1000 --dataset hotpotqa

# PopQA: 500 条样本
--limit 500 --dataset popqa
```

## 6. 实验命令

### 6.1 AttrHC（本地默认配置：Ollama qwen2.5）
```bash
python -m experiments.exp1_e2e \
    --dataset hotpotqa --limit 100 \
    --cache on --backend ollama \
    --model qwen2.5:7b-instruct \
    --decomp-backend ollama \
    --decomp-model qwen2.5:1.5b-instruct \
    --encoder-type local \
    --text-model BAAI/bge-base-en-v1.5 \
    --out results/exp1/hotpotqa
```

### 6.2 AttrHC（MiniMax API 配置）
```bash
python -m experiments.exp1_e2e \
    --dataset hotpotqa --limit 100 \
    --cache on --backend minimax \
    --model MiniMax-M2.7 \
    --encoder-type openai \
    --embedding-model text-embedding-3-large \
    --out results/exp1/hotpotqa
```

### 6.3 NaiveRAG (基线，Ollama qwen2.5)
```bash
python -m experiments.exp1_rag_baselines \
    --dataset hotpotqa --limit 100 \
    --baseline naive \
    --backend ollama \
    --model qwen2.5:7b-instruct \
    --encoder-type local \
    --embedding-model BAAI/bge-base-en-v1.5 \
    --out results/exp1_baselines/hotpotqa/naive
```

### 6.4 SelfRAG
```bash
python -m experiments.exp1_rag_baselines \
    --dataset hotpotqa --limit 100 \
    --baseline selfrag \
    --backend ollama \
    --model qwen2.5:7b-instruct \
    --encoder-type local \
    --embedding-model BAAI/bge-base-en-v1.5 \
    --out results/exp1_baselines/hotpotqa/selfrag
```

### 6.5 GraphRAG
```bash
python -m experiments.exp1_rag_baselines \
    --dataset hotpotqa --limit 100 \
    --baseline graphrag \
    --backend ollama \
    --model qwen2.5:7b-instruct \
    --encoder-type local \
    --embedding-model BAAI/bge-base-en-v1.5 \
    --out results/exp1_baselines/hotpotqa/graphrag
```

### 6.6 LightRAG
```bash
python -m experiments.exp1_rag_baselines \
    --dataset hotpotqa --limit 100 \
    --baseline lightrag \
    --backend ollama \
    --model qwen2.5:7b-instruct \
    --encoder-type local \
    --embedding-model BAAI/bge-base-en-v1.5 \
    --out results/exp1_baselines/hotpotqa/lightrag
```

### 6.7 HybridRAG
```bash
python -m experiments.exp1_rag_baselines \
    --dataset hotpotqa --limit 100 \
    --baseline hybrid \
    --backend ollama \
    --model qwen2.5:7b-instruct \
    --encoder-type local \
    --embedding-model BAAI/bge-base-en-v1.5 \
    --out results/exp1_baselines/hotpotqa/hybrid
```

### 6.8 DeepRAG
```bash
python -m experiments.exp1_rag_baselines \
    --dataset hotpotqa --limit 100 \
    --baseline deeprag \
    --backend ollama \
    --model qwen2.5:7b-instruct \
    --encoder-type local \
    --embedding-model BAAI/bge-base-en-v1.5 \
    --out results/exp1_baselines/hotpotqa/deeprag
```

## 7. 结果汇总

运行所有基线后，汇总到一张表：

| Method | EM | F1 | ASR | HCVR | P50 Latency | Cache Hit |
|--------|-----|-----|------|------|-------------|-----------|
| NaiveRAG | x.xx | x.xx | - | - | xxx ms | - |
| SelfRAG | x.xx | x.xx | x.xx | x.xx | xxx ms | - |
| DeepRAG | x.xx | x.xx | x.xx | x.xx | xxx ms | - |
| GraphRAG | x.xx | x.xx | - | - | xxx ms | - |
| LightRAG | x.xx | x.xx | - | - | xxx ms | - |
| HybridRAG | x.xx | x.xx | - | - | xxx ms | - |
| **AttrHC** | **x.xx** | **x.xx** | **x.xx** | **x.xx** | **xxx ms** | **xx%** |

## 8. 时间估算

| 基线 | 实现难度 | HotpotQA 100条耗时 |
|------|----------|-------------------|
| NaiveRAG | 低 | ~30 min |
| SelfRAG | 中 | ~45 min |
| DeepRAG | 中 | ~45 min |
| GraphRAG | 高 | ~60 min |
| LightRAG | 高 | ~60 min |
| HybridRAG | 中高 | ~50 min |
| AttrHC | - | ~45 min |

## 9. 关键风险

1. **SelfRAG 需要特殊 token 支持** - 可能需要微调模型
2. **GraphRAG/LightRAG 索引构建耗时** - 需要预先处理
3. **DeepRAG 迭代次数不确定** - 需要设置最大轮次
4. **MiniMax API 速率限制** - 需要控制并发

## 10. 下一步行动

1. [x] 实现 `experiments/exp1_rag_baselines.py` 框架 ✅
2. [x] 实现 NaiveRAG 基线 ✅
3. [x] 实现 SelfRAG 简化版 ✅
4. [x] 实现 GraphRAG 简化版 ✅
5. [x] 实现 LightRAG 简化版 ✅
6. [x] 实现 HybridRAG ✅
7. [x] 实现 DeepRAG ✅
8. [x] 更新 RAG_BASELINES_DESIGN.md 模型配置（适配本地实际模型） ✅
9. [ ] 运行 HotpotQA 100 条对比实验（使用 nohup 后台运行）
10. [ ] 汇总结果并可视化