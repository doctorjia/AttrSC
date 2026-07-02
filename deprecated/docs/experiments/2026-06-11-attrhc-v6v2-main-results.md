# AttrSC v6v2 Main Eval — 12 Systems Full Report

**日期：** 2026-06-11  
**状态：** 完成  
**实验目录：** `results/v6v2_attrhc_only/`（attrsc_static + attrsc_adaptive）、`results/v6v2_baselines/`（其余 10 个系统）  
**日志：** `logs/v6v2_attrhc_only.log`、`logs/v6v2_baselines.log`

---

## 背景

本次实验是首次在 **AttrRetriever（新两层架构）** 下运行 v6v2 数据集的 12 系统端到端评估，启用 cache eviction（`write_back=True`）。  
之前的 `results/v6_v2_main/` 基于已删除的 SkylineRetriever + three_signal 三信号架构；本次结果代表新架构的完整基准线。

### 架构变更（相对旧 v6_v2_main）

| 组件 | 旧（v6_v2_main） | 新（本次） |
|------|-----------------|-----------|
| Retriever | `SkylineRetriever`（Pareto + 三信号） | `AttrRetriever`（typed AND-filter + cosine re-rank） |
| Tier-1 gate | Pareto dominance（ω, φ_attr, φ_pres） | 类型化 AND-filter（entity/time/numeric/geo 逐类硬匹配） |
| Tier-2 | cosine ≥ 0.85 | cosine ≥ 0.85（不变） |
| Cache eviction | 关闭 | 开启（write_back=True，capacity=200） |

### 本次运行修复的 Bug

1. **`CacheEntry` 缺少 learner 字段**（`learner_observations`、`learner_coefs`、`learner_pending`）  
   — 添加到 `attrhc/cache/entry.py`，adaptive 才能正常运行
2. **`three_signal.py` 循环导入**  
   — 将 `from .skyline.typed_skyline import compute_omega` 改为延迟导入（`_compute_omega_lazy`）

---

## 实验配置

### attrsc_static + attrsc_adaptive

```
python -m experiments.exp_v7_main
  --warmup-file          cache/crag_balanced/warmup.jsonl
  --warmup-paraphrase-file cache/crag_balanced_v2/warmup/calibration_paras.jsonl
  --warmup-hn-file       cache/crag_balanced_v2/warmup/calibration_hn.jsonl
  --test-paraphrase      cache/crag_balanced_v2/test/test_paraphrase.jsonl
  --test-hn              cache/crag_balanced_v2/test/test_hn.jsonl
  --test-novel           cache/crag_balanced_v2/test/test_novel.jsonl
  --crag-dir             cache/crag_balanced
  --db-cache             cache/crag_enriched_local.pkl
  --capacity 200  --threshold 0.85
  --backend openai_compat  --model gpt-4.1-mini
  --systems attrsc_static attrsc_adaptive
```

### 其余 10 个 baselines（额外加 `--write-back`）

```
python -m experiments.exp_v7_main
  [同上参数]
  --write-back
  --systems gptcache_off gptcache_on vcache_static vcache_verified attrsc_off
            gencache category_cache context_cache cortex krites
```

---

## 数据集说明

**Warmup（注入 cache 的已知 Q&A 对）：**
- 200 条 originals（`cache/crag_balanced/warmup.jsonl`）
- 1658 条 paraphrase calibration（`crag_balanced_v2/warmup/calibration_paras.jsonl`）
- 125 条 hard_neg calibration（`crag_balanced_v2/warmup/calibration_hn.jsonl`）
- attrsc_adaptive 额外用全部 1983 条做 PerEntryOnlineLearner 校准

**Test（4 层次，共 954 条）：**

| 层次 | n | 说明 |
|------|---|------|
| paraphrase | 362 | 语义等价改写，期望命中（hit=1 是正确行为） |
| hard_neg | 119 | 类型化负样本（condition_swap / comparison_neg / false_premise），期望未命中 |
| high_cos_hn | 273 | BGE cosine > 0.85 的高相似度负样本（最难区分），期望未命中 |
| novel | 200 | 全新问题，不在 warmup 中，期望未命中 |

**EHR 定义：** `(2 × para_hits − total_hits) / n_total`  
奖励正确 paraphrase 命中，惩罚 hard_neg/high_cos_hn/novel 的错误命中。EHR > 0 表示系统对有效复用的贡献超过噪声伤害。

---

## 12 系统总体结果

> **FP Rate** = 命中中 F1 < 0.5 的比例（serving wrong cached answer）。  
> **cache_ans_F1** = 命中行的平均 F1（衡量已命中答案的质量）。

| 系统 | F1 | EM | Hit | FP | EHR | LLM calls | cache_ans_F1 | p50 (ms) |
|------|----|----|-----|----|-----|-----------|--------------|----------|
| **gptcache_off** | 0.234 | 0.051 | 0.000 | 0.000 | +0.000 | 954 | — | 926 |
| **attrsc_off** | 0.224 | 0.046 | 0.000 | 0.000 | +0.000 | 954 | — | 1022 |
| **vcache_verified** | 0.234 | 0.055 | 0.002 | 1.000 | −0.002 | 952 | 0.000 | 971 |
| **cortex** | 0.435 | 0.316 | 0.299 | 0.046 | **+0.253** | 669 | 0.956 | 1018 |
| **attrsc_adaptive** | 0.342 | 0.207 | 0.230 | 0.237 | **+0.104** | 735 | 0.762 | 1031 |
| **attrsc_static** | 0.406 | 0.306 | 0.468 | 0.359 | **+0.071** | 508 | 0.650 | 52 |
| **category_cache** | 0.475 | 0.408 | 0.682 | 0.399 | +0.035 | 303 | 0.606 | 69 |
| **context_cache** | 0.476 | 0.410 | 0.682 | 0.399 | +0.035 | 303 | 0.606 | 69 |
| **gptcache_on** | 0.445 | 0.364 | 0.606 | 0.408 | +0.017 | 376 | 0.593 | 81 |
| **gencache** | 0.478 | 0.419 | 0.738 | 0.415 | +0.006 | 250 | 0.588 | 90 |
| **vcache_static** | 0.452 | 0.387 | 0.675 | 0.426 | −0.002 | 310 | 0.584 | 25 |
| **krites** | 0.471 | 0.404 | 0.794 | 0.472 | −0.068 | 197 | 0.537 | 69 |

---

## 按层次详细数据

### paraphrase（n=362，期望 hit=1）

| 系统 | Hit | FP | F1 | EM | p50 (ms) |
|------|-----|----|-----|-----|----------|
| gptcache_off | 0.000 | — | 0.244 | 0.044 | 914 |
| attrsc_off | 0.000 | — | 0.239 | 0.039 | 1028 |
| vcache_verified | 0.000 | — | 0.246 | 0.047 | 971 |
| cortex | 0.727 | 0.000 | **0.777** | 0.738 | 768 |
| attrsc_adaptive | 0.439 | 0.025 | 0.557 | 0.453 | 842 |
| attrsc_static | 0.710 | 0.000 | 0.779 | 0.713 | 52 |
| category_cache | 0.945 | 0.000 | 0.952 | 0.948 | 68 |
| context_cache | 0.945 | 0.000 | 0.952 | 0.948 | 69 |
| gptcache_on | 0.820 | 0.000 | 0.856 | 0.829 | 76 |
| gencache | **0.981** | 0.000 | **0.982** | **0.981** | 89 |
| vcache_static | 0.887 | 0.000 | 0.901 | 0.892 | 24 |
| krites | 0.956 | 0.012 | 0.949 | 0.945 | 69 |

### hard_neg（n=119，期望 hit=0）

| 系统 | Hit | FP | F1 | EM | p50 (ms) |
|------|-----|----|-----|-----|----------|
| gptcache_off | 0.000 | — | 0.277 | 0.042 | 895 |
| attrsc_off | 0.000 | — | 0.283 | 0.042 | 1070 |
| vcache_verified | 0.008 | 1.000 | 0.280 | 0.050 | 939 |
| **cortex** | 0.050 | 0.667 | 0.281 | 0.042 | 1241 |
| **attrsc_adaptive** | **0.050** | 0.667 | **0.291** | **0.059** | 1207 |
| **attrsc_static** | 0.345 | 0.707 | 0.262 | 0.042 | 901 |
| category_cache | 0.597 | 0.817 | 0.248 | 0.034 | 71 |
| context_cache | 0.597 | 0.817 | 0.243 | 0.034 | 72 |
| gptcache_on | 0.597 | 0.817 | 0.247 | 0.034 | 81 |
| gencache | 0.748 | 0.775 | 0.224 | 0.025 | 90 |
| vcache_static | 0.681 | 0.815 | 0.227 | 0.034 | 24 |
| krites | 0.681 | 0.815 | 0.247 | 0.034 | 70 |

### high_cos_hn（n=273，期望 hit=0）

| 系统 | Hit | FP | F1 | EM | p50 (ms) |
|------|-----|----|-----|-----|----------|
| gptcache_off | 0.000 | — | 0.266 | 0.040 | 908 |
| attrsc_off | 0.000 | — | 0.240 | 0.037 | 980 |
| vcache_verified | 0.000 | — | 0.260 | 0.044 | 975 |
| **cortex** | 0.059 | 0.563 | 0.258 | 0.044 | 1556 |
| **attrsc_adaptive** | 0.150 | **0.781** | 0.230 | 0.044 | 1057 |
| **attrsc_static** | 0.542 | 0.885 | 0.167 | 0.051 | 60 |
| category_cache | 0.861 | 0.855 | 0.175 | 0.088 | 68 |
| context_cache | 0.861 | 0.855 | 0.176 | 0.088 | 69 |
| gptcache_on | 0.762 | 0.856 | 0.200 | 0.092 | 76 |
| gencache | 0.927 | 0.862 | 0.164 | 0.092 | 89 |
| vcache_static | 0.865 | 0.864 | 0.175 | 0.088 | 24 |
| krites | 0.865 | 0.856 | 0.175 | 0.088 | 69 |

### novel（n=200，期望 hit=0）

| 系统 | Hit | FP | F1 | EM | p50 (ms) |
|------|-----|----|-----|-----|----------|
| gptcache_off | 0.000 | — | 0.148 | 0.085 | 979 |
| attrsc_off | 0.000 | — | 0.141 | 0.075 | 1034 |
| vcache_verified | 0.005 | 1.000 | 0.148 | 0.085 | 972 |
| **cortex** | **0.000** | — | 0.149 | 0.085 | 1000 |
| **attrsc_adaptive** | 0.065 | 0.923 | 0.135 | 0.070 | 1121 |
| **attrsc_static** | **0.000** | — | 0.142 | 0.075 | 1074 |
| category_cache | 0.015 | 0.333 | 0.154 | 0.090 | 1015 |
| context_cache | 0.015 | 0.333 | 0.163 | 0.100 | 1018 |
| gptcache_on | 0.010 | 0.000 | 0.153 | 0.090 | 1092 |
| gencache | 0.035 | 0.714 | 0.145 | 0.085 | 977 |
| vcache_static | 0.030 | 0.667 | 0.150 | 0.090 | 962 |
| krites | 0.470 | 0.904 | 0.141 | 0.075 | 1444 |

---

## 主要发现与分析

### 1. EHR 排序揭示真正的区分能力

按 EHR 降序排列系统，可以清晰看到缓存系统在"复用效益 vs 错误污染"上的折中：

- **cortex（+0.253）**：唯一显著正 EHR 的 baseline。LLM-as-judge 验证的高精度（FP=4.6%）带来 EHR 大幅优势，但代价是低命中率（hit=29.9%）和接近 gptcache_off 的 LLM 调用量（669 次）。
- **attrsc_adaptive（+0.104）**：新架构中 EHR 第二高。通过 AEJ 拒绝机制（95 次拦截，43.4% 拦截率）将 FP 控制在 23.7%，牺牲了 paraphrase 命中率（43.9%）换来低 FP。
- **attrsc_static（+0.071）**：EHR 第三高。命中率（46.8%）高于 adaptive，但 FP 更高（35.9%）。
- **category_cache / context_cache（+0.035）**：轻微正 EHR，主要靠 paraphrase 精准命中（94.5%），但 high_cos_hn FP 极高（85.5%）基本抵消了优势。
- **krites（−0.068）**：最高命中率（79.4%），但 novel 层次 FP 极高（47% hit 中 90.4% 为 FP），严重拖累 EHR。
- **vcache_static（−0.002）/ gptcache_on（+0.017）**：EHR 接近 0，说明它们带来的正确命中和错误命中基本相消。

### 2. AttrRetriever 的 typed AND-filter 对 paraphrase 偏苛刻

attrsc_static paraphrase hit=71.0%，vs 旧架构 SkylineRetriever 的 96.7%。根本原因：
- typed AND-filter 要求所有有类型子目标必须硬匹配，而 spaCy NER 在短改写句中提取成功率较低
- 旧 Pareto 逻辑对 paraphrase 宽松——ω 分数高即可通过

**代价：** paraphrase F1 从 0.974（旧）降到 0.779，是新架构最大性能退步点。

### 3. attrsc_adaptive 的 novel FP 问题

attrsc_adaptive novel hit=6.5%，其中 FP=92.3%——说明 PerEntryOnlineLearner 在 novel 层次上存在过度宽松的边界学习。attrsc_static 则正确地将 novel hit=0（typed AND-filter 天然拦截了全新问题）。

### 4. cortex 的 EHR 优势来自极低 FP，但代价高昂

cortex FP=4.6%（只有 1 类系统接近），cache_answer_F1=0.956（最高），但 LLM calls=669——接近 attrsc_off（954）。这说明 LLM-as-judge 验证是有效的精度保证，但几乎无法节省 LLM 成本。

### 5. high_cos_hn 是所有系统的共同难点

高相似度负样本（BGE cosine > 0.85）几乎对所有 cosine-based 系统都是灾难性 FP 来源（FP 在 0.78–0.89 之间）。唯有 cortex（FP=0.563）和 attrsc_adaptive（FP=0.781）通过额外验证层有所缓解。这也是 v6v2 数据集区分度最高的维度。

---

## attrsc_static 新旧架构对比

| Metric | 旧 v6_v2_main | 新（本次） | Delta |
|--------|--------------|-----------|-------|
| **EM (overall)** | 0.4036 | 0.3061 | **−0.097** |
| **F1 (overall)** | 0.4790 | 0.4057 | **−0.073** |
| Hit Rate | 0.5870 | 0.4675 | −0.120 |
| FP Rate | 0.2821 | 0.3587 | +0.038 |
| EHR | — | +0.071 | — |
| LLM calls | 394 | 508 | +114 |
| paraphrase hit | 0.9669 | 0.7099 | **−0.257** |
| paraphrase F1 | 0.9736 | 0.7788 | **−0.195** |
| hard_neg FP | 0.4762 | 0.7073 | −0.231（退步） |
| high_cos_hn FP | 0.8214 | 0.8851 | −0.064（退步） |
| novel hit | 0.0000 | 0.0000 | ±0 |

## attrsc_adaptive 新旧架构对比

| Metric | 旧 v6_v2_main | 新（本次） | Delta |
|--------|--------------|-----------|-------|
| **EM (overall)** | 0.2432 | 0.2065 | −0.038 |
| **F1 (overall)** | 0.3677 | 0.3418 | −0.026 |
| Hit Rate | 0.3113 | 0.2296 | −0.082 |
| FP Rate | 0.2929 | 0.2374 | **+0.056（改善）** |
| EHR | — | +0.104 | — |
| AEJ rejected | 142 | 95 | −47 |
| paraphrase hit | 0.5249 | 0.4392 | −0.086 |
| hard_neg FP | 0.5385 | 0.6667 | −0.128（退步） |
| high_cos_hn FP | 0.8375 | 0.7805 | **+0.057（改善）** |
| novel FP | 0.9286 | 0.9231 | −0.006 |

---

## 下一步方向

1. **修复 AND-filter 过严**：对"类型稀疏"查询（no typed sub-goals）回退到纯 cosine 匹配，恢复 paraphrase 命中率
2. **调查 attrsc_adaptive novel 泄漏**：检查 PerEntryOnlineLearner 对 novel 查询的 threshold 是否过低
3. **hard_neg FP 改善**：检查 calibration 数据中 hard_neg 观测注入是否完整（phi_pres 依赖移除后是否跳过了部分样本）
4. **EHR 作为主要优化目标**：在 hard_neg/high_cos_hn 拦截上与 cortex 对标，目标 EHR > +0.20 同时 LLM calls < 400
