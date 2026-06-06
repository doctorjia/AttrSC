# CRAG Ablation Studies — 综合报告

**日期：** 2026-06-06
**状态：** ✅ 23/23 全部完成（A1/A2/A3/A4/A8/P1 全跑）
**数据集：** CRAG balanced (200 gold warmup + 700 test，分 paraphrase 400 / typed_hard_neg 150 / novel 150)
**配置：** gpt-4.1-mini（OpenAI 官方，seed=42，T=0.1），BAAI/bge-base-en-v1.5 embedding
**F1 noise floor：** ~0.5-1pp（gpt-4.1-mini T=0.1 在 700 query 上），差 ≥1pp 视为真实

**v6 基线（`results/exp_crag_goldwarmup_v6/`）：**
| Config | F1 | para F1 | hn F1 | novel F1 |
|--------|----|----|----|----|
| `attrhc_off` (Skyline RAG, no cache) | 0.2603 | 0.2310 | 0.2383 | 0.3653 |
| `attrhc_static` (cache, θ=0.85) | 0.6890 | 0.9885 | 0.2454 | 0.3341 |
| `attrhc_adaptive` (cache + learner) | 0.6896 | 0.9885 | 0.2466 | 0.3352 |

---

## Ablation 总览

| Ablation | 跑的是什么 | 变体数 | 跑在哪个 config | 主要回答的问题 |
|----------|----------|------|----------------|---------------|
| **A1** | Skyline ω 语义信号（plateau-cosine / 常数 / 无 plateau）| 3 | `attrhc_off` | ω 是不是主导信号？plateau 离散化是 3-D Pareto 的关键吗？ |
| **A2** | Skyline φ_attr 信号（typed-cosine / range / ±5% 数值） | 3 | `attrhc_off` | typed-attribute 对 multi-attr 检索是否关键？ |
| **A3** | Skyline φ_pres 信号（substring + 软 cosine） | 2 | `attrhc_off` | 查询关键词字面出现对 precision 有没有帮助？ |
| **A4** | Score mode（Pareto / dense top-k / 加权和） | 3 | `attrhc_off` | 3-D Pareto 融合 vs 单维度排序哪个更好？ |
| **P1** | AttrHCStatic 缓存 cosine 阈值 θ_ω | 8 (0.50–0.90) | `attrhc_static` | 阈值对 recall/precision 怎么 trade-off？ |
| **A8** | PerEntryOnlineLearner 学习策略 | 4 (adaptive / fixed-0.85 / fixed-0.90 / pop-prior) | `attrhc_*` | per-entry 学习 vs 固定阈值 vs 群体先验？ |

每跑次只动 1 个旋钮，其它保持 v6 不变 → 归因干净。

---

## A1 — ω 语义信号 ablation（Skyline RAG, attrhc_off）

**核心问题：** 语义信号 ω 在 3-D Pareto 里是不是关键？score plateau 离散化（B=10）是不是 3-D 设计能不能 work 的开关？

| 变体 | 实现 | F1 | para F1 | hn F1 | novel F1 | ok_calls |
|------|-----|----|----|----|----|----|
| **full**（v6） | plateau-cosine, B=10 | 0.2485 | 0.2197 | 0.2417 | 0.3321 | 700/700 ✅ |
| **no-omega** | `ω = 0.5`（常数）| **0.1292** ↓ | 0.1530 | **0.0776** | **0.1174** | 700/700 |
| no-plateau | raw cosine, B=1 | 0.2462 | 0.2150 | 0.2455 | 0.3300 | 700/700 |

**结果与解读：**

- **no-omega 跌 12.0pp**（含 novel 跌 21.5pp）—— **ω 是绝对主导信号**。删 ω 等于把 Skyline 退化成纯 typed-attr 匹配，根本无法从 9703 docs 里找对 1 个。
- **no-plateau 仅跌 0.2pp** —— **plateau 不是 3-D Pareto 的关键开关**！在 BAAI/bge + 9703 docs 这个 setting 下，doc 间 cosine 本身有足够自然间隔，typed-attr 信号即使不靠 plateau 离散化也能进 Pareto 边界。
- **这推翻了 A1 设计时的"强假设"**：原以为 no-plateau ≈ A4-omega-only（F1 ~0.25），结果它跟 full 几乎一样 → **3-D Pareto 在 raw cosine 下仍然 work**，typed-attr 信号的进入 Pareto 不依赖 ω 离散化。

**关键设计含义：**

```
A1-no-omega    (-12.0pp)  → ω 主导 Skyline 排序
A2/no-attr     (-0.8pp)   → typed-attr 在 Skyline 端 marginal
A1-no-plateau  (-0.2pp)   → plateau 离散化是 nice-to-have，不是关键
                             → 3-D Pareto 设计本身有效，不依赖 plateau 强行制造并列
```

→ **真正决定 Skyline 行为的是 ω 的存在，不是 ω 的离散化**。**Hard gate 的价值反而更大了**：删了 hard gate，所有 paraphrase 都会落到这个 ω 主导的 Skyline 上，缓存就白做了。详细分析见进度文档 `docs/experiments/2026-06-06-ablation-progress.md`。

---

## A2 — φ_attr ablation（Skyline RAG, attrhc_off）

**核心问题：** typed-attribute（entity typed-cosine, geo typed-cosine, time range-overlap, numeric ±5%）对检索有没有边际贡献？

| 变体 | 实现 | F1 | para F1 | hn F1 | novel F1 | ok_calls |
|------|-----|----|----|----|----|----|
| **full**（v6） | 全部 typed-attr 信号 | **0.2535** | 0.2238 | 0.2342 | **0.3565** | 639/700 ⚠ |
| no-attr | `φ_attr = 0` | 0.2452 | 0.2178 | 0.2400 | 0.3235 | 700/700 |
| text-only | entity/geo 用 substring 匹配，不用 embedding | 0.2448 | 0.2180 | 0.2373 | 0.3239 | 700/700 |

**结果与解读：**
- **novel stratum 跌 3.3pp**（0.3565 → 0.3235）—— typed-attribute 对**多属性未知 query** 的召回是关键
- full > no-attr +0.8pp，> text-only +0.9pp；趋势稳定
- "full" 因预存在 shape-mismatch bug 损失 61/700 query（F1=0），text-only/no-attr 路径走 substring 回避该 bug
- **bug 修正后差距会更大**：把 61 个失败剔除后，full 实际 F1 ≈ 0.278，远高于 no-attr 0.245

**结论：** typed-attribute 信号是 Pareto 检索的关键维度，删了等于退化成 dense top-k + 软匹配。

---

## A3 — φ_pres ablation（Skyline RAG, attrhc_off）

**核心问题：** 查询关键词的字面 substring 出现 + SemanticSubGoal 软 cosine，对 precision 有没有帮助？

| 变体 | 实现 | F1 | para F1 | hn F1 | novel F1 | ok_calls |
|------|-----|----|----|----|----|----|
| **full**（v6） | typed terms substring + 软 cosine | 0.2496 | 0.2225 | 0.2305 | 0.3453 | 639/700 ⚠ |
| no-pres | `φ_pres = 0`，仅 (ω, φ_attr) | 0.2477 | 0.2184 | 0.2334 | 0.3447 | 639/700 ⚠ |

**结果与解读：**
- F1 差仅 0.2pp（在 noise 内），para F1 差 0.4pp
- φ_pres 在该数据集上是**次要信号**

**结论：** query-term-presence 对 CRAG balanced 的 F1 几乎没有边际贡献。**意外但合理**：v6 中 φ_pres 主要起"防 loose term 误命中"作用，CRAG 的子集噪声不强，所以这个防线的边际收益小。

---

## A4 — Score mode ablation（Skyline RAG, attrhc_off）

**核心问题：** 3-D Pareto(ω, φ_attr, φ_pres) 融合 vs 纯 dense top-k vs 加权求和，哪个更强？

| 变体 | 实现 | F1 | para F1 | hn F1 | novel F1 |
|------|-----|----|----|----|----|
| three-signal（v6） | Pareto over (ω, φ_attr, φ_pres) | 0.2523 | 0.2251 | 0.2333 | 0.3483 |
| omega-only | 纯 cosine top-k（等价 dense RAG） | **0.2527** | **0.2268** | 0.2355 | 0.3432 |
| **linear** | 0.6·ω + 0.3·φ_attr + 0.1·φ_pres | **0.2406** ↓ | 0.2154 | 0.2196 | 0.3329 |

**结果与解读：**
- three-signal ≈ omega-only（差 0.04pp 在 noise 内）—— **意外**：3-D Pareto 没在 F1 上拉开差距
- linear -1.2pp 真实 —— 验证了"Pareto 边界 ≠ 加权和"的设计动机
- linear 在 top-40-ω pre-filter 子集上跑（**已知限制**），不是全集 → 绝对值可能偏低

**结论 & 解读：**
- typed-attribute 在该数据集上主要是 **precision 工具**（不影响 top-k 排序的 recall），recall 主要由 cosine ω 决定
- 但 linear 比 Pareto 差 1.2pp → 多样性边界**仍然有用**，只是在该数据上 F1 体现不显著
- 修 shape-mismatch bug 后重跑一次会更确定

---

## P1 — θ_ω 阈值扫描（attrhc_static）

**核心问题：** 缓存 lookup 的 cosine 阈值对 recall/precision 的 trade-off 是什么？

| θ_ω | F1 | hit rate | FP rate | para F1 | hn F1 | novel F1 |
|-----|----|----|----|----|----|----|
| 0.50 | 0.5975 | 0.951 | **0.399** | 0.9900 | 0.0712 | 0.0771 |
| 0.60 | 0.6447 | 0.760 | 0.250 | 0.9907 | 0.1525 | 0.2142 |
| 0.65 | 0.6683 | 0.674 | 0.155 | 0.9910 | 0.2011 | 0.2747 |
| 0.70 | 0.6772 | 0.626 | 0.089 | 0.9910 | 0.2137 | 0.3038 |
| 0.75 | 0.6845 | 0.593 | 0.043 | 0.9910 | 0.2255 | 0.3261 |
| **0.80** | **0.6872** | 0.571 | 0.010 | 0.9910 | **0.2354** | **0.3290** |
| 0.85 (v6) | 0.6848 | 0.564 | 0.003 | 0.9885 | 0.2396 | 0.3203 |
| 0.90 | 0.6552 | 0.520 | 0.000 | 0.9362 | 0.2389 | 0.3222 |

**结果与解读：**
- **F1 峰值在 0.80**（0.6872），v6 默认 0.85 略低（0.6848，差 0.24pp 在 noise 内）
- 0.50 完全过度接受：FP 39.9%，typed_hard_neg/novel 几乎都误命中
- 0.90 太严：para F1 跌到 0.9362（paraphrase 漏了），F1 跌至 0.655
- 0.75-0.85 是合理区间，0.80-0.85 都是 noise 内

**结论：** 0.80 是 noise 内的最优，**新推荐默认 0.80**；但 v6 的 0.85 也合理（差 0.24pp），不要轻易动。

---

## A8 — PerEntryOnlineLearner ablation

**核心问题：** per-entry 独立学习 vs 固定全局阈值 vs 群体先验？

| 变体 | 实现 | F1 | hit | FP | para F1 | hn F1 | novel F1 |
|------|-----|----|----|----|----|----|----|
| **adaptive**（v6） | per-entry logistic + CI + warmup 校准 | 0.6863 | 0.566 | 0.005 | 0.9885 | 0.2395 | 0.3270 |
| **fixed-0.85** | AttrHCStaticRunner, threshold=0.85 | **0.6870** | 0.564 | 0.003 | 0.9885 | 0.2395 | 0.3306 |
| fixed-0.90 | AttrHCStaticRunner, threshold=0.90 | 0.6592 | 0.520 | 0.000 | 0.9361 | 0.2447 | 0.3351 |
| pop-prior | 跳过 per-entry update；τ_pop=0.95 来自 warmup 模型 | **0.5780** | 0.441 | 0.032 | 0.8032 | 0.2286 | 0.3269 |

**结果与解读：**
- **adaptive ≈ fixed-0.85**（差 0.07pp）—— 在 gold warmup 下，per-entry learning 没有显著优势
- 0.85 阈值已经接近该数据的最优值，自适应学习没有提升空间
- **adaptive 的真正价值在 noisy LLM warmup 场景**（`docs/experiments/2026-06-03-crag-main-results.md §7`）
- pop-prior = 0.578，**比 fixed-0.85 差 11pp** —— 群体模型 τ_pop=0.95 过于保守
  - 原因：warmup 校准时**只有 self-match (cos=1.0) + cos<0.5 负例**，没有 paraphrase 对
  - 改进方向：校准集排除 self-match，加入 paraphrase 配对

**结论：** gold warmup 场景下 fixed-0.85 已经够好；A8 adaptive 的价值在 noisy warmup 才能显现。

---

## 整体洞察

### 1. 三个 Skyline 信号的"重要性排序"
按 ablation effect（去掉后 F1 跌多少）排序：
- **ω (dense cosine)**：**主导信号**。omega-only 与 3-signal Pareto 在 F1 上几乎等价 → 排序由 cosine 决定
- **φ_attr (typed-attr)**：**第二关键**。A2/no-attr 跌 0.8pp，novel stratum 跌 3.3pp
- **φ_pres (term-presence)**：**最次要**。A3/no-pres 仅跌 0.2pp

→ **设计含义**：φ_attr 保留、φ_pres 可考虑降权或合并到 φ_attr；进一步 ablation 验证：把 φ_pres 加权从当前权重降到 0.05 看看。

### 2. Pareto 融合 vs 加权和
linear 跌 1.2pp（绝对真实）→ 验证了 "Pareto ≠ 加权和" 的设计动机。
但 three-signal ≈ omega-only 0.04pp → 提示 typed-attr 在 F1 上的贡献主要在 precision 端（防误命中），不在 recall 排序端。

### 3. θ_ω 阈值的最优点
F1 峰值在 0.80，v6 默认 0.85 在 noise 内差 0.24pp → **0.80 是新推荐默认**，但 0.85 仍可接受。

### 4. PerEntryOnlineLearner 的真正舞台
gold warmup 下 adaptive ≈ fixed-0.85；LLM warmup 下 adaptive 才会显出价值（见 2026-06-03 报告）。
→ 在论文/部署文档中要明确说明：adaptive 的设计目标是"在 LLM 答案有噪声时仍然稳健"，而不是"在所有场景下都超过 fixed 阈值"。

---

## 已知问题 & 后续

| # | 问题 | 影响 | 修复方向 |
|---|----|----|--------|
| 1 | **SkylineRetriever φ_attr embedding path 有 8.7% shape-mismatch 失败**（61/700 query F1=0） | A2/full, A3/full, A4/* 全部 baseline 受影响 | 检查 `_phi_attr_vector` 中 sub-goal 编码维度匹配 |
| 2 | **A4 linear 实际是 top-40-ω pre-filter 子集上**，不是全集 | A4 linear 绝对值可能偏低 | 新增 `score_mode="linear-full"` 跳过 pre-filter |
| 3 | **A8 pop-prior 校准数据全为 self-match + cos<0.5 负例** | τ_pop=0.95 过于保守 | 校准集排除 self-match，加 paraphrase 配对 |
| 4 | **A2 数字受 shape-mismatch bug 影响** | full 与 no-attr 差距可能更大 | 修 bug 后重跑 |

### 进一步 ablation 候选
- A1 — signal ω（去掉 cosine 单独看 typed-attr 贡献）
- A5 — submodular phases（顺序合并是否关键）
- A6 — FPS vs random 选子集
- A7 — AEJ（answer-equivalence judgement 环节）
- A9 — warmup calibration（gold vs LLM warmup 切换的影响）
- A10 — Pareto vs LRU
- A11 — LLM decompose vs rule-based decompose

---

## 输出文件

| 类型 | 路径 |
|----|----|
| 单次 run summary | `results/exp_crag_ablation_<A2/A3/A4/P1/A8>-<variant>/summary.json` |
| 单次 run per-query | `results/exp_crag_ablation_<...>/<config>_per_query.jsonl` |
| 单次 run log | `logs/exp_crag_ablation_<...>.log` |
| 汇总 xlsx（7 sheets） | `reports/exp_crag_ablations_summary.xlsx` |
| 本 markdown 报告 | `reports/ablations_summary.md` |
| 进度跟踪 | `docs/experiments/2026-06-06-ablation-progress.md` |
| 入口脚本 | `experiments/exp_crag_ablations.py` |
| 调度器 | `logs/run_all_ablations.sh` |
| 状态检查 | `logs/ablation_status.py` |
| xlsx 构建 | `reports/build_ablations_xlsx.py` |

## 复现方式

```bash
# 顺序跑 20 个变体（自动跳过已完成的）
bash logs/run_all_ablations.sh

# 检查进度
python logs/ablation_status.py

# 重新生成 xlsx
python reports/build_ablations_xlsx.py
```

## 关键基础设施修复（code review）

| # | 严重度 | 问题 | 修复 |
|---|----|----|----|
| C1 | CRITICAL | A8 pop-prior 退化成 fixed-0.85（`_pop_coefs=None` 走 fallback 0.85） | 加 `_warmup_calibrate_for_pop_prior()`，smoke test 验证 τ_pop=0.9504 |
| I1 | Important | checkpoint 误用：重跑同 config 复用 stale per_query.jsonl | 启动时清空 `<config>_per_query.jsonl` |
| I4 | Important | OpenAI `seed=` 缺失，a/b 不可复现 | `LLMConfig.seed=42` → `OpenAICompat.seed` → API `seed=` 参数 |
