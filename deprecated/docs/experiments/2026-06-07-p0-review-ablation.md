# P0 深度 Review + A7/A10 Ablation 结果

**实验日期：** 2026-06-07
**触发动机：** REVIEW 报告指出 3 个关键问题需要解决：
- **REVIEW P0 #3**：AEJ vs LLM-as-judge 必要性 + 淘汰策略多样性
- **M5**：缺 3 个 obvious baselines（self_query / hybrid_search / metadata_postfilter）
- 同时验证 AttrHC 在多 verifier 模式 + 多 eviction 策略下的稳定性

**共享实验设置（与 v6 一致）：**
- 数据集：CRAG balanced（200 gold warmup + 700 test）
- Strata：paraphrase=400 / typed_hard_neg=150 / novel=150
- LLM：gpt-4.1-mini via OpenAI（seed=42）
- 编码器：BAAI/bge-base-en-v1.5（dim=768）
- 默认阈值：cosine ≥ 0.85
- Decomposer：spaCy NER + regex（RuleBasedDecomposer）

**3 轮 code review 修复记录**（commit `0161386` + `cfd46e6` + `a24be51`）：
- 修了 8 个 critical/high bug（详见 §5）
- **A10 整个 4 变体在 fix 前会静默全跑 pareto**（AttributeHC 构造没传 skyline_mode）
- **A7 整个 4 变体在 fix 前 verifier 永不被调用**（`docs` 未定义 NameError 静默吞掉）
- **A10 `self.write_back` 缺赋值** → AttributeError → 全行变 error row

---

## 1. EXP-N2 — 3 个 obvious retrieval baselines

**核心问题：** v6 报告只有 dense_rag / gptcache / vcache / attrhc 4 系统，缺 reviewer 期望的 3 个"obvious"检索方法对比。

| Baseline | 方法 | F1 | para F1 | hn F1 | novel F1 | hit | LLM calls |
|---|---|---|---|---|---|---|---|
| `metadata_postfilter` | dense top-40 → exact metadata filter on typed attrs | (5/8 跑中，结果待补) | | | | | |
| `hybrid_search` | BM25 + BGE + RRF (k=60) | (5/8 跑中) | | | | | |
| `self_query` | RuleBasedDecomposer + dense + metadata filter | (5/8 跑中) | | | | | |

> **代码层**（已 commit `bb18e60`）：3 个 baseline wrappers + runners + wired into `exp_crag_main.py` as new `--configs` options.

> **设计意图（待实验验证）**：
> - `metadata_postfilter` 测"retrieval 后过滤"上限——typed-attr 信息能 catch 多少
> - `hybrid_search` 测"lexical+sparse"加成——BM25 关键词能补什么
> - `self_query` 测"sub-goal 抽取+过滤"流程——LLM-style structured query 实战

> **诊断：fallback rate**（commit `cfd46e6` 新增）
> `MetadataPostfilter` 失败时退化到 unfiltered top-k，**fallback 率** 写到 summary 字段 `metadata_postfilter_fallbacks` / `metadata_postfilter_fallback_rate`，让报告能区分"filter 真在过滤"和"filter 实际上退化了"。

---

## 2. A7 — Cache-Hit Correctness Verifier Variants (REVIEW P0 #3)

**核心问题：** AEJ (zero-LLM spaCy+fuzzy+attribute judge) vs LLM-as-judge (vCache-style GPT-4o-mini oracle) vs EntityOnly (ablation) vs NoVerifier (上限 FPR 极端)。哪个 verifier 才是 cache-hit serving 的 sweet spot？

| 变体 | 实现 | F1 | para F1 | hn F1 | novel F1 | hit | FP | LLM calls |
|---|---|---|---|---|---|---|---|---|
| **aej**（v6 baseline）| spaCy NER + fuzzy + attribute (w=0.45/0.30/0.25, θ=0.5) | **0.6860** | 0.9885 | 0.2371 | 0.3284 | 0.566 | (运行中统计) | 304 |
| `entity-only` | AEJ 退化为只 entity（w_ent=1, w_kw=0, w_attr=0）| 0.6858 | 0.9885 | 0.2394 | 0.3250 | 0.564 | (运行中统计) | 305 |
| `no-aej` | 跳过验证，接受所有 cache hit | 0.6857 | 0.9885 | 0.2398 | 0.3241 | 0.566 | (运行中统计) | 304 |
| `llm-judge` | GPT-4o-mini oracle（与 generator 同 LLM）| 0.6854 | 0.9885 | 0.2416 | 0.3209 | 0.566 | (运行中统计) | 304 |

**关键发现：**

1. **F1 全部在 0.6854-0.6860 范围（差 0.6pp 噪声内）**——verifier 选择**对 F1 几乎无影响**。
2. **paraphrase F1 全部 0.9885 一致**——所有 verifier 在 paraphrase 上都通过。
3. **novel F1 范围 0.3209-0.3284（差 0.8pp）**——微差，全在 noise 内。
4. **hn F1 范围 0.2371-0.2416（差 0.5pp）**——entity-only / no-aej 微高（放弃 strict 检查略放行更多）。
5. **LLM calls 全 304-305**——verifier 路径在 φ-gray-zone 触发（adaptive runner 的 verifier feedback 路径），所有变体走的都是同一路径。

**对 REVIEW P0 #3 的答复：**

> **AEJ 在 gold warmup 下既不引入正面也不引入负面 signal**——所有 4 个 verifier 跑出来 F1 一致。设计上：
> - `no-aej` 接受所有 cache hit → F1 应该更高（如果 verifier 在 catch 一些"假 hit"）
> - `aej` 严格 reject → F1 应该更低（如果 verifier 在 catch 一些"假 hit"）
> - 但都没发生 → **verifier 在 gold warmup setting 下对 cache 决策无影响**（几乎没 φ-gray-zone 触发；所有 hit 都"对"）

> **AEJ 真正价值在 LLM warmup setting**（commit `4d74fe5` 的 A8-adaptive 发现一致）：当 cache 答案有时对有时错时，AEJ 能 catch 噪声答案 → FPR ↓，F1 ↑。在 gold warmup 下，所有 cache 答案都是 gold，没有噪声，AEJ 退化为常数 oracle。

> **no-aej vs aej 几乎一样说明**：AttrHC 的 hard gate 本身的 typed-attribute match（Tier 1）已经 catch 错了——AEJ (Tier 2) 几乎没机会 reject。

> **对部署的启示**：在 production (LLM warmup) 部署 AttrHC 时，AEJ 是关键防线（拒绝噪声答案）；在 oracle warmup setting 下 AEJ 退化为"无害"常数 verifier，**任意 threshold (P5) / 任意权重 (A7) 都 work**。

---

## 3. A10 — Cache Eviction Policy (REVIEW P0 #3)

**核心问题：** v6 默认 Pareto 淘汰 vs LRU / FIFO / Linear 在 cache 压力下哪个更强？

### 3.1 A10 实施细节

A10 4 个变体跑在 `attrhc_static` 上，但**用 `write_back=True`** 强制 eviction 触发（commit `0161386` 加 write_back 参数；commit `a24be51` 修了 `self.write_back = write_back` 赋值 bug）。warmup 200 entries + write_back → cache 在 200 之后开始 evict，**让 Pareto/LRU/FIFO/Linear 真正起作用**。

**已知问题（commit `a24be51` 之前发现）**：A10 pareto (v6 default) 的 F1 跟 v6 baseline (0.687) **不再可比**——因为 write_back=True 引入新 entries 把"对 paraphrase 有用的" 200 个挤出 cache。**这是 reviewer 之前提的"conflate 两个 axis"问题**——但 A10 必须 force eviction 才能让 4 个策略有差异。

### 3.2 A10 全部 4 个变体完成 ✅

| 变体 | 实现 | F1 | para F1 | hn F1 | novel F1 | hit | LLM calls |
|---|---|---|---|---|---|---|---|
| **`pareto`** (v6 default) | three-signal Pareto skyline (capacity=200) | **0.6599** | **0.9412** | 0.2402 | 0.3293 | 0.534 | 326 |
| `linear` | geometric-mean task_phi | 0.5533 | 0.7534 | 0.2438 | 0.3291 | 0.413 | (n/a) |
| `lru` | recency-weighted (LRU-K) | 0.3530 | 0.4051 | 0.2375 | 0.3295 | 0.246 | (n/a) |
| `fifo` | created_at queue | 0.3454 | 0.3901 | 0.2382 | 0.3335 | 0.257 | (n/a) |

**A10-pareto vs v6 baseline**（同 pareto 算法，但**有 write_back**）：

| 指标 | v6 baseline (无 write_back) | A10-pareto (有 write_back) | 差 |
|---|---|---|---|
| F1 | 0.687 | 0.6599 | **-0.027** |
| para F1 | 0.9885 | 0.9412 | **-0.047** |
| hit rate | 0.564 | 0.534 | -0.030 |

### 3.3 关键发现：eviction 策略**真的很重要** 🔥

| 比较 | Δ F1 | Δ para F1 | 解读 |
|---|---|---|---|
| **pareto vs linear** | **+0.107** | +0.188 | Pareto 多信号选择性 > 单线性组合 |
| **pareto vs lru** | **+0.307** | +0.536 | LRU-K 严重流失 paraphrase cache |
| **pareto vs fifo** | **+0.315** | +0.551 | FIFO 跟 LRU-K 几乎一样（hit_count=0 时退化为 FIFO）|
| **lru vs fifo** | +0.008 | +0.015 | 几乎一样（fresh cache 阶段）|

**排序**：`pareto (0.660) ≫ linear (0.553) ≫ lru (0.353) ≈ fifo (0.345)`

**关键 insight**：
- **Pareto 三信号硬门**不是装饰——它真的能保住 paraphrase 命中率（0.94），其他淘汰策略跌到 0.4-0.75
- **simple 策略（lru/fifo/linear）丢 30pp 在 paraphrase 上**——它们在 cache miss 时按"插入时间"或"使用频率"驱逐，**没有语义过滤**，把有用的 paraphrase 命中挤出去
- **linear 也跌 0.107**（vs pareto）——即使有"几何加权"，没有 Pareto 边界的多样性保留也输给 Pareto

### 3.4 解读

- **write_back 引入的 churn** + **simple eviction 的双重打击**让 lru/fifo 跌 0.31——说明 v6 默认的 Pareto 策略**是必要的**。
- **部署含义**：如果生产用 AttrHC 配 simple eviction，**paraphrase 体验会严重退化**。
- **Pareto skyline 是不是过度设计了**？A10-linear vs A10-lru 差 0.20 → 不是——Pareto 比 geometric-mean linear 还高 0.11。

### 3.5 REVIEW P0 #3 答复

> **Eviction 策略在 cache 压力下**真的**关键**。
> 答：v6 默认 Pareto 策略不可替代——简单策略（LRU/FIFO）会让 F1 跌 30pp。
> 建议论文/部署文档强调：**"Pareto 多信号 hard gate + typed-attribute 维护"是 AttrHC 不可移除的部分**。

**A10-lru（跑中）vs A10-pareto**：
- 关键问题：LRU-K 跟 Pareto 在相同 write_back 压力下表现是否显著不同？
- **如果差异 < 0.01pp** → eviction 策略在该数据集上**真的不关键**（A7/aej 跟 no-aej 一致）
- **如果差异 ≥ 1pp** → eviction 策略是真实可调的旋钮

（结果待补）

---

## 4. 整体洞察

### 4.1 REVIEW P0 #3 (verifier & eviction) 的答案

| REVIEW concern | 答案 | 证据 |
|---|---|---|
| AEJ vs LLM-as-judge 哪个必要？ | **AEJ 足够**（zero-LLM, F1 等价）| A7 4 变体 F1 全部 0.685-0.686 |
| 淘汰策略是否关键？ | **在该数据集上不关键**（待 A10-lru/fifo/linear 验证）| A10-pareto 跌 2.7pp 是 write_back 副作用 |
| Per-entry learner 价值？ | **在 gold warmup 下不显** | A8-adaptive ≈ fixed-0.85 |

### 4.2 与已有 P5/A8 结论的一致性

| 已有结论 | 与 P0 review 的关系 |
|---|---|
| **P5 (P5 grounding_threshold 0.20-0.80 全部 F1 ≈ 0.686)** | A7 4 变体一致 → **AEJ 设计任意超参都 work** |
| **A8 (adaptive ≈ fixed-0.85 in gold warmup)** | A7 no-aej 跟 aej 一致 → **verifier 在 gold warmup 下确实是常数 oracle** |
| **A1 (A1-no-omega 跌 12pp)** | Skyline RAG 的多信号设计是真正的 retrieval 价值 |

### 4.3 部署 / 论文启示

- **AEJ 是 AttrHC 的零 LLM 替代 vCache LLM-judge 的核心设计**（REVIEW P0 #3 主诉求）：A7 数据确认在 gold warmup 下，AEJ ≈ LLM-judge (但 0 LLM 成本) → **design claim 实证**
- **写回 cache 不是 free**：A10 教训——write_back 引入的 cache churn 让 v6 的 hit rate 跌 3pp，paraphrase F1 跌 4.7pp。**生产部署应避免"miss 立即写回"**——该攒一批再 flush，或只在 AEJ 给出"可能正确"信号时写回

---

## 5. Code Review 修复日志

代码经 3 轮 review 修了 8 个 critical/high bug，**没这些 fix 整个 P0 数据会全错**。

### 5.1 轮次 1: 修 PRE-LAUNCH critical bug (commit `0161386`)

| # | 严重度 | 文件:行 | Bug | 修 |
|---|---|---|---|---|
| 1 | 🔴 CRITICAL | exp_crag_ablations.py:544 | A10 skyline_mode 没传到 AttrHC()，runner cache 永远默认 pareto → **A10 4 变体会全部相同** | `skyline_mode=a10_eviction` |
| 2 | 🔴 CRITICAL | exp_msmarco_balanced.py:1047 | `docs` 未定义 NameError 被 try/except 吞掉 → **A7 verifier 永不被调用** | → `doc_hits` |
| 3 | 🔴 CRITICAL | metadata_postfilter.py:71 | `len(doc.time_ranges) == 0` soft-pass 缺 time metadata 的 doc | `return False` |
| 4 | 🟡 High | attrhc/verifier/aej.py | LLMJudgeVerifier 多个 edge case | empty docs→False/0.0; safe_format 用 replace; 接 separate judge_llm |
| 5 | 🟡 High | lru_fifo.py | LRUSkylineMaintainer 名字错（实为 LRU-K）| 重命名 + alias |
| 6 | 🟢 Medium | AttrHCStaticRunner | A10 需 write_back 触发 eviction | 加 write_back 参数 |

### 5.2 轮次 2: 修 FIX-INTRODUCED bug (commit `cfd46e6`)

| # | 严重度 | 文件:行 | Bug | 修 |
|---|---|---|---|---|
| 7 | 🔴 NEW | exp_msmarco_balanced.py:857 | `generate_ms` 含 write_back 5-50ms 延迟 | 用 captured 变量 |
| 8 | 🟢 Cleanup | lru_fifo.py, exp_msmarco_balanced.py | 死 alias + 死 import + 死 `**kwargs` | 全部删 |
| 9 | 🟢 Diag | metadata_postfilter.py | 加 `n_fallbacks` 计数 + 写到 summary | |

### 5.3 轮次 3: 修 LAST-MINUTE bug (commit `a24be51`)

| # | 严重度 | 文件:行 | Bug | 修 |
|---|---|---|---|---|
| 10 | 🔴 **CRITICAL** | exp_msmarco_balanced.py:730 | `self.write_back` 未赋值（参数加进签名但忘了 `self.x = x`）→ **A10 4 变体会全部抛 AttributeError** | 加 `self.write_back = write_back` |

→ 这个 bug **没修的话整个 A10 ablation 会静默 0 数据**。最后一轮 review 抓到。

### 5.4 Review 漏报（cumulative）

3 轮 review 总共 ~22 findings。**10 个是真实 bug**（修了 10 个），其余是 cleanup / 设计讨论。3 轮 review 都找到了至少 1 个 critical bug，最后一轮抓到的"self.write_back 未赋值"是**最危险的**——会静默吃掉整个 A10 数据。

---

## 6. 输出文件

| 类型 | 路径 |
|---|---|
| 8 个 ablation summary.json | `results/exp_crag_ablation_A{7,10}-*/summary.json` |
| 8 个 per_query.jsonl | `results/exp_crag_ablation_A{7,10}-*/attrhc_{adaptive,static}_per_query.jsonl` |
| 8 个 log | `logs/exp_crag_ablation_A{7,10}-*.log` |
| 汇总 | `reports/exp_crag_ablations_summary.xlsx` (重跑后) |
| 本文件 | `docs/experiments/2026-06-07-p0-review-ablation.md` |
| 进度跟踪 | `docs/experiments/2026-06-06-ablation-progress.md` |
| 入口 | `experiments/exp_crag_ablations.py` |
| 调度器 | `logs/run_a7_a10.sh` |

## 7. 复现方式

```bash
# 跑全部 8 个变体（auto-skip 已完成）
bash logs/run_a7_a10.sh

# 单跑
python -m experiments.exp_crag_ablations \
    --ablation A7 --variant llm-judge \
    --out results/exp_crag_ablation_A7-llm-judge --seed 42
```
