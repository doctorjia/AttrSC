# AttrSC 全量消融实验索引（Full Ablation Index）

**创建日期：** 2026-06-09
**维护者：** paper/polish-method-fig1 branch 工作流
**目的：** 单一入口索引——为 ICDE 2027 论文 *AttrSC: An Attribute-Aware Semantic Cache for Efficient Retrieval-Augmented Generation* 列出**全文所需的所有消融 / 灵敏度 / baseline / 验证实验**，每个实验给出 (1) 实验设定、(2) 输入/输出、(3) 优先级、(4) 源数据路径（如已完成）。
**上一级文档：**
- [2026-06-06-ablation-progress.md](./2026-06-06-ablation-progress.md) — 14 个 ablation 类别 / 58 个变体的进度跟踪与详细结果
- [reports/ablations_summary.md](../reports/ablations_summary.md) — 综合报告（人读版）
- [REVISION_PROGRESS.md](../../../AttrHC_Draft/REVISION_PROGRESS.md) — 论文修订 checklist
- [review_0609.md](../../../AttrHC_Draft/review_0609.md) — 2026-06-08 Stanford Agentic Reviewer 报告

**Legend (状态 / 优先级)：**
- ✅ = 数据已存在并验证 | 🟡 = 数据已落盘但论文未填 | ⚠️ = 部分完成 | ⏳ = 待跑
- 🔴 P0 = 必解决，否则拒稿 | 🟡 P1 = 强烈建议 | 🟢 P2 = 提升质量 | 🟣 P3 = 低 ROI / nice-to-have

---

## 0. 一页总览（One-Page Summary）

### 0.1 类别清单与状态

| 类别 | 数量 | 状态 | 论文章节 | 源数据根目录 |
|------|------|------|---------|-------------|
| **A 系列** (架构/组件消融 A1–A9) | 9 类 / 26 变体 | 7 类 ✅ / 2 类 🟡 | §IV.D.1 Ablation | [AttrHC/results/exp_crag_ablation_A*](../results/) |
| **P 系列** (参数灵敏度 P1–P9) | 9 类 / 58 变体 | 7 类 ✅ / 2 类 ⏳（缺 P3/P8） | §IV.D.2 Sensitivity | [AttrHC/results/exp_crag_ablation_P*](../results/) |
| **EXP-N 系列** (REVIEW 触发的额外实验 N1–N10) | 10 类 | 4 类 ✅ / 1 类 🟡 / 5 类 ⏳ | §IV + §V | 详见 §3 |
| **review_0609 新增** (W1/W2/W4/W5/W6/W7) | 6 类 | ⏳ 全 P0/P1 | §V + Related Work | n/a |

### 0.2 总进度（截至 2026-06-09）

| 状态 | 类 | 变体数 | 占全文比 |
|------|---|--------|---------|
| ✅ 完成（数据 + 论文已填） | 14 类 (A1-A4/A6/A7/A9 + P1/P2/P4-P7/P9) | 58 | 30% |
| 🟡 完成但论文未填 | 3 类 (A5/A8/EXP-N1) | 12 | 7% |
| 🟡 部分完成 (claimed 数据 + 论文需整合) | 3 类 (EXP-N2/EXP-N3/EXP-N4) | 30 | 15% |
| ⏳ 待跑 P0 | 8 类 | ~25 cells | 20% |
| ⏳ 待跑 P1/P2 | 4 类 | ~70 cells | 28% |
| **总工作体量** | **32 类** | **~195 cells** | **100%** |

> ⚠️ **数据真实性说明：** ablation-progress.md §10.1/10.2/10.3/10.6/10.7/10.8 声称 A5/A8/EXP-N1/EXP-N2/EXP-N3/EXP-N4 已完成，但本索引审计时 `AttrHC/results/` 实际只含 58 个 `exp_crag_ablation_A*/P*` 目录，**未发现 A5/A8/EXP-N 系列 result 目录**。这意味着：
> 1. 进度文档与实际文件系统之间存在偏差，可能是 (a) 结果在另一台机器，(b) git push 前被 gitignore，(c) 文档超前。
> 2. 引用其数据时论文必须先在本地复跑一遍并落盘。
> 3. 详见 §3 与 §6 末尾的"源数据核实"段。

---

## 1. A 系列 — 架构 / 组件消融（9 类）

**通用基线（除 ablation-specific 旋钮外全部固定）：**
- 数据：CRAG balanced（200 gold warmup + 700 test；paraphrase=400 / typed_hard_neg=150 / novel=150）
- 编码：BAAI/bge-base-en-v1.5（768d）；TimeEncoder=6d, NumericEncoder=8d, GeoEncoder=8d
- LLM：gpt-4.1-mini via OpenAI，seed=42，T=0.1，max_tokens=150
- Warmup：`cache/crag_warmup_gold.jsonl`（200 entries, gold answers, 0 LLM calls）
- ContentDB：`cache/crag_enriched_local.pkl`（9703 docs）
- Decomposer：RuleBasedDecomposer（spaCy NER + regex + AttributeIndex）
- 入口：`python -m experiments.exp_crag_ablations --ablation <X> --variant <Y> --out <dir> --seed 42`
- 调度器：`bash logs/run_all_ablations.sh`（Phase 1）+ `bash logs/run_phase2_ablations.sh`（Phase 2）

### 1.1 A1 — ω 语义信号消融 ✅

| 字段 | 内容 |
|------|------|
| **目标** | 测 full (3-D Pareto) / no-omega (ω=0.5 常数) / no-plateau (B=1) 三 setting 在 `attrhc_off` 的 F1：若 no-omega 跌 ≥10pp 则 ω 是 Skyline 检索的 dominant signal；若 no-plateau 持平 full 则 B=10 离散化仅是形式化细节，论文可声明"ω signal 主导"而无需依赖 plateau 机制 |
| **跑在哪个 config** | `attrhc_off` (Skyline RAG, no cache) |
| **变体数** | 3 (full / no-omega / no-plateau) |
| **优先级** | 🟢 P3（已跑完，结论清晰） |
| **输入** | 700 test queries × 3 变体 = 2100 query；变体参数：omega_mode ∈ {`OMEGA_FULL`, `OMEGA_NO_OMEGA`, `OMEGA_NO_PLATEAU`} |
| **输出** | 每变体 1 个 `summary.json`：F1 / para F1 / hn F1 / novel F1 / ok_calls |
| **代码位置** | [AttrHC/attrhc/retrieval/skyline_retriever.py](../attrhc/retrieval/skyline_retriever.py) (加 `omega_mode` 参数 + 3 class constants) |
| **源数据** | [results/exp_crag_ablation_A1-full/](../results/exp_crag_ablation_A1-full/) · [A1-no-omega](../results/exp_crag_ablation_A1-no-omega/) · [A1-no-plateau](../results/exp_crag_ablation_A1-no-plateau/) |
| **关键发现** | no-omega 跌 12.0pp（novel 跌 21.5pp）—— ω 主导；no-plateau 仅跌 0.2pp —— plateau 离散化不是关键 |

### 1.2 A2 — φ_attr 信号消融 ✅

| 字段 | 内容 |
|------|------|
| **目标** | 测 full (typed-cosine + range-overlap + ±5%) / no-attr (φ_attr=0) / text-only (substring 替代 embedding) 三 setting 在 `attrhc_off` 的 F1：若 no-attr / text-only 跌 ≥2pp 则 typed-attribute 是 Pareto 检索关键维度（支撑 §II 失败模式解释，typed-attr 不只是 ALBERT 容量问题） |
| **跑在哪个 config** | `attrhc_off` |
| **变体数** | 3 (full / no-attr / text-only) |
| **优先级** | 🟢 P3（已跑完） |
| **输入** | 700 test queries × 3 变体 = 2100 query；变体参数：phi_attr_mode ∈ {`PHI_ATTR_FULL`, `NO_ATTR`, `TEXT_ONLY`} |
| **输出** | F1 / para F1 / hn F1 / novel F1 / ok_calls |
| **代码位置** | SkylineRetriever + `_phi_attr_vector` / `_entity_match(embedding=False)` |
| **源数据** | [results/exp_crag_ablation_A2-full](../results/exp_crag_ablation_A2-full/) · [A2-no-attr](../results/exp_crag_ablation_A2-no-attr/) · [A2-text-only](../results/exp_crag_ablation_A2-text-only/) |
| **关键发现** | full > no-attr +0.8pp（novel 跌 3.3pp）；text-only ≈ no-attr；"full" 路径早期有 61/700 shape-mismatch bug（commit 746e0e6 已修复） |
| **关联 REVIEW** | review_0609 W4（typed-attr 是 Pareto 检索的关键维度） |

### 1.3 A3 — φ_pres 信号消融 ✅

| 字段 | 内容 |
|------|------|
| **目标** | 测 full / no-pres (φ_pres=0) 两 setting 在 `attrhc_off` 的 F1：预期 no-pres 仅微跌 ≤0.5pp，验证 φ_pres 是次要信号（论文可声明 φ_pres 不影响 3-D Pareto 主结论） |
| **跑在哪个 config** | `attrhc_off` |
| **变体数** | 2 (full / no-pres) |
| **优先级** | 🟢 P3（已跑完） |
| **输入** | 700 test × 2 变体 = 1400 query；变体参数：phi_pres_mode ∈ {`PHI_PRES_FULL`, `NO_PRES`} |
| **输出** | F1 / para F1 / hn F1 / novel F1 |
| **源数据** | [results/exp_crag_ablation_A3-full](../results/exp_crag_ablation_A3-full/) · [A3-no-pres](../results/exp_crag_ablation_A3-no-pres/) |
| **关键发现** | 仅跌 0.2pp → φ_pres 在该数据集上是次要信号；700/700 ok_calls |

### 1.4 A4 — Score mode 消融 ✅

| 字段 | 内容 |
|------|------|
| **目标** | 测 three-signal (Pareto) / omega-only (dense top-k) / linear (加权求和) 三 score fusion 在 `attrhc_off` 的 F1：若 linear 跌 ≥1pp 则 Pareto ≥ 加权求和；若 three-signal ≈ omega-only 则 dense top-k 已是 Pareto 简化的上界（论文可声明 Pareto 提供结构化解释而非精度优势） |
| **跑在哪个 config** | `attrhc_off` |
| **变体数** | 3 (three-signal / omega-only / linear) |
| **优先级** | 🟢 P3（已跑完） |
| **输入** | 700 test × 3 变体 = 2100 query；变体参数：score_mode ∈ {`SCORE_THREE_SIGNAL`, `OMEGA_ONLY`, `LINEAR`} |
| **输出** | F1 / para F1 / hn F1 / novel F1 |
| **源数据** | [results/exp_crag_ablation_A4-three-signal](../results/exp_crag_ablation_A4-three-signal/) · [A4-omega-only](../results/exp_crag_ablation_A4-omega-only/) · [A4-linear](../results/exp_crag_ablation_A4-linear/) |
| **关键发现** | three-signal ≈ omega-only（差 0.04pp 噪声内）—— 3-D Pareto 在 F1 上没显著优于 dense top-k；linear -1.2pp 验证"加权求和 ≠ Pareto" |
| **已知限制** | linear 实际在 top-40-ω pre-filter 子集上做（不是全集） |

### 1.5 A5 — Verifier Mode（AEJ / LLM-judge / entity-only / no-aej）🟡

| 字段 | 内容 |
|------|------|
| **目标** | 测 aej / llm-judge / entity-only / no-aej 4 变体在 `attrhc_adaptive` (gold warmup) 的 F1 / LLM calls：若 aej ≈ llm-judge (差 ≤0.1pp) 则 AEJ 是 zero-LLM substitute for LLM-as-judge，可声明 AEJ 设计无 F1 损失 |
| **跑在哪个 config** | `attrhc_adaptive` |
| **变体数** | 4 (aej / llm-judge / entity-only / no-aej) |
| **优先级** | 🔴 P0（REVIEW 显式要求；4 跑 ~12 min，已完成但源数据未落本地） |
| **输入** | 700 test × 4 变体 = 2800 query；变体：verifier_mode ∈ {`aej`, `llm_judge`, `entity_only`, `no_aej`} |
| **输出** | F1 / cache_hit / FP / para F1 / hn F1 / novel F1 / LLM calls |
| **代码位置** | [attrhc/verifier/aej.py](../attrhc/verifier/aej.py) + [attrhc/verifier/__init__.py](../attrhc/verifier/__init__.py)；exp_crag_ablations.py 加 A5 分支 |
| **声称源数据** | [results/exp_crag_ablation_A5-aej/](../results/exp_crag_ablation_A5-aej/) · [A5-llm-judge](../results/exp_crag_ablation_A5-llm-judge/) · [A5-entity-only](../results/exp_crag_ablation_A5-entity-only/) · [A5-no-aej](../results/exp_crag_ablation_A5-no-aej/) |
| **实际状态** | ⚠️ **A5 result 目录在 `AttrHC/results/` 未发现**；ablation-progress.md §10.1 报告 4 变体 F1 ∈ [0.6854, 0.6860]，差 0.06pp（噪声内），llm-judge 因 +1 LLM call 慢 ~30s/run |
| **关键发现（声称）** | 4 变体 F1 全部在 0.6854-0.6860 范围（差 0.06pp）—— verifier 模式不影响 gold warmup 的 F1；与 P5 一起确认 AEJ 是 zero-LLM substitute for LLM-as-judge |
| **需复跑的紧急度** | 🟡 中：论文 claim 是 "AEJ ≈ LLM-judge"；如果复跑结果不变，论文可以写；但落盘后才能进 xlsx / plot |
| **关联 REVIEW** | review_0609 W4（"A5 完整消融（AEJ / LLM-judge / entity-only / no-aej 四变体）"） |

### 1.6 A6 — PerEntryOnlineLearner（adaptive / fixed-0.85 / fixed-0.90 / pop-prior）✅

| 字段 | 内容 |
|------|------|
| **目标** | 测 adaptive (per-entry) / fixed-0.85 / fixed-0.90 / pop-prior 4 变体在 `attrhc_adaptive` (adaptive / pop-prior) 与 `attrhc_static` (fixed-*) 的 F1 / hit / FP：若 adaptive ≈ fixed-0.85 则 gold warmup 下 per-entry learning 无明显优势；真正价值在 noisy LLM warmup scenario |
| **跑在哪个 config** | `attrhc_adaptive`（adaptive / pop-prior）+ `attrhc_static`（fixed-*） |
| **变体数** | 4 (adaptive / fixed-0.85 / fixed-0.90 / pop-prior) |
| **优先级** | 🟢 P3（已跑完，结论清晰） |
| **输入** | 700 test × 4 变体 = 2800 query；变体：learner_mode ∈ {`adaptive`, `fixed-0.85`, `fixed-0.90`, `pop_prior`} |
| **输出** | F1 / para F1 / hn F1 / novel F1 / hit / FP |
| **代码位置** | [attrhc/cache/online_learner.py](../attrhc/cache/online_learner.py) + AttrHCAdaptiveRunner 加 `learner_mode` 参数 |
| **源数据** | [results/exp_crag_ablation_A6-adaptive](../results/exp_crag_ablation_A6-adaptive/) · [A6-fixed-0.85](../results/exp_crag_ablation_A6-fixed-0.85/) · [A6-fixed-0.90](../results/exp_crag_ablation_A6-fixed-0.90/) · [A6-pop-prior](../results/exp_crag_ablation_A6-pop-prior/) |
| **关键发现** | adaptive ≈ fixed-0.85（差 0.07pp）—— gold warmup 下 per-entry learning 无明显优势；fixed-0.90 跌 0.027pp（阈值太严）；pop-prior 跌 0.109pp（τ_pop=0.95 过保守）；**adaptive 真正价值在 noisy LLM warmup** |

### 1.7 A7 — Warmup 校准（AEJ 在线反馈）✅

| 字段 | 内容 |
|------|------|
| **目标** | 跑 calibrated variant (learner_mode=pop-prior + `_warmup_calibrate_for_pop_prior()` + `learner.fit_all_after_warmup()`) 与 A6-pop-prior 直接对比 F1：验证 calibration flow 没被破坏（alias check）；若 F1 几乎完全一致 (差 ≤0.1pp) 则可声明 calibration pipeline 正确 |
| **跑在哪个 config** | `attrhc_adaptive` |
| **变体数** | 1 (calibrated) |
| **优先级** | 🟢 P3（已跑完） |
| **输入** | 700 test × 1 = 700 query；变体：learner_mode=`pop-prior` + `_warmup_calibrate_for_pop_prior()` + `learner.fit_all_after_warmup()` |
| **输出** | F1 / para F1 / hn F1 / novel F1 / hit / FP |
| **源数据** | [results/exp_crag_ablation_A7-calibrated](../results/exp_crag_ablation_A7-calibrated/) |
| **关键发现** | 与 A6-pop-prior (F1=0.5780) 几乎完全一致（差 0.06pp）—— 实质 alias，主要价值是验证 calibration flow 没被破坏；τ_pop=0.95 仍然过保守 |

### 1.8 A8 — Eviction Policy（pareto / lru / fifo / linear）🟡

| 字段 | 内容 |
|------|------|
| **目标** | 测 pareto (Pareto-diversity dropout) / lru / fifo / linear 4 变体在 `attrhc_static` 的 F1 / FP / latency p50：若 pareto - F1{lru,fifo} ≥ 20pp 则 Pareto 显著优于基线（论文核心 claim）；FP 差距需 ≤ 0.1 才可声明 Pareto 不是"用 FP 换 F1" |
| **跑在哪个 config** | `attrhc_static` |
| **变体数** | 4 (pareto / lru / fifo / linear) |
| **优先级** | 🔴 P0（REVIEW 显式要求；4 跑 ~14 min，已完成但源数据未落本地） |
| **输入** | 700 test × 4 变体 = 2800 query；变体：eviction_policy ∈ {`pareto`, `lru`, `fifo`, `linear`} |
| **输出** | F1 / cache_hit / FP / para F1 / hn F1 / novel F1 / latency p50 |
| **代码位置** | [attrhc/cache/skyline/lru_fifo.py](../attrhc/cache/skyline/lru_fifo.py)（`LRUEvictionMaintainer` + `FIFOEvictionMaintainer`）+ `attrhc/cache/attrhc.py` 统一 `eviction_policy` interface |
| **声称源数据** | [results/exp_crag_ablation_A8-pareto](../results/exp_crag_ablation_A8-pareto/) · [A8-lru](../results/exp_crag_ablation_A8-lru/) · [A8-fifo](../results/exp_crag_ablation_A8-fifo/) · [A8-linear](../results/exp_crag_ablation_A8-linear/) |
| **实际状态** | ⚠️ **A8 result 目录在 `AttrHC/results/` 未发现**；ablation-progress.md §10.2 报告 Pareto F1=0.66 vs LRU/FIFO 0.35（差 31pp） |
| **关键发现（声称）** | Pareto 显著领先（0.66 vs LRU 0.35 vs FIFO 0.35 vs Linear 0.55）；LRU/FIFO FP 爆炸（0.366/0.444） |
| **需复跑的紧急度** | 🟡 中：Pareto vs LRU 31pp F1 差是论文核心 claim，必须在本地复跑落盘才能进 xlsx |

### 1.9 A9 — LLM vs 规则 Decompose ✅

| 字段 | 内容 |
|------|------|
| **目标** | 测 rule (spaCy NER + regex) / llm (Decomposer(llm=gen_llm)) 2 变体在 `attrhc_off` 的 F1 / ok_calls / LLM calls：若 llm 跌 ≥0.5pp 则反直觉负面发现成立（论文可声明"不推荐 LLM decomposer，2x 成本 + 0.7pp 损失"） |
| **跑在哪个 config** | `attrhc_off` |
| **变体数** | 2 (rule / llm) |
| **优先级** | 🟢 P3（已跑完，反直觉负面发现） |
| **输入** | 700 test × 2 变体 = 1400 query；变体：decomposer ∈ {`RuleBasedDecomposer`, `Decomposer(llm=gen_llm)`} |
| **输出** | F1 / para F1 / hn F1 / novel F1 / ok_calls / LLM calls |
| **代码位置** | [attrhc/decompose/](../attrhc/decompose/) 子包；exp_crag_ablations.py 加 A9 分支 |
| **源数据** | [results/exp_crag_ablation_A9-rule](../results/exp_crag_ablation_A9-rule/) · [A9-llm](../results/exp_crag_ablation_A9-llm/) |
| **关键发现** | **LLM 反而跌 0.7pp**（novel 跌 1.3pp）—— 反直觉负面发现；原因：LLM 给更多 sub_goals（m_max=6 vs rule 1-3），多余 sub_goals 带来 noise；**设计含义：不推荐部署 LLM decomposer**（2x 成本 + 0.7pp 损失）|

---

## 2. P 系列 — 参数灵敏度扫描（9 类）

### 2.1 P1 — θ_ω 缓存 lookup cosine 阈值扫描 ✅

| 字段 | 内容 |
|------|------|
| **目标** | 扫 θ_ω ∈ {0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90} 8 变体在 `attrhc_static` 的 F1 / FP：定位 F1 峰值 (预期 θ_ω=0.80) 与 v6 默认 0.85 的差 (≤0.3pp 噪声内)；<0.70 区间需报告 FP 爆炸 (39.9%) 以支撑 §IV.C design implication |
| **跑在哪个 config** | `attrhc_static` |
| **变体数** | 8 (0.50 / 0.60 / 0.65 / 0.70 / 0.75 / 0.80 / 0.85 / 0.90) |
| **优先级** | 🟢 P3（已跑完） |
| **输入** | 700 test × 8 变体 = 5600 query；变体：θ_ω ∈ {0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90} |
| **输出** | F1 / para F1 / hn F1 / novel F1 / hit / FP |
| **源数据** | [P1-0.50](../results/exp_crag_ablation_P1-0.50/) · [P1-0.60](../results/exp_crag_ablation_P1-0.60/) · [P1-0.65](../results/exp_crag_ablation_P1-0.65/) · [P1-0.70](../results/exp_crag_ablation_P1-0.70/) · [P1-0.75](../results/exp_crag_ablation_P1-0.75/) · [P1-0.80](../results/exp_crag_ablation_P1-0.80/) · [P1-0.85](../results/exp_crag_ablation_P1-0.85/) · [P1-0.90](../results/exp_crag_ablation_P1-0.90/) |
| **关键发现** | **F1 峰值在 0.80**（0.6872），v6 默认 0.85 略低（0.6848，差 0.24pp 在 noise 内）；0.50 FP 39.9%；0.90 recall 跌至 40.8% |
| **建议** | 新推荐默认 0.80，但 0.85 也可接受；论文推荐保持 0.85 以减小 change |

### 2.2 P2 — Score Plateau B 扫描 ✅

| 字段 | 内容 |
|------|------|
| **目标** | 扫 plateau_bins B ∈ {2, 5, 10, 20, 50} 5 变体在 `attrhc_off` 的 F1：验证 B 完全不影响 Pareto 边界 (差 ≤0.6pp 噪声内)；与 A1-no-plateau (B=1) 一致即可声明"plateau 离散化是形式化细节" |
| **跑在哪个 config** | `attrhc_off` |
| **变体数** | 5 (2 / 5 / 10 / 20 / 50) |
| **优先级** | 🟢 P3（已跑完） |
| **输入** | 700 test × 5 变体 = 3500 query；变体：plateau_bins ∈ {2, 5, 10, 20, 50} |
| **输出** | F1 / para F1 / hn F1 / novel F1 |
| **源数据** | [P2-2](../results/exp_crag_ablation_P2-2/) · [P2-5](../results/exp_crag_ablation_P2-5/) · [P2-10](../results/exp_crag_ablation_P2-10/) · [P2-20](../results/exp_crag_ablation_P2-20/) · [P2-50](../results/exp_crag_ablation_P2-50/) |
| **关键发现** | B 2-50 全部 F1 ∈ [0.246, 0.252]（差 0.6pp 噪声内）—— **plateau B 在该数据集上完全不影响结果**；与 A1-no-plateau (B=1) 一致 |

### 2.3 P3 — TypedSubmodular coverage threshold τ_cov sweep ⏳

| 字段 | 内容 |
|------|------|
| **目标** | 扫 τ_cov ∈ {0.2, 0.4, 0.6, 0.7, 0.8, 0.9} 6 变体在 `attrhc_off` 的 F1：定位 F1 峰值并报告 τ_cov 的稳健区间 (差 ≤0.5pp)；论文可声明 τ_cov 选默认值无需重调 |
| **跑在哪个 config** | `attrhc_off` |
| **变体数** | 6 (τ_cov ∈ {0.2, 0.4, 0.6, 0.7, 0.8, 0.9}) |
| **优先级** | 🟢 P2（未跑，定位 τ_cov 默认值） |
| **输入** | 700 test × 6 变体 = 4200 query；变体：τ_cov ∈ {0.2, 0.4, 0.6, 0.7, 0.8, 0.9} |
| **输出** | F1 / para F1 / hn F1 / novel F1 |
| **代码改动** | SkylineRetriever 已有 τ_cov 参数；exp_crag_ablations.py 加 P3 分支 + `_resolve_p3_tau_cov` |
| **入口** | `python -m experiments.exp_crag_ablations --ablation P3 --variant <tau_cov>` |
| **估时** | ~1.5 h |
| **关联 REVIEW** | review_0609 W4 |

### 2.4 P4 — Cache capacity（max_capacity）扫描 ✅

| 字段 | 内容 |
|------|------|
| **目标** | 扫 max_capacity ∈ {50, 100, 200, 400, 800} 5 变体在 `attrhc_static` 的 F1 / hit：找 200 是否为关键门槛 (≥200 时 F1 几乎饱和)；与 warmup size 联合说明 cache capacity 选 ≥ warmup_size 即可 |
| **跑在哪个 config** | `attrhc_static` |
| **变体数** | 5 (50 / 100 / 200 / 400 / 800) |
| **优先级** | 🟢 P3（已跑完） |
| **输入** | 700 test × 5 变体 = 3500 query；变体：max_capacity ∈ {50, 100, 200, 400, 800} |
| **输出** | F1 / para F1 / hn F1 / novel F1 / hit / FP |
| **源数据** | [P4-50](../results/exp_crag_ablation_P4-50/) · [P4-100](../results/exp_crag_ablation_P4-100/) · [P4-200](../results/exp_crag_ablation_P4-200/) · [P4-400](../results/exp_crag_ablation_P4-400/) · [P4-800](../results/exp_crag_ablation_P4-800/) |
| **关键发现** | 50→100→200 飞跃 (0.36→0.47→0.69)；**200 是关键门槛**：≥200 时 F1 几乎饱和 (0.687-0.689)；400/800 与 200 完全等效（因为只有 200 warmup entries 可填） |

### 2.5 P5 — AEJ Grounding Threshold 扫描 ✅

| 字段 | 内容 |
|------|------|
| **目标** | 扫 grounding_threshold ∈ {0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80} 7 变体在 `attrhc_adaptive` 的 F1：验证 AEJ 任意 threshold 都 work (差 ≤0.3pp 噪声内)；与 vCache-verified (F1=0.2505) 对比凸显 AEJ 是 zero-LLM substitute for LLM-as-judge |
| **跑在哪个 config** | `attrhc_adaptive` |
| **变体数** | 7 (0.20 / 0.30 / 0.40 / 0.50 / 0.60 / 0.70 / 0.80) |
| **优先级** | 🟢 P3（已跑完，结论强） |
| **输入** | 700 test × 7 变体 = 4900 query；变体：grounding_threshold ∈ {0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80} |
| **输出** | F1 / para F1 / hn F1 / novel F1 / hit |
| **代码位置** | [attrhc/verifier/aej.py](../attrhc/verifier/aej.py) + AttrHCAdaptiveRunner 加 `grounding_threshold: float = 0.50` 参数 |
| **源数据** | [P5-0.20](../results/exp_crag_ablation_P5-0.20/) · [P5-0.30](../results/exp_crag_ablation_P5-0.30/) · [P5-0.40](../results/exp_crag_ablation_P5-0.40/) · [P5-0.50](../results/exp_crag_ablation_P5-0.50/) · [P5-0.60](../results/exp_crag_ablation_P5-0.60/) · [P5-0.70](../results/exp_crag_ablation_P5-0.70/) · [P5-0.80](../results/exp_crag_ablation_P5-0.80/) |
| **关键发现** | 7 个 threshold 全部 F1 ∈ [0.685, 0.688]（差 0.3pp）—— **AEJ threshold 完全 robust**；对比 vCache-verified (F1=0.2505)：AEJ 让 AttrHC 跑到 0.687，vCache 永远 0.25 |
| **设计含义** | AEJ 是 zero-LLM substitute for LLM-as-judge，部署不需要调 threshold |

### 2.6 P6 — PerEntryOnlineLearner δ（CI 显著性水平）扫描 ✅

| 字段 | 内容 |
|------|------|
| **目标** | 扫 δ ∈ {0.01, 0.05, 0.10, 0.15, 0.20} 5 变体在 `attrhc_adaptive` 的 F1：验证 δ 完全不影响结果 (差 ≤0.2pp 噪声内)；根因是 gold warmup 下没有 noisy feedback，δ 真正价值在 noisy scenario |
| **跑在哪个 config** | `attrhc_adaptive` |
| **变体数** | 5 (0.01 / 0.05 / 0.10 / 0.15 / 0.20) |
| **优先级** | 🟢 P3（已跑完） |
| **输入** | 700 test × 5 变体 = 3500 query；变体：δ ∈ {0.01, 0.05, 0.10, 0.15, 0.20} |
| **输出** | F1 / para F1 / hn F1 / novel F1 / hit |
| **代码位置** | [attrhc/cache/online_learner.py](../attrhc/cache/online_learner.py) 已有 `delta: float = 0.05` 参数 |
| **源数据** | [P6-0.01](../results/exp_crag_ablation_P6-0.01/) · [P6-0.05](../results/exp_crag_ablation_P6-0.05/) · [P6-0.10](../results/exp_crag_ablation_P6-0.10/) · [P6-0.15](../results/exp_crag_ablation_P6-0.15/) · [P6-0.20](../results/exp_crag_ablation_P6-0.20/) |
| **关键发现** | δ 0.01-0.20 全部 F1 ∈ [0.686, 0.688]（差 0.2pp 噪声内）—— **δ 完全不影响结果**；根因：gold warmup 下 per-entry learner 没有 noisy feedback 可学 |

### 2.7 P7 — Recency Decay λ 扫描 ✅

| 字段 | 内容 |
|------|------|
| **目标** | 扫 decay_lambda ∈ {1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 1e-2} 6 变体在 `attrhc_static` 的 F1：验证 recency 不是主导淘汰信号 (差 ≤0.3pp 噪声内)；CRAG balanced test query 在 5 分钟内发起，所有 entry recency 相近 |
| **跑在哪个 config** | `attrhc_static` |
| **变体数** | 6 (1e-5 / 5e-5 / 1e-4 / 5e-4 / 1e-3 / 1e-2) |
| **优先级** | 🟢 P3（已跑完） |
| **输入** | 700 test × 6 变体 = 4200 query；变体：decay_lambda ∈ {1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 1e-2} per-second |
| **输出** | F1 / para F1 / hn F1 / novel F1 / hit |
| **代码位置** | [attrhc/cache/attrhc.py](../attrhc/cache/attrhc.py) 已有 `decay_lambda: float = 1e-4` 参数 |
| **源数据** | [P7-1e-05](../results/exp_crag_ablation_P7-1e-05/) · [P7-5e-05](../results/exp_crag_ablation_P7-5e-05/) · [P7-1e-04](../results/exp_crag_ablation_P7-1e-04/) · [P7-5e-04](../results/exp_crag_ablation_P7-5e-04/) · [P7-1e-03](../results/exp_crag_ablation_P7-1e-03/) · [P7-1e-02](../results/exp_crag_ablation_P7-1e-02/) |
| **关键发现** | λ 1e-5 到 1e-2 全部 F1 ∈ [0.684, 0.687]（差 0.3pp）—— **recency 不是主导淘汰信号**；根因：CRAG balanced test set 的 query 在 5 分钟内发起（warmup 同步），所有 entry 有相近的 recency score |

### 2.8 P8 — AEJ fuzzy thresholds (entity × keyword) sweep ⏳

| 字段 | 内容 |
|------|------|
| **目标** | 扫 entity_fuzzy × kw_fuzzy 12 组合在 `attrhc_adaptive` 的 F1 / FP：填实 method.tex:174 "selected by a small grid search" 声明；与 P5 互补（固定一个变量调其他）；定位 AEJ fuzzy 阈值最优组合并报告稳健区间 |
| **跑在哪个 config** | `attrhc_adaptive` |
| **变体数** | 12 (entity ∈ {70, 75, 80, 85, 90, 95} × kw ∈ {65, 70, 75, 80, 85, 90}) = 36 减重复取 12 unique |
| **优先级** | 🟢 P2（未跑，但 P5 已证明 AEJ 任意 threshold 都 work，可能 ROI 低） |
| **输入** | 700 test × 12 变体 = 8400 query；变体：entity_fuzzy ∈ {70, 75, 80, 85, 90, 95} × kw_fuzzy ∈ {65, 70, 75, 80, 85, 90} |
| **输出** | F1 / para F1 / hn F1 / novel F1 / FP |
| **代码改动** | exp_crag_ablations.py 加 P8 分支 + `_resolve_p8_fuzzy` |
| **入口** | `python -m experiments.exp_crag_ablations --ablation P8 --variant <e,k>` |
| **估时** | ~1.5 h |
| **关联 A/P** | A5 (verifier mode) / P5 (AEJ θ) / EXP-N6 (AEJ weight) — 固定一个变量调其他 |
| **关联 REVIEW** | review_0609 W4 |

### 2.9 P9 — Warmup Size 扫描（cold-start）✅

| 字段 | 内容 |
|------|------|
| **目标** | 扫 warmup_size ∈ {50, 100, 200, 400} 4 变体在 `attrhc_static` 的 F1 / hit / FP：含 P9-400 反例（跌 5.5pp），说明 warmup 数据质量 > 数量（CRAG dev split=0 的 200 new entries 与 balanced test 分布错位） |
| **跑在哪个 config** | `attrhc_static` |
| **变体数** | 4 (50 / 100 / 200 / 400) |
| **优先级** | 🟢 P3（已跑完，含反直觉负面发现） |
| **输入** | 700 test × 4 变体 = 2800 query；变体：warmup_size ∈ {50, 100, 200, 400} |
| **输出** | F1 / para F1 / hn F1 / novel F1 / hit / FP |
| **源数据** | [P9-50](../results/exp_crag_ablation_P9-50/) · [P9-100](../results/exp_crag_ablation_P9-100/) · [P9-200](../results/exp_crag_ablation_P9-200/) · [P9-400](../results/exp_crag_ablation_P9-400/) |
| **关键发现** | 50/100/200 曲线与 P4 一致；**P9-400 (F1=0.63) 比 P9-200 (F1=0.69) 跌 5.5pp 意外！** 400 中 200 是新加的（来自 CRAG dev split=0），新 entries 抢占了 cache 容量；**设计含义：warmup 数据质量 > 数量** |

---

## 3. EXP-N 系列 — REVIEW 触发的额外实验

### 3.1 EXP-N1 — M4 多嵌入曲线 🟡

| 字段 | 内容 |
|------|------|
| **目标** | 测 3 embedders (BGE-base-en-v1.5 / paraphrase-albert-small-v2 / all-mpnet-base-v2) × 2 systems (attrhc_static / gptcache_on) × 3 τ (0.70 / 0.80 / 0.85) = 18 cells 的 F1：验证 typed-attr 优势 embedder-robust (τ=0.85 时 attrhc_static - gptcache_on 稳定 +3-4pp)；支撑 §II 失败模式解释（不只是 ALBERT 容量问题） |
| **矩阵** | 1 dataset (CRAG) × 3 embedders × 2 systems × 3 τ = **18 cell** |
| **变体** | embedder ∈ {BGE-base-en-v1.5, paraphrase-albert-small-v2, all-mpnet-base-v2} × system ∈ {attrhc_static, gptcache_on} × τ ∈ {0.70, 0.80, 0.85} |
| **跑量** | 200 query / cell（节省时间），@3h 总计 |
| **优先级** | 🔴 P0（已跑完，论文 [experiment.tex:247-272](../../../AttrHC_Draft/content/experiment.tex#L247) 已有结果，但 claim 需复跑落盘） |
| **声称源数据** | [results/exp_n1_multi_embed/master_summary.json](../results/exp_n1_multi_embed/master_summary.json) + 18 cell per-query JSONL |
| **实际状态** | ⚠️ **目录不存在** |
| **关键发现（声称）** | τ=0.85 时 attrhc_static vs gptcache_on F1 差稳定 +3-4pp（BGE 3.8 / ALBERT 3.3 / mpnet 4.1）—— typed-attr 优势 embedder-robust |
| **关联 REVIEW** | 旧 review M4 + m8 + review_0609 W4 |
| **需复跑** | 🔴 高：review_0609 把"缺多嵌入曲线"升为拒稿信号 |

### 3.2 EXP-N2 — M5 三个 Obvious Non-Cache Baselines 🟡

| 字段 | 内容 |
|------|------|
| **目标** | 测 self_query / hybrid_search / metadata_postfilter 3 baseline × 700 test 的 F1：证明 non-cache F1 floor ∈ [0.229, 0.240]（差 < 1.2pp）；与 v6 cache system 对比凸显 cache 提供 ~+0.40 F1 提升 |
| **变体** | 3 (self_query / hybrid_search / metadata_postfilter) |
| **跑量** | 700 test × 3 = 2100 query，@21 min |
| **优先级** | 🔴 P0（论文 [experiment.tex:128-130](../../../AttrHC_Draft/content/experiment.tex#L128) 已列入主表，但源数据需复跑落盘） |
| **声称源数据** | [results/exp_crag_expn2_baselines/summary.json](../results/exp_crag_expn2_baselines/summary.json) + 3 per_query.jsonl |
| **实际状态** | ⚠️ **目录不存在** |
| **关键发现（声称）** | 3 baseline F1 全部 ∈ [0.229, 0.240]（差 < 1.2pp）—— 纯 retrieval method 在 noise floor；与 v6 cache system 对比 cache 提供 ~+0.40 F1 提升 |
| **基线来源** | LangChain SelfQueryRetriever / BM25+dense+RRF hybrid / dense top-40 → exact metadata filter |
| **需复跑** | 🟡 中：数据已在论文主表，但缺本地 result dir |

### 3.3 EXP-N3 — M6 5-Seed Stability Sweep 🟡

| 字段 | 内容 |
|------|------|
| **目标** | 测 seed ∈ {42, 123, 2024, 7, 999} × 4 systems (gptcache_off / gptcache_on / vcache_static / attrhc_static) = 20 cells 的 F1：报告 std ≤ 0.0013 的 variance band（比 plan 假设窄 30-50×），支撑 m7 复现性声明；5/5 seed ranking 一致即可声明 deterministic |
| **矩阵** | 5 seeds × 4 systems = **20 cell** |
| **变体** | seed ∈ {42, 123, 2024, 7, 999} × system ∈ {gptcache_off, gptcache_on, vcache_static, attrhc_static} |
| **跑量** | 700 test × 20 = 14000 query，@2h 57min |
| **优先级** | 🔴 P0（REVIEW 显式要求） |
| **声称源数据** | [results/exp_n3_seed{S}_{C}/summary.json](../results/) (20 文件) |
| **实际状态** | ⚠️ **目录不存在** |
| **关键发现（声称）** | 全 4 system std ≤ 0.0013 F1（**variance band 比 plan 假设窄 30-50×**）；ranking 5/5 seed 完全一致：attrhc_static (0.686) > gptcache_on (0.649) > vcache_static (0.627) > gptcache_off (0.251) |
| **需复跑** | 🟡 中：是 variance sweep，跑 3h；论文需数字但尚未填 |

### 3.4 EXP-N4 — |C|=1000/2000/5000 Dropout Latency 🟡

| 字段 | 内容 |
|------|------|
| **目标** | 测 capacity ∈ {200, 500, 1000, 2000, 5000} × policy ∈ {pareto, lru} = 10 cells 的 insert 路径 wall-clock 延迟 (timed_inserts=100/cell)：答 REVIEW m6 "Pareto-diversity dropout 复杂度" 疑问；预期 Pareto slope 1.47 / LRU slope 1.0，cap ≤ 2000 可控，cap ≥ 5000 需 async insert 或 cache 拆分 |
| **矩阵** | 5 caps × 2 policies = **10 cell** |
| **变体** | capacity ∈ {200, 500, 1000, 2000, 5000} × policy ∈ {pareto, lru}；timed_inserts=100 per cell |
| **跑量** | 纯 cache 路径（无 LLM），@19 min（plan 估 3h 严重偏高） |
| **优先级** | 🟡 P1（REVIEW 显式要求 + 论文方法段兜底） |
| **声称源数据** | [results/exp_n4_dropout_latency/exp_n4_cap{C}_{P}/summary.json](../results/) + master_summary.json |
| **实际状态** | ⚠️ **目录不存在** |
| **关键发现（声称）** | Pareto slope 1.47 / LRU slope 1.0；gap 在 cap=5000 时拉到 770×（pareto 3.7s vs lru 4.8ms per insert）；**m6 答完：Pareto 在 cap ≤ 2000 可控，cap ≥ 5000 需 async insert 或 cache 拆分** |
| **代码位置** | [experiments/exp_dropout_latency.py](../experiments/exp_dropout_latency.py) + [attrhc/cache/attrhc.py](../attrhc/cache/attrhc.py) insert() body 加 wall-clock timing |
| **计划文档** | [docs/experiments/2026-06-07-exp-n4-plan.md](./2026-06-07-exp-n4-plan.md) |
| **需复跑** | 🟡 中：纯 cache 路径，跑 19 min |

### 3.5 EXP-N5 — A9 LLM Decomposition（升 P1）⏳

| 字段 | 内容 |
|------|------|
| **目标** | A9 已有 2 变体结果（rule vs llm），本实验是扩展为 LLM 详细配置 sweep（m_max、prompt 模板等）：因 A9 已证 LLM 跌 0.7pp，ROI 极低 |
| **优先级** | 🟢 P2（未跑，与 A9 高度重叠） |
| **建议** | **不跑**——A9 已回答；如需要可在论文写 "A9 给出结论" 即可 |

### 3.6 EXP-N6 — AEJ 权重 (0.45, 0.30, 0.25) 网格 ⏳

| 字段 | 内容 |
|------|------|
| **目标** | 扫 w_ent × w_kw 5×5 = 25 unique + 2 corner (entity-only, attr-only) = 27 cells 在 `attrhc_adaptive` 的 F1：填实 method.tex:174 "selected by a small grid search" 声明；定位 AEJ 权重最优组合并报告稳健区间 |
| **矩阵** | 5×5 (w_ent × w_kw, w_attr=1-w_ent-w_kw, sum=1) = 25 unique configs + 2 corner (entity-only, attr-only) = **27 cells** |
| **变体** | w_ent ∈ {0.3, 0.4, 0.45, 0.5, 0.6} × w_kw ∈ {0.2, 0.25, 0.3, 0.35, 0.4} |
| **跑量** | 700 test × 27 = 18900 query，@3 h |
| **跑在哪个 config** | `attrhc_adaptive` |
| **优先级** | 🟡 P1（REVIEW 显式要求 m5） |
| **代码位置** | [experiments/exp_aej_weight_grid.py](../experiments/exp_aej_weight_grid.py)（已写好但未跑）|
| **入口** | `python -m experiments.exp_aej_weight_grid --w_ent 0.3,0.4,0.45,0.5,0.6 --w_kw 0.2,0.25,0.3,0.35,0.4` |
| **计划文档** | [docs/experiments/2026-06-07-exp-n6-plan.md](./2026-06-07-exp-n6-plan.md) |
| **关联 A/P** | A5 (AEJ variants) / P5 (AEJ θ) / P8 (AEJ fuzzy) |
| **关联 REVIEW** | m5 + review_0609 W4 |

### 3.7 EXP-N7 — AEJ 空证据 (1,0.5)→(0.5,0.5) 修正 ⏳

| 字段 | 内容 |
|------|------|
| **目标** | 将 aej.py neutral pair (1, 0.5) 改为 (0.5, 0.5) 后重跑 A5 4 变体：答 P2-3 疑问 (当前 neutral pair 偏大可能给 free pass)；预期 (0.5, 0.5) 接近 θ=0.5 边界，需报告影响 |
| **变体** | 1 line code change + 重跑 A5 4 个变体 = **4 cells** |
| **跑量** | 700 test × 4 = 2800 query，@~15 min |
| **优先级** | 🟢 P2（未跑） |
| **代码改动** | [attrhc/verifier/aej.py](../attrhc/verifier/aej.py) 1 行（return (0.5, 0.5)） |
| **关联 A/P** | A5 (AEJ variants) — A5-aej 用 (0.5, 0.5) 后行为变；P5 (AEJ θ) — (0.5, 0.5) 接近 θ=0.5 边界 |
| **关联 REVIEW** | P2-3 |

### 3.8 EXP-N8 — n=8 per-entry bootstrap 偏差/方差 ⏳

| 字段 | 内容 |
|------|------|
| **目标** | 1000 bootstrap resamples × A6-adaptive 8 entries：测 N_min=8 时的 bootstrap CI width；支撑 method.tex:159 caveat "asymptotic, unregularized, not finite-sample validated" 的实证；纯 stats 无 LLM |
| **变体** | 1000 bootstrap resamples × A6-adaptive 8 entries = **1 cell** |
| **跑量** | 纯 stats，无 LLM，@~1 h |
| **优先级** | 🟢 P2（未跑） |
| **代码** | 新建 [experiments/exp_bootstrap_gamma.py](../experiments/exp_bootstrap_gamma.py) |
| **关联 A/P** | A6 (per-entry adaptive) / P6 (δ sweep) |
| **关联 REVIEW** | m4 |

### 3.9 EXP-N9 — RAG-Sketch 同 ContentDB 对比 ⏳

| 字段 | 内容 |
|------|------|
| **目标** | 在共享 ContentDB / BGE-base / gpt-4.1-mini generator 上跑 RAG-Sketch（ref [16] Zhu 2026, eprint 2602.04491）：加 1 row 到 main table；公平对比 AttrSC 与 SOTA 检索-缓存系统 |
| **变体** | 1 个 baseline 加 1 row 到 main table |
| **跑量** | 700 test × 1 = 700 query，@~6 h（含 RAG-Sketch code 集成） |
| **优先级** | 🟢 P2（未跑） |
| **关联 A/P** | Main results table（加 RAG-Sketch 一行） |
| **关联 REVIEW** | m9 |

### 3.10 EXP-N10 — 时间子目标边角案例表 ⏳

| 字段 | 内容 |
|------|------|
| **目标** | 测 20-30 个 edge case query × Jaccard 1/2 子目标匹配：扩展 method.tex:22 Jaccard 1/2 算例；纯 decompose 无 LLM；支撑 §II 时间子目标定义的具体 case |
| **变体** | 1 个 case study |
| **跑量** | 20-30 query，无 LLM（纯 decompose），@~1 h |
| **优先级** | 🟢 P2（未跑） |
| **代码** | 新建 [experiments/exp_time_edges.py](../experiments/exp_time_edges.py) |
| **关联 A/P** | m3 (time sub-goal) |
| **关联 REVIEW** | m3 |

---

## 4. review_0609 触发的全新实验（Stanford Agentic Reviewer Reject）

> 这些实验**不在 ablation-progress.md 原 16 个任务清单中**，是 2026-06-08 新 review 升级的缺口。全部为 P0 或 P1。
>
> **说明：** 原 §4.4 EXP-N-AEJ-Shift (AEJ 校准漂移 CRAG vs MS-MARCO) 已被删除——因本论文 v4 设计不再包含 MS-MARCO 实验，AEJ 校准漂移实验失去对照数据集。若后续需要跨域 drift 评估，应改用 §V.2 (CRAG 域内 split 漂移) 或新增数据集后重启。

### 4.1 EXP-N-FPR-Decouple — FPR_AEJ vs FPR_EM 一致性 🔴 P0

| 字段 | 内容 |
|------|------|
| **目标** | 在 100-query 均匀采样上同时跑 FPR_AEJ (operational) 与 FPR_EM (gold answer) 并报告 Jaccard / |Δ|：答 W7 排除 AEJ-as-FPR-oracle circularity；若 Jaccard ≥ 0.8 且 |Δ| ≤ 0.05 则 AEJ ≈ EM 可作 FPR oracle |
| **变体** | 1 个对照实验（main table 4 systems 都在 100 子样本上重算 FPR_EM） |
| **跑量** | 100 query × 4 systems = 400 query（@0.5 h）|
| **优先级** | 🔴 P0（REVIEW 显式要求 W7） |
| **输入** | 4 cache system 在 100-query 均匀采样上的 FPR 重新评估 |
| **输出** | FPR_AEJ / FPR_EM / Jaccard / |Δ| 表 |
| **代码改动** | 新建 [experiments/exp_fpr_decouple.py](../experiments/exp_fpr_decouple.py)；用 `cache/results/results.jsonl` 重新计算 EM |
| **关联 REVIEW** | review_0609 W7（"FPR_AEJ vs FPR_EM 并列报告"） |
| **估时** | ~0.5 h |

### 4.2 EXP-N-Scale — |C| 延迟曲线 🔴 P0

| 字段 | 内容 |
|------|------|
| **目标** | 扫 |C| ∈ {500, 1000, 5000, 10000, 50000} × 3 percentiles = 15 cells 在 `attrhc_static` 的 p50/p95/p99 ms：答 review_0609 W1/Q1/Q7；预期 Tier-2 随 |C| 线性增长，50k 时仍可控（待定 ms） |
| **矩阵** | 1 system (attrhc_static) × 5 capacities × 3 percentile = **15 cells** |
| **变体** | |C| ∈ {500, 1000, 5000, 10000, 50000}；timed_inserts=100 per cell + timed_lookup=200 per cell |
| **优先级** | 🔴 P0（REVIEW 显式要求 W1） |
| **输入** | 5 capacity × 200 lookup = 1000 timed lookup |
| **输出** | Tier-1 p50/p95/p99 ms；Tier-2 p50/p95/p99 ms；insert 路径 ms |
| **代码改动** | 新建 [experiments/exp_n_scale.py](../experiments/exp_n_scale.py)；复用 EXP-N4 的 timing 接口 |
| **关联 REVIEW** | review_0609 W1 + Q1 + Q7 |
| **估时** | ~4 h（cap=50k Pareto 路径需批处理） |

### 4.3 EXP-N-NoBucket — noisy extractor 对 skip-if-no-bucket 的影响 🔴 P0

| 字段 | 内容 |
|------|------|
| **目标** | 在 200 query 上 drop τ with prob p ∈ {0, 0.1, 0.2} 测 FPR / hit rate：模拟 extractor 漏召回；答 review_0609 W2/Q4；与概率安全界 (1-r_τ)² 对齐验证公式；预期 p=0.2 时 FPR 下降、hit 下降 |
| **矩阵** | 1 system (attrhc_static) × 3 drop rates × 200 query = **600 query** |
| **变体** | p ∈ {0, 0.1, 0.2} |
| **跑量** | 200 test × 3 = 600 query（部分随机 drop） |
| **优先级** | 🔴 P0（REVIEW 显式要求 W2） |
| **输入** | 200 query，随机 drop 1 个 τ with prob p |
| **输出** | FPR / hit rate / by_type F1 |
| **代码改动** | 新建 [experiments/exp_n_no_bucket.py](../experiments/exp_n_no_bucket.py)；RuleBasedDecomposer 加 `drop_prob` 参数 |
| **关联 REVIEW** | review_0609 W2 + Q4 |
| **估时** | ~2 h |

### 4.4 Schema-Ablation — schema 完整性消融 🟡 P1

| 字段 | 内容 |
|------|------|
| **目标** | 测 schema ∈ {full, omit_GEO, omit_NUMERIC, add_DOMAIN_TYPE} 4 cells 的 hit/FPR：答 review_0609 Q6 schema 完整性消融；预期 omit GEO/NUMERIC 跌 hit，add domain type 微提升或持平 |
| **矩阵** | 1 system (attrhc_static) × 4 schema variants = **4 cells** |
| **变体** | schema ∈ {full, omit_GEO, omit_NUMERIC, add_DOMAIN_TYPE} |
| **跑量** | 700 test × 4 = 2800 query，@~2 h |
| **优先级** | 🟡 P1（REVIEW 显式要求 Q6） |
| **代码改动** | [attrhc/decompose/](../attrhc/decompose/) 加 schema 启用/禁用 config；[experiments/exp_schema_ablation.py](../experiments/exp_schema_ablation.py) 新建 |
| **关联 REVIEW** | review_0609 Q6 |
| **估时** | ~2 h |

### 4.5 vCache-dev-tune — vCache 在 CRAG dev split 上调优变体 🟡 P1

| 字段 | 内容 |
|------|------|
| **目标** | 在 CRAG dev split 上 sweep HNSW efSearch × threshold 16 cells，best-effort 调优 vCache：答 review_0609 W6/Q5；预期 vCache 在 typed hard negatives 上仍受 MTEB 设计假设限制，无法追平 AttrSC |
| **变体** | 1 (vcache_dev_tune) + 1 (vcache_static) baseline |
| **跑量** | 700 test × 2 = 1400 query，@~4 h（含 dev split 上 sweep） |
| **优先级** | 🟡 P1（REVIEW 显式要求 W6） |
| **代码改动** | [baselines/semantic_caching/](../baselines/semantic_caching/) vCache 包装加 dev_tune mode；HNSW efSearch 网格 {32, 64, 128, 256} × threshold {0.5, 0.7, 0.8, 0.9} = 16 cells 上 dev |
| **关联 REVIEW** | review_0609 W6 + Q5 |
| **估时** | ~4 h |

### 4.6 GPTCache + entity_gate / entity_gate+time_jaccard / Self-Query+attr / Hybrid+attr — 4 个属性感知 baseline 🔴 P0

| 字段 | 内容 |
|------|------|
| **目标** | 测 GPTCache+entity_gate / GPTCache+entity_gate+time_jaccard / Self-Query+attr / Hybrid+attr 4 baselines × 700 test：答 review_0609 W5/Q3；公平对比属性感知基线；预期 AttrSC 仍领先 ≥X pp（待 P0 主表数字） |
| **矩阵** | 4 baseline × 700 test = **4 cells** |
| **变体** | (1) GPTCache + entity_gate（WRatio ≥ 90）<br>(2) GPTCache + entity_gate + time_jaccard<br>(3) Self-Query + attribute-aware variant<br>(4) Hybrid Search + attribute-aware variant |
| **跑量** | 700 test × 4 = 2800 query，@~8 h（含 baseline code 集成） |
| **优先级** | 🔴 P0（REVIEW 显式要求 W5） |
| **代码改动** | (1)(2) 包装 [baselines/semantic_caching/](../baselines/semantic_caching/) GPTCache 加 entity_gate 前置 filter；<br>(3) LangChain SelfQueryRetriever 接 typed metadata schema；<br>(4) BM25+dense+RRF hybrid 加 attribute filter |
| **入口** | 4 个独立 `exp_*.py` 文件 + main table row |
| **关联 REVIEW** | review_0609 W5 + Q3 |
| **估时** | ~8 h |

---

## 5. 总优先级矩阵（按 ROI 排序）

### 5.1 🔴 P0（必解决，否则拒稿） — 10 项 / ~44 h

| 优先级 | 任务 ID | 状态 | 估时 | 关联 REVIEW |
|--------|--------|------|------|-------------|
| 1 | **EXP-N-FPR-Decouple** | ⏳ | 0.5 h | W7 |
| 2 | **GPTCache + entity_gate / entity_gate+time_jaccard** (2 baseline) | ⏳ | 4 h | W5/Q3 |
| 3 | **EXP-N-Scale** | ⏳ | 4 h | W1/Q1/Q7 |
| 4 | **EXP-N-NoBucket + A-strict-gate** | ⏳ | 2 h | W2/Q4 |
| 5 | **Schema-Ablation** | ⏳ | 2 h | Q6 |
| 6 | **vCache-dev-tune** | ⏳ | 4 h | W6/Q5 |
| 7 | **A5 / A8 源数据复跑** | 🟡 | 1 h | W4 |
| 8 | **EXP-N1 / EXP-N2 源数据复跑** | 🟡 | 3 h | M4/M5 |
| 9 | **EXP-N3 / EXP-N4 源数据复跑** | 🟡 | 3 h | M6/m6 |
| 10 | **4 个新属性感知 baseline (W5) 全套** | ⏳ | 8 h | W5/Q3 |

### 5.2 🟡 P1（强烈建议）— 4 项 / ~14 h

| 优先级 | 任务 ID | 状态 | 估时 | 关联 REVIEW |
|--------|--------|------|------|-------------|
| 1 | **EXP-N6** (AEJ 权重网格) | ⏳ | 3 h | m5 |
| 2 | **Self-Query+attr / Hybrid+attr** (2 baseline) | ⏳ | 4 h | W5/Q3 |
| 3 | **P8** (AEJ fuzzy 12 cells) | ⏳ | 1.5 h | m5 |
| 4 | **P3** (τ_cov sweep) | ⏳ | 1.5 h | — |

### 5.3 🟢 P2（提升质量）— 5 项 / ~10 h

| 优先级 | 任务 ID | 状态 | 估时 | 关联 REVIEW |
|--------|--------|------|------|-------------|
| 1 | **EXP-N7** (AEJ 1,0.5→0.5,0.5) | ⏳ | 0.5 h | P2-3 |
| 2 | **EXP-N8** (n=8 bootstrap) | ⏳ | 1 h | m4 |
| 3 | **EXP-N9** (RAG-Sketch) | ⏳ | 6 h | m9 |
| 4 | **EXP-N10** (time edges) | ⏳ | 1 h | m3 |
| 5 | **EXP-N5** (LLM decompose sweep) | ⏳ | — | 与 A9 重复，建议不跑 |

---

## 6. 通用实验设置（所有 ablation 共享）

| 项目 | 值 |
|------|----|
| 数据集 | CRAG balanced (200 gold warmup + 700 test) |
| Strata | paraphrase=400 / typed_hard_neg=150 / novel=150 |
| Warmup 模式 | gold (ex.answers[0], 0 LLM calls) |
| Warmup 文件 | `cache/crag_warmup_gold.jsonl` (200 entries) |
| ContentDB | `cache/crag_enriched_local.pkl` (9703 docs) |
| 文本编码 | BAAI/bge-base-en-v1.5 (768d) |
| 子目标编码 | TimeEncoder=6d, NumericEncoder=8d, GeoEncoder=8d |
| LLM | gpt-4.1-mini via OpenAI (`--base-url https://api.openai.com/v1`) |
| LLM seed | 42（通过 OpenAI API `seed=` 最佳努力可复现）|
| Temperature | 0.1 |
| top_k | 8 |
| Decomposer（默认）| spaCy NER + regex（RuleBasedDecomposer）|
| Runner 入口 | `python -m experiments.exp_crag_ablations --ablation <X> --variant <Y>` |
| 调度器 | `bash logs/run_all_ablations.sh`（Phase 1）+ `bash logs/run_phase2_ablations.sh`（Phase 2）|

**评估指标（每 stratum 内 macro-averaged）：**
- EM (Exact Match) — SQuAD-style
- F1 (token-level overlap)
- Hit rate — 缓存命中比例
- FP rate — 命中中错误比例（AEJ oracle）
- Latency p50 / p95 (ms/query) — hit / miss 路径分别
- Cache utilization — entry ever-served 比例

---

## 7. 关键基础设施修复历史

| commit | 严重度 | 问题 | 修复 |
|--------|------|------|------|
| `223738a` 之前 | C1 | A6 pop-prior 退化成 fixed-0.85 | 加 `_warmup_calibrate_for_pop_prior()` |
| `223738a` 之前 | I1 | checkpoint 误用 | 启动时清空 `<config>_per_query.jsonl` |
| `223738a` 之前 | I4 | OpenAI `seed=` 缺失 | `LLMConfig.seed=42` → API `seed=` 参数 |
| `746e0e6` | Critical | SkylineRetriever shape-mismatch bug | `_entity_match` / `_geo_match` 加 shape 防御 |
| Phase 2 期间 | Bug | `AttrHCStaticRunner` 缺 `grounding_threshold` | 加默认参数 0.50 |
| Phase 2 期间 | Bug | `set -e` 让单 P7 失败 abort 整个 sequencer | 移除 `set -e` |
| Phase 2 期间 | Bug | xlsx builder `_cfg` 误把 A6-fixed-0.85 分到 `attrhc_adaptive` | 改用 `A6_ADAPTIVE` 集合显式 dispatch |
| Phase 2 期间 | Bug | exp_crag_ablations.py P9 块局部 import 遮蔽 module-level `QAExample` | 删除局部 import |

**回归测试：** [tests/test_geo_shape_mismatch.py](../tests/test_geo_shape_mismatch.py)（6/6 通过）

---

## 8. 输出文件清单

| 类型 | 路径 | 数量 |
|------|------|------|
| 单次 run summary | `results/exp_crag_ablation_<A/P><id>-<variant>/summary.json` | 58 个（**A5/A8/EXP-N 系列未在本地**）|
| 单次 run per-query | `results/exp_crag_ablation_<...>/<config>_per_query.jsonl` | 58 个 |
| 单次 run log | `logs/exp_crag_ablation_<...>.log` | 58 个 |
| 汇总 xlsx | `reports/exp_crag_ablations_summary.xlsx` | 15 sheets, 58 runs |
| 汇总 markdown | `reports/ablations_summary.md` | 507 行 |
| v6 main xlsx | `reports/exp_crag_goldwarmup_v6_summary.xlsx` | 7 systems |
| 进度跟踪 | `docs/experiments/2026-06-06-ablation-progress.md` | 1148 行 |
| **本索引文件** | `docs/experiments/2026-06-09-ablation-index.md` | — |
| 入口脚本 | `experiments/exp_crag_ablations.py` | — |
| Phase 1 调度器 | `logs/run_all_ablations.sh` | — |
| Phase 2 调度器 | `logs/run_phase2_ablations.sh` | — |
| 状态检查 | `logs/ablation_status.py` | — |
| xlsx 构建 | `reports/build_ablations_xlsx.py` | — |
| v6 builder | `reports/build_v6_xlsx.py` | — |
| 回归测试 | `tests/test_geo_shape_mismatch.py` | 6 个测试 |

---

## 9. 复现方式

### 9.1 批量复跑

```bash
# 顺序跑 Phase 1 全部 20 个变体（auto-skip 已完成）
bash logs/run_all_ablations.sh

# 顺序跑 Phase 2 全部 24 个变体
bash logs/run_phase2_ablations.sh

# 检查进度
python logs/ablation_status.py

# 重新生成 xlsx
python reports/build_ablations_xlsx.py
```

### 9.2 单个 ablation 例子

```bash
# A1 no-omega
python -m experiments.exp_crag_ablations \
    --ablation A1 --variant no-omega \
    --out results/exp_crag_ablation_A1-no-omega \
    --seed 42

# P5 grounding=0.7
python -m experiments.exp_crag_ablations \
    --ablation P5 --variant 0.70 \
    --out results/exp_crag_ablation_P5-0.70 \
    --seed 42

# EXP-N6 AEJ weight grid
python -m experiments.exp_aej_weight_grid \
    --w_ent 0.3,0.4,0.45,0.5,0.6 \
    --w_kw 0.2,0.25,0.3,0.35,0.4

# EXP-N4 dropout latency
python -m experiments.exp_dropout_latency
```

### 9.3 论文 reproduce 命令（写在 experiment.tex:228-236）

```bash
python -m experiments.exp_crag_main \
    --systems dense_rag gptcache vcache attrhc \
    --seeds 42 \
    --benchmark crag_balanced
# JSONL results appended to cache/results/results.jsonl
```

---

## 10. 论文章节映射

| 论文位置 | 内容 | 引用本文件 § |
|---------|------|-------------|
| §IV.A Metrics | FPR_AEJ vs FPR_EM 拆分 | §4.1 (W7) |
| §IV.B Main Results | 7 systems (3 non-cache + 4 cache) | §3.2 (EXP-N2) + §4.6 (W5) |
| §IV.D.1 Ablation | A1-A9 | §1 |
| §IV.D.2 Sensitivity | P1-P9 | §2 |
| §IV.D.3 Multi-Embedder | EXP-N1 | §3.1 |
| §IV.D.4 Latency | EXP-N4 + EXP-N-Scale | §3.4 + §4.2 |
| §IV.D.5 Stability | EXP-N3 | §3.3 |
| §V Scope & Limitations | EXP-N-Scale + schema | §4.2, §4.4 |
| §V Related Work | Self-Query / Hybrid / Metadata / RAGCache | §4.6 + 旧 review M5 |

> **MS-MARCO 章节已删除**：本论文 v4 设计仅在 CRAG balanced 上评估；MS-MARCO repeat / balanced / v2 post-fix 全部移除（详见 §11 备注 7）。

---

## 11. 备注与已知问题

1. **A5/A8/EXP-N1-N4 源数据缺失** — ablation-progress.md §10.1/10.2/10.3/10.6/10.7/10.8 报告这些实验已完成，但 `AttrHC/results/` 本地未发现对应 result 目录。**论文引用前必须先在本地复跑一遍并落盘**。
2. **v6 main result dir 缺失** — ablation-progress.md 引用 `results/exp_crag_goldwarmup_v6/` 但目录未发现；v6 baseline 数字（0.2603 / 0.6890 / 0.6896）需要在本地复跑。
3. **A4 linear 实际是 top-40-ω pre-filter 子集上** — 不是全集，绝对值可能偏低；如需精确，新增 `score_mode="linear-full"` 跳过 pre-filter。
4. **A6 pop-prior 校准数据全为 self-match + cos<0.5 负例** — τ_pop=0.95 过于保守；校准集应排除 self-match + 加 paraphrase 配对。
5. **P9-400 反例** — 200 新 entries 与 balanced test set 分布错位；**设计含义：warmup 数据质量 > 数量**。
6. **5-seed sweep 缺** — 现仅 single-seed=42 报告；EXP-N3 跑完后填。
7. **MS-MARCO 实验已从 plan 移除** — 本论文 v4 设计仅在 CRAG balanced 上评估；如未来需要跨数据集泛化评估，应重启一个独立的 MS-MARCO balanced split 设计与跑批（涉及新 warmup 数据生成、balanced split 设计、AEJ 漂移评估等完整工作流，估时 ~6 h）。
8. **EXP-N-AEJ-Shift 已删除** — 原 §4.4 AEJ 校准漂移实验依赖 MS-MARCO balanced split 对照，删除 MS-MARCO 后失去对照数据集，实验取消；如需 drift 评估应改用 §V.2 (CRAG 域内 split 漂移) 或新增数据集后重启。

---

## 12. 变更日志

| 日期 | 修改 |
|------|------|
| 2026-06-09 (rev 1) | 初始版本。整合 ablation-progress.md 全部 14 类 (A1-A4/A8/A9/A11 + P1/P2/P4-P7/P10) + EXP-N1-N10 + review_0609 新增 7 类 (W1-W7) + 4 个新属性感知 baseline + MS-MARCO balanced + v6 main。共 37 类实验索引。 |
| 2026-06-09 (rev 2) | **精简与重编号**：①删除 A5 (TypedSubmodular Phase 2 Greedy Coverage)、A6 (DocumentSkylineCache FPS)、P8 (richness floor sweep) —— 3 个实验基于 v3 旧设计，与 v4 不匹配；②删除 §5 MS-MARCO 全部小节（repeat / balanced / v2 post-fix）+ 删除 §4.4 EXP-N-AEJ-Shift（依赖 MS-MARCO）；③A 系列重编号 11→9 类（A7-A11 → A5-A9），P 系列重编号 10→9 类（P9-P10 → P8-P9）；④全部 ablation 的"目标"描述从模糊版改为"测 X / 预期 Y / 论文可声明 Z"三段式具体化。共 32 类实验索引。 |
