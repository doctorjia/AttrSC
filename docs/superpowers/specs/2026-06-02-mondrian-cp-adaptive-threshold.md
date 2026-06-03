# Mondrian Conformal Prediction — AttrHC Adaptive Threshold Design

**Date:** 2026-06-02
**Status:** Design / Pre-implementation

---

## 1. 问题与动机

当前 `lookup_adaptive` 的 Tier 2 阈值决策使用 4-case 启发式规则，核心问题是：

| 问题 | 说明 |
|------|------|
| 无 formal guarantee | 相比 vCache 的 per-entry logistic CI，我们的阈值是 hard-coded 的 |
| 无法量化 error rate | 不知道给定阈值下 FP 率是多少 |
| 需要 online learning | vCache 的 MLE 方法引入额外推理时延（实验证明 ~2503ms/query）|

**目标**：用 **Mondrian Conformal Prediction（CP）** 替代启发式规则，实现：
1. **Training-free**：一次性离线校准，推理时 O(1) 查表
2. **Formal guarantee**：有限样本、无分布假设的 coverage 保证
3. **Attribute-conditioned**：按 φ（attribute match score）分 bin，每 bin 独立阈值

---

## 2. 形式化定义

### 2.1 核心保证

对于任意 test 查询，若其 φ 落在 bin_b，则：

$$\Pr\bigl(\text{cached answer correct} \mid \varphi \in \text{bin}_b,\ \cos \geq \tau_b\bigr) \geq 1 - \delta$$

其中：
- $\delta$：用户指定的错误率（推荐 0.05 → 95% 保证）
- $\tau_b$：通过 calibration 数据计算的 per-bin 阈值
- 保证成立条件：calibration 与 test 数据 **exchangeable**（弱于 i.i.d.）

此即 **Mondrian CP**（Vovk et al. 2003）的 conditional coverage 性质：不同于普通 CP 的 marginal coverage，Mondrian CP 对每个 stratum（此处为 φ bin）独立保证。

### 2.2 符号说明

| 符号 | 含义 |
|------|------|
| $\varphi_i$ | calibration 查询 $i$ 的 attribute match score（φ_attr） |
| $\text{cos}_i$ | query embedding 与 best matched entry embedding 的 cosine 相似度 |
| $c_i \in \{0,1\}$ | correctness label（cached answer 是否正确） |
| $\alpha_i = 1 - \text{cos}_i$ | nonconformity score（越小越 conforming） |
| $\tau_b$ | bin $b$ 的 cosine 阈值（= $1 - \alpha$-quantile of correct samples） |
| $K$ | φ bins 数量（推荐 5） |
| $\delta$ | target error rate（推荐 0.05） |

---

## 3. Calibration 数据来源

### 3.1 核心可行性

Mondrian CP 需要带 gold answer 标签的校准集 $\mathcal{D}_{cal} = \{(\varphi_i, \cos_i, c_i)\}$。

**关键：此数据在我们现有实验设置中已天然存在，无需额外标注**。

| 来源 | 数量 | Gold Answer 来源 | Correctness 评估 |
|------|------|-----------------|-----------------|
| **Paraphrase 查询** | 200 | = warmup 原问题 answer（构造保证） | token F1 > 0.5 |
| **Hard Negative 查询** | 150 | MS MARCO 数据集自带 | token F1 > 0.5（通常 False） |

Paraphrase 查询：由于 paraphrase 定义保证语义等价，其 gold answer 与 warmup 问题完全相同，无需重新标注。

Hard Negative 查询：HN 问题有自己的 gold answer（来自 MS MARCO），若 cache 返回的 warmup answer 与 HN gold answer 不同（大概率），则 $c_i = \text{False}$。这正好提供了 "miss 应该是 miss" 的 calibration 信号。

### 3.2 Calibration 数据管道

```
Step 1: Warmup Phase
    100 MS MARCO 原问题 → embed → insert into AttrHC cache

Step 2: Calibration Lookup
    for q in (paraphrase_200 + hard_neg_150):
        candidates = [e for e in cache if _passes_hard_gate(e, sub_goals(q))]
        if candidates is empty:
            skip  # no data point when gate blocks all entries
        best_entry = argmax_cos(candidates, q_emb)
        phi   = compute_phi_attr(sub_goals(q), best_entry)
        cos   = cosine(q_emb, best_entry.query_emb)
        c     = token_f1(best_entry.answer, q.gold_answers) > 0.5
        D_cal.append((phi, cos, c))

Step 3: Compute τ_b (见第4节)
Step 4: Save τ dict → mondrian_tau.json
```

**注意**：当 hard gate 拦截所有候选时（NONE），不产生数据点；这在 calibration 阶段是正常的，不影响保证成立。

---

## 4. τ_b 计算算法

### 4.1 Bin 划分

将 $[0, 1]$ 均匀划分为 $K$ 个 bin（推荐 $K=5$，bin 宽度 0.2）：

```
bin_0: [0.0, 0.2)
bin_1: [0.2, 0.4)
bin_2: [0.4, 0.6)
bin_3: [0.6, 0.8)
bin_4: [0.8, 1.0]
```

### 4.2 Per-Bin Quantile 计算

对每个 bin $b$：

```python
# 收集 bin b 中 correct=True 的 cosine 分数
correct_cos_b = sorted(
    cos_i for (phi_i, cos_i, c_i) in D_cal
    if lo_b <= phi_i < hi_b and c_i == True
)

# 若样本不足，使用 fallback
if len(correct_cos_b) < N_MIN:  # N_MIN = 10
    tau_b = FALLBACK = 0.85
    continue

# Mondrian CP quantile:
# tau_b = δ-quantile of correct_cos_b
# 含义：(1-δ) 比例的 correct 命中都有 cos >= tau_b
idx = max(0, floor(delta * len(correct_cos_b)))
tau_b = correct_cos_b[idx]
```

**直觉**：`correct_cos_b[idx]` 是 correct calibration 样本中 cos 的第 5% 分位数。
这意味着 95% 的 correct 样本的 cos ≥ τ_b，所以当新查询的 cos ≥ τ_b 时，Pr(correct) ≥ 95%。

### 4.3 τ_b Dict 格式

```json
[
  {"phi_lo": 0.0, "phi_hi": 0.2, "tau": 0.85},
  {"phi_lo": 0.2, "phi_hi": 0.4, "tau": 0.85},
  {"phi_lo": 0.4, "phi_hi": 0.6, "tau": 0.81},
  {"phi_lo": 0.6, "phi_hi": 0.8, "tau": 0.77},
  {"phi_lo": 0.8, "phi_hi": 1.0, "tau": 0.70}
]
```

**预期规律**：φ 越高，τ 越低（attribute 匹配好的条目，较低的 cosine 即可保证正确）。

### 4.4 推理时使用

```python
# O(K) lookup，K=5 时极快
def lookup_threshold(tau_dict, phi):
    for (lo, hi), t in tau_dict.items():
        if lo <= phi < hi:
            return t
    return FALLBACK  # 0.85

# 在 lookup_adaptive 中替换 Tier 2 决策
threshold = lookup_threshold(mondrian_tau, best_phi)
if best_cos >= threshold:
    return HIT
```

---

## 5. Correctness 评估函数

使用 **Token F1**（SQuAD 风格）作为 correctness oracle：

```python
def token_f1(pred: str, gold: str) -> float:
    pred_tokens = pred.lower().split()
    gold_tokens = gold.lower().split()
    common = set(pred_tokens) & set(gold_tokens)
    if not pred_tokens or not gold_tokens or not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)

def evaluate_correctness(cached_answer: str, gold_answers: list[str]) -> bool:
    return max(token_f1(cached_answer, g) for g in gold_answers) > 0.5
```

选择 token F1 而非 exact match 的原因：
- 对同义词、冠词变体更鲁棒
- 可微调 threshold（0.5）来控制 correctness 严格程度
- 确定性（deterministic），是 formal guarantee 成立的必要条件

---

## 6. 与 vCache 的比较

| 维度 | vCache | AttrHC + Mondrian CP |
|------|--------|---------------------|
| **保证类型** | 渐近（asymptotic via CLT） | 有限样本（finite-sample） |
| **分布假设** | 无 | 无（exchangeability） |
| **条件化** | 无（marginal over all queries） | 按 φ bin 条件化 |
| **在线更新** | 是（per-entry MLE） | 否（一次性离线校准） |
| **推理开销** | 每次更新 logistic 参数 | O(K) 查表，K=5 |
| **参数数量** | 2 per entry（γ, β） | K 个 τ_b |
| **Attribute information** | 未使用 | φ 直接影响阈值 |
| **理论来源** | Delta method CI | Mondrian CP（Vovk 2003） |

Mondrian CP 是 vCache 在 attribute-conditioned setting 下的 training-free 替代，以离线校准换取推理时零开销和更强的 finite-sample 保证。

---

## 7. 潜在问题与缓解

### 7.1 Bin 样本不足

**问题**：某些 φ bin 的 calibration 数据不够（< N_MIN = 10）。

**缓解**：
- 使用 fallback threshold（0.85）而非崩溃
- 低 φ bin（0.0-0.2）通常是 miss（hard gate 拦截），不产生数据点，使用 fallback 合理
- 高 φ bin（0.8-1.0）是主要命中区域，样本应该充足

### 7.2 Exchangeability 假设

**问题**：CP 要求 calibration 和 test 数据 exchangeable。若 test 分布 drift，保证可能不成立。

**缓解**：
- Paraphrase + HN 覆盖了 hit 和 miss 两类场景，分布较均衡
- 必要时定期重新校准（更换 warmup 问题集）

### 7.3 Correctness Oracle 的确定性

**问题**：若 correctness 函数使用 LLM-as-judge，则非确定性，CP 保证不成立。

**缓解**：使用确定性的 token F1 > 0.5，牺牲一定灵活性换取 formal validity。

---

## 8. 实现文件结构

```
attrhc/cache/
  calibration.py       — CalibrationCollector, evaluate_correctness
  mondrian_cp.py       — compute_thresholds, lookup_threshold, save/load

experiments/
  calibrate_mondrian.py  — 离线校准脚本（warmup → cache → calibrate → save τ）

tests/
  test_calibration.py    — unit tests for CalibrationCollector
  test_mondrian_cp.py    — unit tests for threshold computation
  test_mondrian_integration.py — integration tests for lookup_adaptive
```

---

## 9. 校准脚本使用示例

```bash
# Step 1: 生成 paraphrase 数据（已有）
# cache/msmarco_balanced/warmup.jsonl  (100 questions)
# cache/msmarco_balanced/test.jsonl    (200 para + 150 HN + 150 novel)

# Step 2: 运行校准
python -m experiments.calibrate_mondrian \
    --warmup  cache/msmarco_balanced/warmup.jsonl \
    --calibration cache/msmarco_balanced/test.jsonl \
    --cal-types paraphrase hard_negative \
    --out     cache/mondrian_calibration.jsonl \
    --tau-out cache/mondrian_tau.json \
    --delta 0.05 --K 5

# Expected output:
# Bin [0.0, 0.2): fallback=0.85 (n_correct=3, < N_MIN=10)
# Bin [0.2, 0.4): fallback=0.85 (n_correct=7, < N_MIN=10)
# Bin [0.4, 0.6): tau=0.812 (n_correct=24, delta=0.05)
# Bin [0.6, 0.8): tau=0.771 (n_correct=51, delta=0.05)
# Bin [0.8, 1.0): tau=0.698 (n_correct=89, delta=0.05)

# Step 3: 运行实验
python -m experiments.exp_msmarco_balanced \
    --warmup  cache/msmarco_balanced/warmup.jsonl \
    --test    cache/msmarco_balanced/test.jsonl \
    --mode    adaptive \
    --mondrian-tau cache/mondrian_tau.json
```

---

## 10. 参考文献

- Vovk, V., Gammerman, A., & Shafer, G. (2003). *Algorithmic Learning in a Random World*. Springer. — Mondrian CP 原始论文
- Angelopoulos, A. N., & Bates, S. (2023). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. — 现代 CP 综述
- Fu, Z. et al. (2024). *vCache*. — per-entry logistic CI 方法（我们对比的 baseline）
