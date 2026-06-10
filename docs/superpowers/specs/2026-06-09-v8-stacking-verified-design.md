# AttrHC v8 — Per-Signal Stacking Verified Learner

> **Status:** Design (waiting for user approval)  
> **Author:** Claude (brainstorm with user)  
> **Date:** 2026-06-09  
> **Supersedes:** v4-revised §2.2 Strategy B (`PerEntryOnlineLearner`)

---

## 1. Motivation

当前 `PerEntryOnlineLearner` 用一个 3-特征 logistic（ω, φ_attr, φ_pres）+ 渐近正态 CI + **硬阈值**。我们做了两组诊断后发现 4 个根本问题：

1. **参数欠定**：n≈10 per entry 时估 3 个参数（γ₁,γ₂,β），加 vCache 风格的 var_t 是 4 阶量，但样本是 9:2 极不平衡 → MLE 不可识别。
2. **硬阈值没安全网**：vCache 用 `random() <= tau` 概率化动作，τ 错了只是多调几次 LLM；我们的硬阈值错了会让 EHR 跳变（v7 main 两次跑 entries_fitted 27→32 就有 63 个 paraphrase 翻 HIT→NONE）。
3. **渐近正态 CI 在 n<20 时崩**：vCache 用 Fisher info + 硬编码 `variance_map[6..48]` 兜底，我们用 `1.96/(γ₁·√n)`。
4. **attribute 信息欠拟合**：cosine 单独已经是强信号，把 φ_attr/φ_pres 塞进同一个 logistic 等于强迫它们一起解释 variance，而不是各自独立贡献。

vCache verified 的算法结构（1-feature + Bayesian CI + 概率化 EXPLORE/EXPLOIT）在小样本下稳定，靠的不是拟合，而是 (n=6 安全网) + (硬编码 variance_map) + (随机化决策) + (保守默认 EXPLORE) 这四件套的组合。我们的目标：**保留这四件套，把 attribute/subgoal 信息用 per-signal stacking 的方式拼进来**。

---

## 2. Design

### 2.1 模型形式

对每个 cache entry 维护 **3 个独立的 1-特征 vCache verified learner**，每个对应一个信号：

```
learner_cos:  P(correct | ω)         = σ(γ_cos · ω + β_cos)
learner_attr: P(correct | φ_attr)    = σ(γ_attr · φ_attr + β_attr)
learner_pres: P(correct | φ_pres)    = σ(γ_pres · φ_pres + β_pres)
```

每个 learner 内部存：
- `observations: list[(signal_value: float, label: int)]`
- `t_hat: float` — MLE 的决策阈值（logistic 拐点）
- `gamma: float` — 斜率（必须 > 0）
- `var_t: float` — t_hat 的方差（Fisher info 推导，奇异时查 variance_map）

**Combination rule（noisy-OR）：**

```
P_correct_combined(s) = 1 - Π_k (1 - σ(γ_k · s_k + β_k))    k ∈ {cos, attr, pres}
```

如果任意一个信号说"这条 query 可能是错的"，组合概率就反映这种怀疑。

**Decision rule（保持 vCache 概率化语义）：**

```
tau_combined = 1 - P_correct_combined                  # "需要 EXPLORE 的概率"
u = random.uniform(0, 1)
if u <= tau_combined:
    action = EXPLORE   # 调用 AEJ 验证
else:
    action = EXPLOIT   # 直接返回缓存答案
```

**冷启动：**

```
if any(learner_k.n_observations < 6 for k in {cos, attr, pres}):
    action = EXPLORE  # 任何 learner 没数据,强制 AEJ 验证
```

这等价于 vCache 的 `len(similarities) < 6 → EXPLORE`，但我们对 3 个 learner 分别检查——只要有一个还没 fit 到 n=6，就保守走 EXPLORE。

**EXPLORE 动作语义：**

| 阶段 | 动作 |
|---|---|
| EXPLORE | 调用 AEJ verifier（zero-LLM） |
| AEJ 接受 | 返回缓存答案，把 `(features, True)` 加入 entry observations |
| AEJ 拒绝 | 走 RAG → LLM 生成答案，把 `(features, False)` 加入 entry observations |

注意：**EXPLORE 不一定意味着 LLM 调用**——AEJ 先把关，绝大多数 EXPLORE 会被 AEJ 接受。这与 vCache 的"EXPLORE = 调 LLM"语义不同，因为我们用 AEJ 替代了 LLM-as-judge。

### 2.2 数据流

```
Query q with features (ω, φ_attr, φ_pres):
    │
    ▼
PerEntryOnlineLearner_v8.decide(entry, ω, φ_attr, φ_pres)
    │
    ├─► learner_cos.update_or_predict(ω, label=None)
    │     → τ_cos
    ├─► learner_attr.update_or_predict(φ_attr, label=None)
    │     → τ_attr
    ├─► learner_pres.update_or_predict(φ_pres, label=None)
    │     → τ_pres
    │
    ▼
P_correct = 1 - (1-σ(γ_cos·ω+β_cos)) · (1-σ(γ_attr·φ_attr+β_attr)) · (1-σ(γ_pres·φ_pres+β_pres))
tau = 1 - P_correct
    │
    ▼
u = random(); u <= tau → EXPLORE else EXPLOIT
    │
    ├─► EXPLORE: AEJ verify → if accept: HIT; if reject: RAG+LLM
    └─► EXPLOIT: HIT directly
    │
    ▼
After outcome known: entry.learner_cos.update(ω, AEJ_label)
                    entry.learner_attr.update(φ_attr, AEJ_label)
                    entry.learner_pres.update(φ_pres, AEJ_label)
                    (all three get the same label from the same query)
```

### 2.3 vCache 算法复刻清单（直接照搬）

| vCache 部件 | 文件位置 | 我们的实现 |
|---|---|---|
| `_Algorithm._estimate_parameters` (line 542-589) | 1-feature MLE via `LogisticRegression(penalty=None, fit_intercept=False, max_iter=1000)` + `sm.add_constant` | `_SignalLearner._fit()` 复用相同代码 |
| `_Algorithm.variance_map[6..48]` (line 430-474) | 硬编码方差表 | `_SIGNAL_VARIANCE_MAP = {...}` 共享同一份表 |
| `_Algorithm._get_var_t` (line 591-634) | delta method，完美可分时 fallback 到 variance_map | `_SignalLearner._get_var_t()` 复制 |
| `_Algorithm._get_tau` (line 636-661) | 50-pt ε 网格 + `min(taus)` | `_SignalLearner._get_tau()` 复制 |
| `_Algorithm.select_action` (line 493-540) | `random() <= tau → EXPLORE` | `PerEntryOnlineLearner_v8.decide()` 调用 |

**AEJ 替代 LLM-as-judge 的差异点：**
- vCache 每次 `add_observation_to_metadata` 都需要外部传入 `is_correct` 标签（LLM 评的）
- 我们在 lookup 后立即用 AEJ 评一次，把 label 写入 3 个 learner 的 observations
- AEJ 是 zero-LLM，spaCy + rapidfuzz 本地算（延迟 < 50ms）

### 2.4 关键不变量（必须保持）

1. **n < 6 永远 EXPLORE**：任何 learner 没数据时，整个 entry 走 AEJ 验证路径。这是 vCache 的安全网，不能动。
2. **方差兜底表共享**：3 个 learner 用同一份 `variance_map[6..48]`，假设信号 scale [0,1] 的方差结构与 cosine 类似。这一假设需要后续实验验证；如果 φ_attr/φ_pres 的方差结构差异大，需要为它们各搞一份表。
3. **γ_k 必须 > 0**：否则决策边界定义不出来（vCache 也是这样）。如果 fit 后 γ ≤ 0，把这个 learner 视为未 fit。
4. **决定随机化**：`random.uniform(0, 1) <= tau`，不是 `tau > 0.5`。这保证即使 τ 算错了也只是降级到多调 AEJ，而不是直接判错。
5. **entry 淘汰时 observations 跟随淘汰**：保留 v4 引入的 `entry.learner_observations` 模式（obs 存在 entry 上，learner 只是 estimator）。

### 2.5 Fallback 层级

```
Level 0: per-entry, all 3 learners fitted (n ≥ 6 each)
         → use noisy-OR of 3 signals

Level 1: per-entry, some learners fitted (≥1 with n ≥ 6)
         → use only fitted learners; unfitted contribute τ_k = 1 (always EXPLORE)

Level 2: entry has no data, but population model fitted
         → use population-level model (single 3-feature logistic on all data)

Level 3: no population model yet (n_total < 20)
         → always EXPLORE (hard fallback)
```

vCache 没有 population level（每个 embedding 独立学）。我们保留 population level 是为了冷启动友好——200 个 warmup entry 共 1783 个 observations 完全够 fit 一个 population model。

### 2.6 与 AEJ 的接口

AEJ 当前是 `_evaluate_answer(cached_answer, retrieved_docs, sub_goals) → (correct, grounding_score)`。在 v8 learner 里：

```python
def decide_and_observe(entry, query_features, cached_answer, retrieved_docs, sub_goals):
    """Decide EXPLORE/EXPLOIT, then if EXPLORE, run AEJ and update all 3 learners."""
    cos, phi_attr, phi_pres = query_features
    
    # Decide
    if should_explore(entry, cos, phi_attr, phi_pres):
        # EXPLORE: run AEJ verification
        correct, _ = aej.verify(cached_answer, retrieved_docs, sub_goals)
        label = int(correct)
        # Update all 3 learners with same label
        entry.learner_cos.update(cos, label)
        entry.learner_attr.update(phi_attr, label)
        entry.learner_pres.update(phi_pres, label)
        return EXPLORE, label
    else:
        # EXPLOIT: trust cache, return answer
        # No label yet — defer update to later (when AEJ runs in background)
        return EXPLOIT, None
```

**延迟 EXPLOIT 标签更新**：EXPLOIT 路径不调 AEJ，所以暂时没标签。两个选项：

A. **后台异步 AEJ**：每次 EXPLOIT 后异步调一次 AEJ 验证真实答案（延迟 < 50ms，可后台批处理）。
B. **不做 EXPLOIT 的标签更新**：只从 EXPLORE 路径获取标签。这样 learner 永远只有 EXPLORE 时的数据，分布偏。

**推荐 A**：explore 路径已经会触发 AEJ，exploit 路径在 background 异步触发 AEJ 一次（不阻塞 lookup 返回）。AEJ 本身是 zero-LLM，延迟可接受。

### 2.7 训练标签来源

| 信号 | 标签来源 | 频率 |
|---|---|---|
| EXPLORE → AEJ 接受 | `correct=True` | 每次 EXPLORE 都更新 |
| EXPLORE → AEJ 拒绝 | `correct=False` | 每次 EXPLORE 都更新 |
| EXPLORE → AEJ 拒绝 → RAG | `correct=False` | 每次 EXPLORE 都更新 |
| EXPLOIT → 后台 AEJ | 异步更新 | 每次 EXPLOIT 都更新 |
| Warmup 阶段 | 离线 AEJ（用 gold answer 作 query answer） | 注入时一次性 |

warmup 阶段的标签生成：用 `_inject_warmup_attrhc` 注入 entry 后，立即用 AEJ 评估 `(gold_answer, retrieved_docs, sub_goals)`，把标签写入 3 个 learner 的 observations。

---

## 3. 接口设计

### 3.1 新的 CacheEntry 字段

```python
@dataclass
class CacheEntry:
    # ... 现有字段 ...
    
    # Per-signal learner state (replaces single learner_observations)
    learner_cos:  _SignalLearner  # 1-feature model on ω
    learner_attr: _SignalLearner  # 1-feature model on φ_attr
    learner_pres: _SignalLearner  # 1-feature model on φ_pres
```

### 3.2 新的 `_SignalLearner` 类

```python
class _SignalLearner:
    """1-feature vCache verified learner, per signal."""
    def __init__(self, signal_name: str):
        self.signal_name = signal_name
        self.observations: list[tuple[float, int]] = []  # (signal_value, label)
        self.t_hat: float | None = None
        self.gamma: float | None = None
        self.beta: float | None = None
        self.var_t: float | None = None
        self.pending: int = 0  # refit counter
    
    def update(self, signal_value: float, label: int) -> None:
        """Append observation, refit if n >= 6 and pending >= 3."""
        self.observations.append((round(signal_value, 3), int(label)))
        self.pending += 1
        if len(self.observations) >= 6 and self.pending >= 3:
            self._refit()
            self.pending = 0
    
    def predict_p_correct(self, signal_value: float) -> float:
        """Return P(correct | signal_value) from current fit. 0.5 if not fitted."""
        if self.gamma is None or self.beta is None:
            return 0.5  # uninformative prior
        z = self.gamma * signal_value + self.beta
        return float(expit(z))
    
    def predict_tau(self, signal_value: float, delta: float = 0.05) -> float:
        """Return vCache-style tau: P(EXPLORE) at this signal value. 1.0 if not fitted."""
        if self.t_hat is None or self.gamma is None or self.var_t is None:
            return 1.0  # conservative: always EXPLORE
        # Reuse vCache's _get_tau + _get_t_primes + _likelihood
        return _vcache_get_tau(var_t=self.var_t, s=signal_value,
                               t_hat=self.t_hat, gamma=self.gamma, delta=delta)
    
    def _refit(self) -> None:
        """Fit 1-feature logistic + delta-method var_t."""
        similarities = np.array([s for s, _ in self.observations])
        labels = np.array([y for _, y in self.observations])
        # copy vCache's _estimate_parameters verbatim
        similarities = sm.add_constant(similarities)
        try:
            lr = LogisticRegression(penalty=None, solver='lbfgs',
                                    fit_intercept=False, tol=1e-8, max_iter=1000)
            lr.fit(similarities, labels)
            beta, gamma = lr.coef_[0]
            gamma = max(gamma, 1e-6)
            t_hat = float(np.clip(-beta / gamma, 0.0, 1.0))
            
            # delta-method var_t, with hardcoded variance_map fallback
            var_t = self._get_var_t(similarities, labels, gamma, beta, t_hat)
            
            self.beta, self.gamma = float(beta), float(gamma)
            self.t_hat = round(t_hat, 3)
            self.var_t = var_t
        except Exception:
            # fit failed, keep prior
            pass
    
    def _get_var_t(self, X, labels, gamma, beta, t_hat) -> float:
        # copy vCache _get_var_t verbatim
        similarities_col = X[:, 1] if X.shape[1] > 1 else X[:, 0]
        perfect_sep = (np.min(similarities_col[labels == 1]) >
                       np.max(similarities_col[labels == 0]))
        if perfect_sep:
            n = len(X)
            if n in _VARIANCE_MAP:
                return _VARIANCE_MAP[n]
            return _VARIANCE_MAP[max(_VARIANCE_MAP.keys())]
        # delta method
        p = expit(X @ np.array([beta, gamma]))
        W = p * (1 - p)
        H = X.T @ (W[:, None] * X)
        cov_beta = np.linalg.inv(H)
        grad = np.array([-1.0 / gamma, beta / (gamma ** 2)])
        var_t_hat = float(grad @ cov_beta @ grad)
        return max(0.0, var_t_hat)
```

### 3.3 新的 `PerEntryOnlineLearner_v8` 类

```python
class PerEntryOnlineLearner_v8:
    """Per-entry stacking vCache verified learner with 3 signals."""
    
    def __init__(self, delta: float = 0.05):
        self.delta = delta
        self._pop_models: dict[str, _SignalLearner] = {
            'cos': _SignalLearner('cos'),
            'attr': _SignalLearner('attr'),
            'pres': _SignalLearner('pres'),
        }
    
    def warmup_update(self, entry, features: Features, correct: bool) -> None:
        """Append observation to all 3 of entry's signal learners."""
        cos, attr, pres = features
        entry.learner_cos.observations.append((round(cos, 3), int(correct)))
        entry.learner_attr.observations.append((round(attr, 3), int(correct)))
        entry.learner_pres.observations.append((round(pres, 3), int(correct)))
    
    def fit_all_after_warmup(self, cache) -> None:
        """Refit per-entry signal learners + population models."""
        for entry in cache.entries.values():
            for learner in [entry.learner_cos, entry.learner_attr, entry.learner_pres]:
                if len(learner.observations) >= 6:
                    learner._refit()
        # population models
        for signal_name in ['cos', 'attr', 'pres']:
            all_obs = []
            for entry in cache.entries.values():
                learner = getattr(entry, f'learner_{signal_name}')
                all_obs.extend(learner.observations)
            self._pop_models[signal_name]._refit_from(all_obs)
    
    def decide(self, entry, features: Features) -> tuple[str, float]:
        """Return (action, P_correct_combined)."""
        cos, attr, pres = features
        p_corrects = []
        for signal_name, signal_value in [('cos', cos), ('attr', attr), ('pres', pres)]:
            learner = getattr(entry, f'learner_{signal_name}')
            # cold start: any learner with n < 6 → always EXPLORE
            if len(learner.observations) < 6:
                return ('EXPLORE', 0.0)
            p_corrects.append(learner.predict_p_correct(signal_value))
        # noisy-OR
        p_correct = 1.0
        for p in p_corrects:
            p_correct *= (1.0 - p)
        p_correct = 1.0 - p_correct
        tau = 1.0 - p_correct
        u = random.random()
        return ('EXPLORE' if u <= tau else 'EXPLOIT', p_correct)
```

---

## 4. 改动范围（文件级）

### 4.1 改 / 新增文件

| 文件 | 改动 |
|---|---|
| `attrhc/cache/online_learner_v8.py` | **新建**：`_SignalLearner`、`PerEntryOnlineLearner_v8`、`_VARIANCE_MAP` 复刻 vCache 的 |
| `attrhc/cache/entry.py` | **改**：`learner_observations` 拆成 `learner_cos/attr/pres` 三个 `_SignalLearner` 实例 |
| `attrhc/cache/attrhc.py` | **改**：`lookup_tier2_adaptive` 用 v8 learner 替换旧的硬阈值 learner；EXPLORE 路径调 AEJ |
| `attrhc/cache/aej.py` | **小改**：暴露 async 接口用于 EXPLOIT 后台验证 |
| `attrhc/cache/warmup_calibrator.py` | **改**：warmup 阶段用 v8 接口 |
| `tests/test_v8_stacking.py` | **新建**：测试 _SignalLearner 拟合、noisy-OR 组合、冷启动 |
| `tests/test_v8_decide.py` | **新建**：测试 decide() 的 EXPLORE/EXPLOIT 概率分布 |
| `experiments/exp_v7_main.py` | **改**：新增 `attrhc_adaptive_v8` 系统，跑 v8 vs 当前 v4 adaptive |
| `experiments/exp_msmarco_balanced.py` | **改**：HIT 路径走 v8 learner；EXPLORE → AEJ 路径 |

### 4.2 删除（保留向后兼容）

- `PerEntryOnlineLearner`（v4）：保留 import 路径但 deprecate，新代码走 v8
- `_fit_logistic_2d`, `_effective_threshold`：内联到 `_SignalLearner._refit`，删

### 4.3 不动的文件

- `attrhc/decompose/*`：sub-goal 提取不变
- `attrhc/cache/skyline/*`：3-D phi 计算不变（φ_attr/φ_pres 还是从这里来）
- `attrhc/retrieval/*`：不变
- `attrhc/verifier/aej.py`：AEJ 逻辑不变，只加 async wrapper

---

## 5. 验收标准

### 5.1 单元测试

- `_SignalLearner._refit` 在 n=6 时能拟合（不抛异常）
- `_SignalLearner._refit` 在 n=4 时返回 None（fallback 到 τ=1）
- `predict_p_correct` 在 t_hat=None 时返回 0.5
- `predict_tau` 在 t_hat=None 时返回 1.0
- `PerEntryOnlineLearner_v8.decide` 在任一 learner n<6 时永远返回 EXPLORE
- noisy-OR 组合：3 个 learner 都返回 p=1.0 → combined=1.0；1 个返回 p=0.5 → combined=0.875

### 5.2 集成测试

- v8 在 warmup 阶段正确写入 3 个 learner 的 observations
- v8 decide() 在 fitted entry 上的 EXPLORE 比例应该接近 `τ_combined` 的均值（±0.05）
- v8 EXPLORE 路径正确调 AEJ，AEJ 拒绝时 escalate 到 RAG

### 5.3 实验验收（v7 main）

- `attrhc_adaptive_v8` vs `attrhc_adaptive`：
  - **EHR** 应该 ≥ `attrhc_adaptive`（v4 adaptive = 0.1237 EHR target）
  - **AEJ 调用次数** 应该与"保守默认 EXPLORE"一致：低置信样本必走 AEJ，高置信样本走 EXPLOIT
  - **LLM 调用次数** 应该比 v4 adaptive **少**（因为 AEJ 先把关，多数 EXPLORE 在 AEJ 就接受了）
- 49 v7 hn FPs 中至少应有部分被 v8 的高 cos + 低 φ_attr 组合捕获（通过 noisy-OR 触发 EXPLORE → AEJ 拒绝 → RAG）

### 5.4 稳定性验收

- v8 跑两次，entries_fitted 数量应该比 v4 adaptive **方差更小**（因为 1-特征模型在小样本下更稳定）
- 单个 entry 的 t_hat 跨两次 run 应该一致（同数据 + 同 random_state）

---

## 6. 风险与回滚

### 6.1 风险

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| noisy-OR 的独立性假设不成立（φ_attr 和 φ_pres 高度相关） | 中 | noisy-OR 高估 P(correct) → 该 EXPLORE 时 EXPLOIT | 跑实验看 EXPLORE 比例是否符合预期；必要时换成 max 或 weighted average |
| variance_map 对 φ_attr/φ_pres 不准 | 中 | 小样本下 CI 宽度不对 | 第一次跑完整 v7 main，记录 φ_attr/φ_pres 的实际 var_t 分布；偏离 variance_map 时单独建表 |
| AEJ 误判率高 → 标签噪声 → 模型学错 | 中 | learner 学到错误 t_hat | AEJ 已经在 v4 用过，误判率应可接受；如果 EHR 没改善，先排查 AEJ |
| EXPLOIT 异步 AEJ 增加延迟 | 低 | lookup P99 增加 50ms | AEJ 本地计算，可在 background thread 跑 |

### 6.2 回滚

- v8 learner 是新文件 `online_learner_v8.py`，旧 `PerEntryOnlineLearner` 保留
- `attrhc_adaptive_v8` 是新系统名，旧 `attrhc_adaptive` 不动
- 切换通过 `--systems` 参数，无回滚代码改动
- v8 EHR 显著差于 v4 时，把 `--systems attrhc_adaptive_v8` 改成 `attrhc_adaptive` 即可

---

## 7. 与 v4-revised 的对照

| 维度 | v4-revised (`PerEntryOnlineLearner`) | v8 (本设计) |
|---|---|---|
| 模型 | 3-feature logistic + 硬阈值 | 3× 1-feature vCache + noisy-OR + 概率化 EXPLORE/EXPLOIT |
| 拟合参数 | 3 (γ₁, γ₂, β) per entry | 2 × 3 = 6 per entry (但每个 learner 都用 vCache variance_map) |
| 最小 n | 8 (双类各 ≥2) | 6 per signal (任何 signal < 6 → EXPLORE) |
| CI 来源 | 渐近正态 `1.96/(γ₁·√n)` | Fisher info + variance_map[6..48]（vCache 原版） |
| 决策规则 | 硬阈值 `omega ≥ τ` | `random() <= τ_combined → EXPLORE` |
| EXPLORE 含义 | 调 LLM | 调 AEJ；AEJ 拒绝才升级 LLM |
| 冷启动 | 回退 population model | 任一 learner n<6 → EXPLORE（更保守） |
| attribute 角色 | logistic 的输入特征 | 独立的 learner，与 cos/pres 通过 noisy-OR 组合 |

---

## 8. 实现顺序（建议）

1. **新建 `attrhc/cache/online_learner_v8.py`**：复刻 vCache `_Algorithm` + `_SignalLearner`，单测
2. **改 `attrhc/cache/entry.py`**：3 个 `_SignalLearner` 字段；migration code 兼容旧 `learner_observations`
3. **改 `attrhc/cache/attrhc.py`**：`lookup_tier2_adaptive` 接入 v8
4. **改 `experiments/exp_msmarco_balanced.py`**：HIT 路径走 v8 learner；EXPLORE → AEJ 路径
5. **改 `experiments/exp_v7_main.py`**：新增 `attrhc_adaptive_v8` 系统
6. **跑 v7 main** 验证：EHR vs v4 adaptive，AEJ 调用次数，EXPLORE 比例
7. **写 v8 results doc**

预计 ~ 4-6 个 task，写 plan 后 subagent 执行。

---

## 9. 已决策项（2026-06-09 用户拍板）

1. **EXPLOIT 后台 AEJ 验证**：✅ **做**。EXPLOIT 后异步调一次 AEJ 不阻塞 lookup，learner 数据分布更平衡。AEJ 本地 < 50ms，用 background thread。
2. **组合函数**：✅ **noisy-OR**（默认）。`P = 1 - Π(1 - P_k)`。如果实验发现 φ_attr/φ_pres 相关性过高（>0.7），再切到 max。
3. **variance_map 复用**：✅ **3 个 learner 共享 vCache 原版的 `variance_map[6..48]`**。第一轮跑完看实际 var_t 分布，偏离大再为 attr/pres 单独建表。
4. **LLM-as-judge fallback**：✅ **保留现有 `SelectiveLLMVerifier` 路径**。AEJ 不确定时升级 LLM，由 `SelectiveLLMVerifier` 决定。v8 learner 只负责 EXPLORE/EXPLOIT 二元决策，不接管 verifier 选择。