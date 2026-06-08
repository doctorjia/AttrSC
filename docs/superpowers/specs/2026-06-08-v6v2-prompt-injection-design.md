# v6-v2 Prompt Injection — 已接受 paraphrase 列表注入到 LLM Prompt

## 背景

v6-v2 校准/测试数据生成 (`scripts/gen_v6_warmup_and_test.py`) 当前 yield 严重不足:

- **目标**: 每个 warmup 10 个 unique paraphrase
- **实际**: pilot 50 warmup → 仅 61 paraphrase(平均 1.22/warmup)
- **根因**: LLM 在改写同一 src `q_i` 时陷入"同义改写"局部最优。多次 attempt 之间 prompt 不变,model 反复生成高 cos (≥0.85) 的近义改写 → 被 post-hoc disjoint 拒绝。

## 目标

通过 prompt 注入告诉 model"你已经生成过哪些 paraphrase, 换个方向",把 paraphrase mode 的 yield 拉回到接近 10/warmup。

## 设计

### 注入范围

- **Mode: 仅 paraphrase**(用户确认)
- **来源: 仅当前 warmup qid `q_i` 自己已接受的 paraphrase**(用户确认 — "同一个原始query 的 paraphrase")
- **不注入**: 其他 warmup j≠i 的 paraphrase(不同 topic, 帮助有限)

### 数据结构改动 — `DisjointChecker`

当前 `DisjointChecker` 不区分 src,所有已注册 qids 平铺。新增 src 索引:

```python
def add(self, q: str, qid: str | None = None, src_qid: str | None = None,
        q_emb: np.ndarray | None = None) -> None:
    self.questions.append(q)
    self.qids.append(qid if qid is not None else f"item_{len(self.questions)}")
    self.src_qids.append(src_qid)  # None = warmup original; else the warmup qid
    if q_emb is None:
        self._ensure_model()
        q_emb = self._model.encode([q], show_progress_bar=False)[0]
    self.embeddings.append(q_emb)

def list_for_src(self, src_qid: str) -> list[str]:
    """Return all questions registered with this src_qid, in registration order."""
    return [q for q, s in zip(self.questions, self.src_qids) if s == src_qid]
```

`is_disjoint_with_hit` 和 `is_disjoint` 不变,只新增 list_for_src 查询路径。

### Prompt 模板改动 — `_PARAPHRASE_USER_TMPL`

```python
_PARAPHRASE_USER_TMPL = """\
Given this Q&A pair:
  Q: {q}
  A: {a}
{avoid_block}
Generate exactly {n} paraphrases of the question that:
1. Keep the EXACT same answer "{a}" (no new facts, no different entity)
2. Use different wording (synonyms, sentence restructuring)
3. Do NOT add or remove constraints (e.g. don't change 'first' to 'last')
4. Do NOT change entities, dates, numbers, locations

Output format: one paraphrase per line, just the question text.

Paraphrases:"""
```

`{avoid_block}` 在没有避免项时是空字符串,有时是:

```
Avoid these phrasings you've already generated for this same source question:
- "..."
- "..."

```

### `_generate_mode` 改动

每个 warmup qid 的外层循环里,每次 attempt 前:

```python
avoid_list = pool.list_for_src(qid)
avoid_block = ""
if avoid_list:
    lines = "\n".join(f'- "{x}"' for x in avoid_list)
    avoid_block = (
        f"\nAvoid these phrasings you've already generated for this same source question:\n"
        f"{lines}\n"
    )
prompt = tmpl.format(q=q, a=a, n=n_per_warmup, avoid_block=avoid_block)
```

`pool.add(...)` 时传入 `src_qid=qid`:

```python
pool.add(p_q, qid=p_qid, src_qid=qid, q_emb=p_emb)
```

`hn` / `novel` mode 走相同 `pool.add` 但 prompt 模板不变(没有 `{avoid_block}` 占位符),传额外参数被忽略。

### 上限

`list_for_src` 返回当前 src qid 已接受的 paraphrases。`n_per_warmup=10` 的硬上限自然限制了长度(最多 10 条,~200 token),不需要额外 cap。

### 错误处理

- `pool.list_for_src(qid)` 失败(不应该发生,纯查询)→ 返回空 list, prompt 无 avoid 段
- prompt `.format()` 缺 `avoid_block` 占位符 → KeyError → 我们的 3 个其他模板没这个占位符,只有 `_PARAPHRASE_USER_TMPL` 有,**不**影响 hn/novel
- prompt 注入本身不会让 LLM call 失败;LLM 偶尔 400 走的是 retry 逻辑,本改动无关

### 测试 / 验证

1. **单元**: smoke-test `DisjointChecker.list_for_src` — 添加 3 条 src=A、2 条 src=B, query list_for_src(A) 返回 3 条
2. **Pilot 端到端**: 50 warmup × 10 paraphrase target。对比改动前 1.22/warmup 的 yield, 期望 ≥ 5/warmup
3. **Audit log**: 期望 cross-item dedup rejection 大幅减少(因为 LLM 已主动避开), literal copy 不变

## 不实现(YAGNI)

- ❌ System prompt 注入 — 改 user prompt 已经足够
- ❌ hn/novel 注入 — 重复率低, user 明确说只 paraphrase
- ❌ 跨 warmup 注入 — user 明确说同 src 才注
- ❌ Cap 长度 — n_per_warmup=10 已经是自然上限
- ❌ 强制 list_for_src 排序或去重 — list append 顺序就是 acceptance 顺序, LLM 看 chronological order 反而更好(知道"刚才试过这方向")

## 文件改动清单

- `scripts/gen_v6_warmup_and_test.py`:
  - `DisjointChecker.__init__` 加 `self.src_qids: list[str | None] = []`
  - `DisjointChecker.add()` 加 `src_qid` 参数
  - `DisjointChecker.list_for_src()` 新增方法
  - `_PARAPHRASE_USER_TMPL` 加 `{avoid_block}` 占位符
  - `_generate_mode` 每次 attempt 前查 `pool.list_for_src(qid)` 构造 avoid_block
  - `pool.add(p_q, ...)` 加 `src_qid=qid`

无其他文件需要改动。
