"""Package measured audit results into a reproducible notebook and a source receipt."""
import contextlib, io, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/attrsc_lmarena_benchmark_audit'
r=json.loads((OUT/'audit_results.json').read_text())

intro='''# AttrSC_LMArena benchmark 发布前审计

审计日期：2026-10-21。对象为本地 `data/attrsc_LMArena/` 当前快照；不修改原始数据或评测结果。

**结论：已有真实来源、规模和工程可追溯性优势，适合作为开放域语义缓存挑战集的基础。当前不能宣称已经更接近完整线上请求分布，或具有高于其他 benchmark 的 gold 标签质量。**

## 数据与统计口径

- 原始 Arena：135,634 次偏好投票；QA 转换后 151,346 行，128,750 个精确不同的问题。
- 主集：42,580 个精确不同的问题，256,993 个无向相似问题对；61,417 个正标签、195,576 个负标签。标签仅表示答案 Qwen cosine 是否达到 0.8。
- 配对实际覆盖 30,983 个问题；其余 11,597 个仅因源数据中存在相同 prompt 而入选。
- 53 个代表答案生成模型；103 种源语言标签，其中 `und` 是未识别语言，不应算作已确认语言。任务、代码、多轮和语言统计来自 canonical source row 的元数据，尚未对最后一句 query 重新标注。
- 字符数不是 token 数；已有 generation-token 估算使用 Qwen chat template，并将 canonical answer 输出长度截断至 1,024 tokens，不等同于实际在线生成成本。

## 实际构建流程

1. 按原始 winner 选回答：A/B 胜者取胜者，tie 取 A，both_bad 同时取 A/B 并标 bad。
2. 多轮对话只取最后一问一答；保留源行的其他元数据。
3. Qwen3-embedding:8b 生成 4,096 维归一化 query/answer 向量，离线存入 Qdrant；异常文本有 256 字符分块均值 fallback。
4. 精确分块扫描所有源行 query cosine > 0.8 的配对：495,809 对，65,176 个源行端点；答案不参与此入选条件。
5. 端点按精确 prompt 去重，最低 source_row_id 的回答成为唯一 canonical answer；删除自环和重复边。
6. 用 canonical answer cosine >= 0.8 定义二元标签。ID_Set 是每 query 的唯一 ID，不是等价类。
7. 适配为独立配对评测与全局状态缓存回放。当前主数据只发布了名为 train 的 split，尚无统一的 train/dev/test 隔离。

## 已测得的主要风险

| 问题 | 直接证据 | 对论文的影响 |
|---|---|---|
| 双差记录导致选择偏差 | 主集 canonical bad 为 14,255/42,580=33.48%；源 unique 首答案 bad 为 14,267/128,750=11.08%；bad 记录保留率99.92%，good为24.74% | both_bad 生成重复 query，而筛选发生在去重之前，放大了这类记录。这里是明确的人类偏好信号，不代表每个回答都已被判事实错误。 |
| 孤立 query 不代表自然单例样本 | 11,597 个孤立点中 10,061 个来自 bad，即86.76% | 不能把它们当成无偏的真实无命中流量。配对覆盖子集中 bad 为4,194/30,983=13.54%。 |
| 标签与答案复用存在落差 | pair_id=2582：两个大小写/空格不同的天空颜色问题，query_sim=0.958379、answer_sim=0.743454，标签为负；两个答案都回答白天天空通常为蓝色并解释散射 | 这是人工检查的反例，尚非独立双人 gold 标注。不能把所有低 cosine 都解释为错误复用。 |
| 同题多答案被压缩 | 17,467 个问题有多个不同的源答案，占主集41.02%；其中544个 canonical bad 问题同时存在 good 源变体 | 当前 evaluation 中的 has_answer_ambiguity=false 是适配后数据形态，不是原始数据无歧义的证据。 |
| 上下文丢失 | 5,063 个 canonical 源会话 turns>1，占11.89% | 需要判定最后问题是否独立可答；不是说这些行全都无效。 |
| 近重复和标签异常候选 | NFKC+casefold+空白归一化后仅41,070种prompt；1,886个此类配对中702个为负 | 代码、大小写和上下文可能有意义，不能自动将702个都翻为正类。 |
| 配对高度相关 | 最大相似图连通分量含14,815个query、239,445个pair，占全部pair的93.17% | 不应按pair独立随机划分或按pair做IID置信区间；该分量也不等同单一语义家族。 |
| 单模型筛选与标注 | 同一Qwen embedding控制样本入选和标签 | 需要独立标注、多检索器覆盖审计和跨embedding实验。 |

结构检查全部通过：精确prompt唯一、pair键唯一、主外键、源query/answer映射、度数、阈值规则、必需值非空、manifest SHA-256匹配。

## 与相关工作的可支持比较

- SemCacheLMArena（vCache）：3,500真实seed，每题用GPT-4.1-nano生成1–23个变体；AttrSC_LMArena的优势是直接挖掘真实出现的query，减少合成改写风格的影响。两者的频率分布都不能直接等同线上流量。
- SemCacheSearchQueries：来自真实ORCAS搜索query，经聚类和LLM判断构造等价类；不能声称其他数据集都是合成的。AttrSC面向对话请求，保留实际回答，可检查答案层面的复用。
- PAWS：控制词序变换/回译后有人类标注，强于高词面重合语义判断；AttrSC更贴近对话缓存输入，但当前标签质量没有超越其人工标注的证据。
- 内部 LMArenaHardNegatives：仅筛高query相似且低answer相似的源行配对；AttrSC包含当前规则下正、负两类并对query去重，可同时研究拒错与有效命中。
- 原始Arena：保留会话和偏好，不提供缓存可复用标签；AttrSC增加了配对及缓存评测接口，但丢失了上下文、多答案和原始频率。

来源：[vCache论文](https://arxiv.org/html/2502.03771v4)、[SemBenchmarkLmArena卡片](https://huggingface.co/datasets/vCache/SemBenchmarkLmArena)、[SemBenchmarkSearchQueries卡片](https://huggingface.co/datasets/vCache/SemBenchmarkSearchQueries)、[PAWS](https://arxiv.org/abs/1904.01130)、[Arena卡片](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k)。本地旧版SemBenchmarkLmArena共有63,796行；外部比较必须冻结版本，不能混用网页预览和本地快照计数。

## 优化路线（建议，尚未执行）

**P0：先修标签和构建语义。** 将annotation目标改为“给定上下文与时间，cached answer能否直接满足incoming query”，保留A→B、B→A各自标签。答案是否正确与请求是否兼容分别记录。先进行2,000–5,000对的分层双人标注试点，第三人裁决，建立明确的可复用/不可复用/不确定rubric；自动judge只能扩展silver层，需用gold估计各任务与语言误差。先按完整请求/context识别去重实体，再挖掘，保留全部answer variants、source model、quality和时间。多轮最后问题不自足者恢复上下文或单独分轨。负偏好答案可用于噪声鲁棒性轨，不能默认作为高质量参考。

**P1：拆分工作负载。** 自然请求流轨保留真实事件频率、单例与时间顺序；边界挑战轨保留当前高相似正/负配对，增加低query相似但可复用的正例；人工gold轨用于可信排名。真实请求流的自然性只对Arena来源平台成立，泛化到其他产品需新增独立来源验证。保留独立配对与全局缓存两种protocol，不把方向episode数当独立样本数。

**P1：冻结隔离、公平比较与指标。** 发布query family/session-aware开发测试划分，做跨split exact/near-duplicate和已知训练来源污染审计；不能简单按巨大连通分量划分。分开标注挖掘器、判标器、被测编码器，加入多编码器检索池并审计其补集。统一所有baseline的输入、顺序、容量、失效/写回规则与反馈权限；标签只用于打分，允许模拟MISS后反馈的轨需明确其时点与成本，另报告真实judge条件。固定风险下的有效命中率与净成本收益应是主指标，同时报告HitPrecision、FPR、错误命中/全部请求、P50/P95 latency和分任务/语言置信区间；使用family/session级bootstrap，并单独报告stream order的重复实验方差。静态图未标注的边是unknown，不应直接视为负。

现有decontaminated_v1是针对既有MVR checkpoint暴露数据冻结的保守共用子集：30,285个query、225,269个pair，40,507正/184,762负；删除698个原Track-B query，其中179个匹配已识别家族、519个为未决隔离。保留77个过滤后失去邻居的query。仅移除2.25%的query却移除34.05%的原正边，所以所有baseline都应重跑相同子集，不能与历史全量成绩直接排名；它也不是对所有预训练污染的证明。

**P2：发布包与证据。** 修正response_gpt-4.1-nano这一兼容性字段名，改为canonical_answer+source_model；提供source revision、模型digest、embedding参数/截断/fallback记录、相对路径、一键重建与数据校验；发布gold/silver区分、数据卡、annotation guideline和持续修订流程。原Arena卡明确用户prompt为CC-BY-4.0、模型输出受各provider条款约束；当前本地Apache-2.0字段不足以说明来源和回答授权，须按数据组成说明，代码许可单列。增加隐私检查与删除请求机制。

## Benchmark论文完整性判断

| 支柱 | 目前判断 | 投稿前所需证据 |
|---|---|---|
| 评测缺口 | 有清晰方向 | 真实出现的近邻请求中，语义接近与可安全复用的落差；与至少三类既有数据集逐项比较 |
| 构建流程 | 工程流程完整、方法学需修正 | 消除重复选择偏差、恢复完整请求、独立gold |
| 评测框架 | 已有pair与stream原型 | 冻结公平协议、风险分母、unknown处理、覆盖taxonomy与split |
| 实证发现 | 目前主要是silver标签下实验与本次审计 | 人类标注可靠性、跨encoder、分布敏感性、方法间排名稳定性 |
| 配套方法 | AttrSC可作为被测方法 | 基准必须独立于AttrSC选择有利样本或设计专属gold |

建议三个RQ：RQ1如何在保持来源分布可解释的同时可靠标注答案复用；RQ2哪些语义差异最易触发误命中；RQ3系统在真实流与挑战集、不同encoder和风险预算下的成本—质量关系是否稳定。

Critical：gold标签有效性、选择偏差与上下文问题、发布授权说明。Major：代表性证据、固定split、跨模型公平与统计独立性。当前适合作为研究原型，尚不足以宣称发布级高质量gold benchmark。
'''

cells=[]
def md(text):return {'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)}
def code(text):return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':text.splitlines(keepends=True)}
cells.append(md(intro))
cells.append(md('## 复核入口\n以下默认读取本次已保存的统计。将 `RECOMPUTE=True` 可从三个原始 parquet 全量重新运行检查。完整实现见同目录 `audit.py`。'))
setup='''from pathlib import Path
import json, runpy
AUDIT_DIR = Path.cwd()
while not (AUDIT_DIR / "data/attrsc_LMArena/train.parquet").exists():
    if AUDIT_DIR == AUDIT_DIR.parent:
        raise RuntimeError("Run this notebook from within the AttrSC repository")
    AUDIT_DIR = AUDIT_DIR.parent
AUDIT_DIR = AUDIT_DIR / "analysis/attrsc_lmarena_benchmark_audit"
RECOMPUTE = False
if RECOMPUTE:
    runpy.run_path(str(AUDIT_DIR / "audit.py"), run_name="__main__")
audit = json.loads((AUDIT_DIR / "audit_results.json").read_text())
print(json.dumps(audit["counts"], ensure_ascii=False, indent=2))
'''
cells.append(code(setup))
checks='print(json.dumps(audit["checks"], ensure_ascii=False, indent=2))\n'
cells.append(code(checks))
summary='''for name in ["source_unique", "benchmark", "active_benchmark", "isolated_benchmark"]:
    m = audit["metadata"][name]
    print(name, json.dumps({k:m[k] for k in ["rows","quality","language_count_nonnull","is_code","multiturn_rows_turns_gt_1","question_chars","answer_chars"]}, ensure_ascii=False))
print(json.dumps(audit["graph"], indent=2))
print(json.dumps(audit["similarity_bands"], indent=2))
'''
cells.append(code(summary))
cells.append(md('## 核心统计完整代码\n下方保留本次实际运行的脚本内容，便于直接审查。此单元不自动再次执行；上方 `RECOMPUTE` 控制重跑。'))
cells.append(md('```python\n'+(OUT/'audit.py').read_text()+'\n```'))
ns={}
for idx,c in enumerate([x for x in cells if x['cell_type']=='code'],1):
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):exec(''.join(c['source']),ns)
    c['execution_count']=idx
    c['outputs']=[{'output_type':'stream','name':'stdout','text':buf.getvalue().splitlines(keepends=True)}]
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}},'nbformat':4,'nbformat_minor':5}
for i,c in enumerate(cells):c['id']=f'audit-cell-{i}'
(OUT/'benchmark_audit.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n')

# Source receipt: no raw user text or local absolute paths are included.
def query(qid,label,files,summary,rows=None,columns=None,caveats=None,methods=None):
    d={'id':qid,'source':{'label':label,'files':[{'label':f} for f in files],'caveats':caveats or []},'summary':summary}
    if rows is not None:d.update(rows=rows,columns=columns,preview={'kind':'aggregate','note':'全量本地快照的聚合统计'})
    if methods:d['methods']=methods
    return d
items=[{'id':'dataset-profile','title':'数据规模、来源与结构完整性','queries':[query('profile','AttrSC_LMArena 本地快照',['train.parquet','semantic_pairs.parquet','dataset_manifest.json','audit.py'],
 '42,580个唯一查询、256,993个配对；主外键、精确去重、来源映射和文件SHA-256与manifest一致。',
 [{'metric':k,'value':v} for k,v in r['counts'].items()],['metric','value'],
 ['正负标签来自答案cosine阈值，并非人工gold。','语言、任务和代码标签继承canonical源会话元数据。'])]},
 {'id':'selection-bias','title':'源数据转换和去重顺序造成选择偏差','queries':[query('selection','QA清洗与实际保留记录',['clean_lmarena_qa.py','build_attrsc_lmarena_dataset.py','audit_results.json'],
 'both_bad产生两条QA，query相似度筛选先于精确去重；不同群体的保留率不同。',
 [{'population':name,'rows':r['metadata'][name]['rows'],'bad':r['metadata'][name]['quality'].get('bad',0),'multiturn':r['metadata'][name]['multiturn_rows_turns_gt_1']} for name in ['source_unique','benchmark','active_benchmark','isolated_benchmark']],
 ['population','rows','bad','multiturn'],['bad表示原始投票both_bad，不是逐项事实核验。','孤立点不能代表无偏自然单例样本。'])]},
 {'id':'label-reliability','title':'标签需要独立答案复用验证','queries':[query('label','配对检查与已核读案例',['semantic_pairs.parquet','normalized_duplicate_negative_examples.csv','audit_results.json'],
 'pair_id=2582的两个天空颜色问题都有合理回答，但answer_sim=0.743454导致负标签。另有702个归一化同文配对为负；这些只是复核候选，不能全部自动翻标签。',
 r['similarity_bands'],['band','pairs','positive','positive_rate'],
 ['单个案例由本次阅读检查，未经过独立双人裁决。','大小写、Unicode和空白的变化可能改变代码或格式语义。'])]},
 {'id':'protocol-scope','title':'评测群体、相关性与去污染版本','queries':[query('protocol','图结构与冻结评测manifest',['audit_results.json','selection_freeze.json','dataset_manifest.json','eval_attrsc_lmarena_track_b_native.py'],
 '最大连通分量含239,445对。去污染子集为30,285查询、225,269对，需所有系统使用相同子集重跑。',
 [{'population':'full pairs','queries':30983,'pairs':256993,'positive':61417},{'population':'decontaminated v1','queries':30285,'pairs':225269,'positive':40507}],
 ['population','queries','pairs','positive'],['去污染针对既有MVR训练暴露，不是所有模型均无污染的证明。','已有成本统计是canonical答案长度截断后的离线估算。'])]},
 {'id':'external-comparison','title':'比较依据与上游授权说明','queries':[{'id':'primary-sources','source':{'label':'公开原始论文及数据卡','links':[
 {'label':'vCache论文','url':'https://arxiv.org/html/2502.03771v4'},
 {'label':'SemBenchmarkLmArena','url':'https://huggingface.co/datasets/vCache/SemBenchmarkLmArena'},
 {'label':'SemBenchmarkSearchQueries','url':'https://huggingface.co/datasets/vCache/SemBenchmarkSearchQueries'},
 {'label':'PAWS论文','url':'https://arxiv.org/abs/1904.01130'},
 {'label':'Arena原始数据卡','url':'https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k'}],
 'caveats':['本次没有在共同人工gold上估计跨数据集的标签准确率，不能声称AttrSC标签质量已优于其他数据集。']},
 'summary':'vCache LMArena由真实seed合成改写；SearchQueries来自真实ORCAS；PAWS有人类标注。Arena用户prompt为CC-BY-4.0，模型回答另受提供方条款约束。'}]}]
(OUT/'sources_receipt.json').write_text(json.dumps({'schemaVersion':1,'items':items},ensure_ascii=False,indent=2)+'\n')
print('Notebook code cells executed:',sum(c['cell_type']=='code' for c in cells))
print('Notebook and source receipt payload written.')
