#!/usr/bin/env python3
"""Package verified descriptive statistics; never modify experiment artifacts."""
import csv
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.comments import Comment
from openpyxl.utils import get_column_letter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
POLICIES = [('gptcache', 'GPTCache'), ('filtered_gptcache', 'Filtered GPTCache'),
            ('gencache', 'GenCache'), ('cortex', 'Cortex'), ('krites', 'Krites'),
            ('vcache', 'Reference vCache'), ('mvr_cache_online', 'MVR-Cache-online'), ('attrsc', 'AttrSC')]
LABEL = dict(POLICIES)

def read_json(path):
    return json.loads(path.read_text())

def read_csv(path):
    with path.open(newline='') as f:
        rows = list(csv.reader(f))
    def typed(v):
        if v == '':
            return None
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v
    return rows[0], [[typed(v) for v in row] for row in rows[1:]]

def main():
    cal = read_json(OUT/'calibration/summary.json')
    records = {r['method']:r for r in cal['records']}
    context = read_json(OUT/'context.json')
    rank_order = sorted(records, key=lambda m: records[m]['metrics']['proxy_credit_tokens']/records[m]['metrics']['N'], reverse=True)
    ranks = {m:i+1 for i,m in enumerate(rank_order)}
    book = Workbook()
    book.remove(book.active)
    exports = OUT/'tables'
    exports.mkdir(exist_ok=True)

    def sheet(name, headers, rows):
        ws = book.create_sheet(name)
        ws.append(headers)
        for row in rows:
            ws.append([json.dumps(v, ensure_ascii=False) if isinstance(v, (dict,list)) else v for v in row])
        ws.freeze_panes = 'C2' if name.startswith('Table_IV') else 'B2'
        ws.auto_filter.ref = ws.dimensions
        ws.sheet_view.showGridLines = False
        for c in ws[1]:
            c.fill = PatternFill('solid', fgColor='17365D')
            c.font = Font(color='FFFFFF', bold=True)
            c.alignment = Alignment(wrap_text=True, vertical='center')
        ws.row_dimensions[1].height = 42
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(vertical='top', wrap_text=isinstance(c.value,str))
                if c.row % 2 == 0:
                    c.fill = PatternFill('solid', fgColor='F1F5FA')
                if isinstance(c.value, float):
                    c.number_format = '0.0000'
                elif isinstance(c.value, int):
                    c.number_format = '#,##0'
        for i, header in enumerate(headers, 1):
            vals = [str(ws.cell(j,i).value or '') for j in range(1, min(ws.max_row,40)+1)]
            ws.column_dimensions[get_column_letter(i)].width = min(48, max(14, min(34, max(map(len, vals)) + 2)))
        if name == '说明':
            ws.column_dimensions['A'].width = 24
            ws.column_dimensions['B'].width = 115
            for i in range(2, ws.max_row+1):
                ws.row_dimensions[i].height = 42
        with (exports/(name+'.csv')).open('w', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerows([headers]+rows)
        return ws

    notes = [
        ('范围', 'Table IV 与可计算的补充统计；原始实验、配置、审核和运行进程均未修改，未调用模型。'),
        ('生成时间（香港）', datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()),
        ('正式表', 'Table_IV_formal 按两个 workload 各八个 Cache 扩展，共16行。尚无正式固定轨迹重评分及独立审核，正式结果全部留白。'),
        ('阶段性表', 'Table_IV_calib_preview 的五个 Proxy rank 仅指 E1 calibration seed142 已完成的五个配置；此表将 Arena 明确标为校准流，不能替代历史 query-pair replay 或最终论文结果。'),
        ('审核命名', '执行协议已将人审替换为 Terra AI 审核，表头采用 Terra rank。若继续沿用 Human rank，其所有单元格仍应留白。正式 Terra 标签数为0；pilot不可挪用。'),
        ('空白语义', '空白表示尚无对应结果；NOT_SCORED 不等于 unresolved，U不能填0或1。已观测的零费用等保留数值0。'),
        ('方法集合', '每个workload保留 GPTCache、Filtered GPTCache、GenCache、Cortex、Krites、Reference vCache、MVR-Cache-online、AttrSC。GenCache 当前排除，仅保留空白模板行。'),
        ('当前样本', '每条完整轨迹 N=8,542，seed142，同一请求顺序，B=9,490,544。五条是五个不同方法的重复曝光，不是42,710个独立query。'),
        ('当前参数', 'GPTCache/Filtered/Cortex τ=.82；Krites τ=.80、grey=0、prefix512；vCache δ=.01、m=16、anchors=2、无固定余弦回退。尚未选点。'),
        ('代理定义', '仅对实际HIT重算：历史已存答案向量的 cosine≥.8。逐条校验向量文本与当前reference完全相同、实际返回答案来自此前缓存。不是独立有效性标签，也不保证与在线重新embedding完全一致。'),
        ('Table IV 单位', '+/V、+/I、−/V、−/I、U为比例（0.08表示8%），共用已审核且有proxy的加权命中分母；ΔR_hit为百分点；Δcredit为tokens/event。'),
        ('排名指标', 'Proxy rank按 Σ(hit × proxy_positive × b_i)/N 从高到低，仅在五个已完成配置中排名，不按HR、不按扣成本后的净额排名。'),
        ('风险与credit', 'proxy R_hit=proxy负HIT/H；WRP_proxy=proxy负HIT/N；credit_proxy=proxy正HIT的b_i合计/N；b_i为该目标请求反事实无缓存输入+输出token。'),
        ('成本界限', 'online-LLM-only余额=(credit_proxy−已记录在线LLM输入输出token)/B。不是正式S_valid，尚未纳入完整准备成本摊销；embedding输入token单列，不视为生成token或同价费用。'),
        ('可证明的上限', '(全部HIT的b_i合计−已记录在线LLM token)/B是当前配置S_valid的上限；额外准备成本只能降低它。上限不依赖HIT是否有效。'),
        ('时间与内存', 'p50/p95为现有回放lookup观测值；共享模型服务、预计算query向量、无真实MISS生成。在线总耗时与lookup/update嵌套，不能相加。RSS是采样峰值，不能当独占部署基准。'),
        ('成对决策与敏感性', 'Pairwise_decisions是不同已演化缓存轨迹的描述性决策交集，不能解释为相同快照上的gate消融。Proxy_sensitivity仅改变离线代理阈值，主表仍用预定.8，不用敏感性结果重选标签。'),
        ('历史结果', 'Historical_replay与Historical_original3仅为旧513,986有向pair事件；3 shards是一轮的分片。旧token答案上限1024，B=180,818,421，与当前全长流式账本分开。'),
        ('历史方法身份', '旧vCache为m=0+阈值回退；旧Krites灰区接受作用于当前返回；旧AttrSC为typed gate；旧GenCache为单样本bootstrap。不得填入当前正式方法行。'),
        ('不可填写', '独立审核四格、U、Δrisk、Δcredit、Terra/Human rank、正式S_valid、Q/Q0、风险达标状态、跨seed区间仍无结果。'),
        ('模型与金额', '未产生新模型调用。模型token为工作量；没有价格账单，货币费用留空。'),
    ]
    sheet('说明', ['项目','内容'], notes)
    iv_headers = ['Workload','Cache','+/V','+/I','−/V','−/I','U','ΔR_hit (pp)','Δcredit (tokens/event)','Proxy rank','Terra rank']
    formal = [[workload, label]+[None]*9 for workload in ['SemCacheLMArena','AnswerReuse-Arena'] for _,label in POLICIES]
    sheet('Table_IV_formal', iv_headers, formal)
    preview = [[workload, label]+[None]*7+[ranks.get(method) if workload.startswith('AnswerReuse') else None,None]
               for workload in ['SemCacheLMArena','AnswerReuse-Arena (calibration seed142; provisional)'] for method,label in POLICIES]
    ws=sheet('Table_IV_calib_preview', iv_headers, preview)
    for row in ws.iter_rows(min_row=2):
        if row[9].value is not None:
            row[9].comment=Comment('Exploratory rank among five completed calibration configurations only; not the formal fixed-replay or held-out ranking.','Analysis')

    metric_rows, cost_rows = [], []
    for method,label in POLICIES:
        r=records.get(method)
        if not r:
            metric_rows.append([label]+[None]*17)
            cost_rows.append([label]+[None]*17)
            continue
        m=r['metrics']; n=m['N']; b=m['baseline_tokens_B']
        metric_rows.append([label,json.dumps(r['parameters'],ensure_ascii=False),r['seed'],n,m['H'],m['misses'],100*m['hit_rate'],
                            m['proxy_positive_hits'],m['proxy_negative_hits'],100*m['proxy_hit_risk'],100*m['proxy_wrong_reuse_probability'],
                            m['proxy_credit_tokens'],m['proxy_credit_tokens']/n,ranks[method],m['gross_reused_tokens'],100*m['gross_savings_ratio'],
                            100*m['gross_minus_online_llm_ratio'],100*m['proxy_credit_minus_online_llm_ratio']])
        llm=r['physical_llm_usage']; emb=r['physical_embedding_usage']; lat=r['latency_seconds']['all']; peak=r['sampled_peaks']
        cost_rows.append([label,m['replay_miss_tokens'],llm['calls'],llm.get('input_tokens',0),llm.get('output_tokens',0),emb['calls'],emb['input_tokens'],
                          1000*lat['lookup_seconds']['p50'],1000*lat['lookup_seconds']['p95'],1000*lat['online_seconds']['p50'],1000*lat['online_seconds']['p95'],
                          peak['runner_rss_bytes']/1024**2,peak['service_rss_bytes']/1024**2,peak['gpu_used_mib'],r['wall_seconds']/3600,
                          r['diagnostics']['entries'],r['storage']['archive_bytes']/1024**2,None])
    sheet('E1_metrics', ['Cache','实际配置','seed','N','H','MISS','HR (%)','Proxy+ HIT','Proxy− HIT','Proxy R_hit (%)','Proxy WRP (%)','Proxy credit总tokens','Proxy credit (tokens/event)','Proxy rank among 5','Gross reused tokens','Gross saving (%)','S_valid上限_仅已知在线LLM (%)','Proxy余额_仅在线LLM (%)'],metric_rows)
    sheet('E1_cost_time', ['Cache','MISS估算tokens','在线LLM calls','在线LLM input','在线LLM output','答案embedding calls','答案embedding input','Lookup p50 (ms)','Lookup p95 (ms)','Online p50 (ms)','Online p95 (ms)','Runner RSS peak (MiB)','Service RSS peak (MiB)','Observed GPU peak (MiB)','Runner wall (hours)','Final cache entries','Archive (MiB)','Currency cost'],cost_rows)
    for sheetname, filename in [('E1_segments','calibration/segment_metrics.csv'),('E1_timing_details','calibration/timing_statistics.csv'),('Proxy_sensitivity','calibration/proxy_threshold_sensitivity.csv'),('Pairwise_decisions','calibration/pairwise_decisions.csv'),('Historical_replay','answerreuse/historical_answerreuse_replay.csv'),('Historical_original3','answerreuse/historical_three_configurations.csv')]:
        headers, rows = read_csv(OUT/filename)
        sheet(sheetname,headers,rows)
    audit=context['dataset']
    profile_rows = [[k,v] for k,v in audit.items() if not isinstance(v,dict)]
    profile_rows += [['calibration_request_count',audit['split_requests']['calibration']],['test_request_count',audit['split_requests']['test']],
                     ['calibration_baseline_tokens_B',audit['baseline_tokens_by_split']['calibration']],['test_baseline_tokens_B',audit['baseline_tokens_by_split']['test']],
                     ['calibration_groups',context['split_group_counts']['calibration']],['test_groups',context['split_group_counts']['test']]]
    sheet('Data_profile',['metric','value'],profile_rows)
    provenance=[['context',str(OUT/'context.json')],['calibration proxy source',cal['provenance']['sql_database']],['historical all answer-vector point bytes SHA256',cal['provenance']['historical_all_qdrant_point_bytes_sha256']]]
    provenance.append(['independent numeric validation',str(OUT/'schema/calibration_independent_validation.json')])
    for path,digest in cal['provenance']['source_files'].items():
        provenance.append([path,digest])
    for r in cal['records']:
        for path,digest in r['source_files'].items():
            provenance.append([path,digest])
    sheet('Provenance',['source/path','SHA256 or detail'],provenance)
    output=OUT/'Table_IV_and_supplementary_statistics.xlsx'
    book.save(output)
    reopened=load_workbook(output,data_only=True)
    assert reopened['Table_IV_formal'].max_row==17
    assert all(reopened['Table_IV_formal'].cell(row,col).value is None for row in range(2,18) for col in range(3,12))
    assert sum(reopened['Table_IV_calib_preview'].cell(row,10).value is not None for row in range(2,18))==5
    assert all(reopened['Table_IV_calib_preview'].cell(row,col).value is None for row in range(2,18) for col in [3,4,5,6,7,8,9,11])
    assert set(reopened['Table_IV_formal'].cell(row,2).value for row in range(2,10))==set(reopened['Table_IV_formal'].cell(row,2).value for row in range(10,18))
    (OUT/'delivery_checks.json').write_text(json.dumps({'workbook':str(output),'sheets':reopened.sheetnames,'formal_rows':16,'formal_result_cells_blank':144,'preview_proxy_rank_cells':5,'proxy_ranks_among_completed_calibration_only':ranks,'checks':'passed'},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'workbook':str(output),'sheets':len(reopened.sheetnames),'ranks':ranks},ensure_ascii=False))

if __name__=='__main__':
    main()
