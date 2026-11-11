#!/usr/bin/env python3
"""Package reviewed calibration statistics, blank formal templates and provenance.

Does not edit any experiment, operating point, source trace or manuscript.
"""
import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from zipfile import ZipFile, ZIP_DEFLATED
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pyarrow.parquet as pq

ROOT=Path('/root/AttrSC')
OUT=Path(__file__).resolve().parent
DATA=ROOT/'results/attrsc_lmarena_paper_v1/data'
CAMPAIGN=ROOT/'results/attrsc_lmarena_paper_ai_audit_v2'
NAMES={'gptcache':'GPTCache','filtered_gptcache':'Filtered GPTCache','cortex':'Cortex',
       'krites':'Krites','vcache':'Reference vCache','mvr_cache_online':'MVR-Cache-online',
       'attrsc':'AttrSC','gencache':'GenCache'}
ORDER=['gptcache','filtered_gptcache','gencache','cortex','krites','vcache','mvr_cache_online','attrsc']


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):
            h.update(b)
    return h.hexdigest()


def write_csv(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def main():
    cost=json.loads((OUT/'cost_latency.json').read_text())
    proxy=json.loads((OUT/'proxy_diagnostics.json').read_text())
    audit=json.loads((OUT/'table_vi_audit.json').read_text())
    records={r['method']:r for r in cost['records']}
    generated=datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()
    snapshot={'captured_at_hkt':generated,'stages':json.loads((CAMPAIGN/'campaign-stages.json').read_text()),
              'audit_pool':json.loads((CAMPAIGN/'m3/audit-pool-active7-v1/status.json').read_text())}
    (OUT/'campaign_status_snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
    assert snapshot['audit_pool']['formal_Terra_labels']==0
    assert not snapshot['stages']['formal_test_started']
    # Publish exact formal schema. Only the self-comparison row is defined.
    fields=['Lookup rule','Invalid removed count','Invalid removed tokens','Valid removed count',
            'Valid removed tokens','Delta valid credit/B']
    formal=[]
    for i,name in enumerate(['No gate','Basic, compatible','Basic, strict','Threshold only (tuned)']):
        formal.append(dict(zip(fields,[name]+([0]*5 if i==0 else [None]*5))))
    write_csv('Table_VI_formal.csv',formal)
    quality=[]
    for m in ORDER:
        quality.append({'Method':NAMES[m],**{k:None for k in ['R_hit','WRP','Q','Q0','Q_minus_Q0',
                       'S_valid','S_cons_complete_cost','Matched_risk_status','Seed_CI_95']}})
    write_csv('Formal_quality_pending.csv',quality)
    core=[]
    for m in ORDER:
        r=records.get(m);z=r['row'] if r else {}
        core.append({'Method':NAMES[m],'Config':json.dumps(r['parameters'],ensure_ascii=False) if r else None,
                     'Seed':z.get('seed'),'N':z.get('N'),'HIT':z.get('H'),'MISS':z.get('misses'),
                     'HR_pct':z.get('hit_rate_pct'),'Final_entries':z.get('final_entries'),
                     'Gross_reused_tokens':z.get('gross_reused_tokens'),
                     'Gross_savings_pct':z.get('gross_savings_pct'),
                     'Online_aux_LLM_tokens':z.get('actual_online_aux_total_tokens'),
                     'LLM_only_balance_tokens':z.get('gross_minus_aux_llm_tokens'),
                     'LLM_only_balance_pct_B':z.get('gross_minus_aux_llm_savings_pct')})
    write_csv('Current_calibration_summary.csv',core)
    # Recompute data population and counterfactual baseline rather than copy old profile.
    eligible=pq.read_table(DATA/'eligible_requests.parquet').to_pylist()
    tokens={r['query_id']:r for r in pq.read_table(DATA/'baseline_tokens.parquet').to_pylist()}
    populations=[]
    for split in ['calibration','test']:
        selected=[r for r in eligible if r['split']==split]
        populations.append({'Split':split,'N':len(selected),'Source_groups':len({r['source_group_id'] for r in selected}),
            'Baseline_input_tokens':sum(tokens[r['query_id']]['input_tokens'] for r in selected),
            'Baseline_output_tokens':sum(tokens[r['query_id']]['output_tokens'] for r in selected),
            'Baseline_total_tokens':sum(tokens[r['query_id']]['baseline_tokens'] for r in selected),
            'Context_prefix_needed':sum(r['prefix_needed'] for r in selected),
            'Zero_original_neighbors':sum(r['original_neighbor_count']==0 for r in selected)})
    assert populations[0]['N']==8542 and populations[0]['Baseline_total_tokens']==9490544
    assert sum(r['N'] for r in populations)==42572
    write_csv('Population.csv',populations)
    notes=[
        ('Scope','Current five COMPLETE E1 calibration trajectories, seed=142, one configuration each. Not E2 held-out results, selected operating points, seed averages or matched-risk ranking.'),
        ('Generated at Hong Kong time',generated),
        ('Independent population','Each trajectory contains the same 8,542 requests. Five traces total 42,710 method-event exposures, not 42,710 unique requests.'),
        ('Empty cells','Missing/unmeasured/unscored values are blank. Measured zero values remain numeric 0. Unscored is not unresolved.'),
        ('Table numbering','The user manuscript Table VI is the same-cache lookup diagnostic; it maps to Linux plan Table VIII / E5. Match by purpose and schema, not numeral alone.'),
        ('Table VI baseline','Five zeros in No gate are defined relative to itself. They do not imply that held-out E5 was run.'),
        ('Table VI missing','No held-out no-gate carrier, four-rule frozen-state outputs, tuned control or formal independent validity labels. All three variant rows remain blank.'),
        ('Evaluation reference','Active execution protocol is ai_terra. Formal Terra label count is zero. Human-validity columns, if kept in the manuscript, are also blank.'),
        ('Baseline token meaning','b_i is a frozen-tokenizer counterfactual input+reference-output workload. B=9,490,544 on calibration. Replay does not perform backend generation.'),
        ('Cost meaning','LLM-only balance subtracts measured online auxiliary LLM tokens from gross avoided backend tokens. Embedding/shared preparation are separate. It is neither complete cost nor independently valid savings.'),
        ('Cortex upper bound','Even assigning validity to every observed Cortex HIT, S_valid is at most -20.1173926384% under the stated generation-token definition; nonnegative additional preparation overhead can only lower it.'),
        ('Embedding','vCache uses 17,052 physical answer-encoding calls and 13,497,211 input tokens. All methods access precomputed query vectors; zero in-trace physical query encoding is not zero preparation cost.'),
        ('Latency','online_seconds measures replay policy overhead, not end-to-end latency: excludes real backend generation, query encoding, audit hashing/checkpoints/setup. Timings overlap and must not be added.'),
        ('Resources','Runner RSS is a sampled peak. Shared-service RSS / whole-device VRAM include contention and loaded models, not isolated method attribution.'),
        ('Currency','No billing prices/receipts for a currency conversion. Currency and speedup columns remain blank.'),
        ('Proxy labels','Historical stored answer cosine >=0.8 is only an offline proxy. It is not human/Terra validity, does not independently assess context, and can differ from live encoding.'),
        ('Proxy verification','Current trace hashes and vector hashes verified, query/reference text identity checked, actual-hit dot products recomputed. All five counts and credit totals reconcile with prior analysis.'),
        ('Cross-trajectory comparison','Methods share requests but evolve different caches. event_id is method-specific; join on position and query_id. Displaced proxy counts are not fixed-state Table VI results.'),
        ('Gate candidate pairs','Gate counts measure request-entry exposures, not unique cache entries or invalid answers. The same entry may be counted on many requests.'),
        ('Gate reasons','Per-attribute rejection reasons are absent from raw audit fields; leave unavailable type-specific counts blank.'),
        ('Order slices','half and quarter mean request-sequence portions, not calendar periods. Per-slice denominators are explicit in CSV.'),
        ('Online verdicts','Cortex valid/invalid/unresolved and vCache cosine feedback are policy decisions, separate from independent labels. Cortex three unresolved events are local context preflight skips.'),
        ('Missing methods','MVR partial work is not mixed into full-stream comparisons; AttrSC has no complete calibration trajectory. GenCache is excluded from the active campaign and kept as an empty template row.'),
        ('No experiment mutations','Analysis reads source files and writes only this analysis directory. No new model calls, threshold selection, campaign status changes or manuscript edits.')
    ]
    write_csv('Notes.csv',[{'Topic':k,'Interpretation':v} for k,v in notes])
    trajectories=json.loads((OUT/'trajectory_stats.json').read_text())
    behavior=[];distributions=[]
    for r in trajectories['records']:
        z=r['metrics']
        behavior.append({'method':r['method'],**z,
            **{k:r[k] for k in ('final_entries','unique_hit_origin_queries','max_hits_from_one_origin_query',
                'first_hit_position_zero_based','longest_hit_streak','longest_miss_streak','synthetic_anchors_created')},
            'first_hit_request_one_based':r['first_hit_position_zero_based']+1,
            'hit_audit_reasons_json':json.dumps(r['audit_reason_counts'],ensure_ascii=False)})
        for scope,s in r['query_similarity'].items():
            if s:distributions.append({'method':r['method'],'metric':'candidate_query_cosine','scope':scope,**s})
        for metric in ('hit_origin_distance_positions','reused_origin_hit_count_distribution','online_feedback_answer_cosine'):
            s=r.get(metric)
            if s:distributions.append({'method':r['method'],'metric':metric,'scope':'observed',**s})
    write_csv('Cache_behavior.csv',behavior)
    # Every distribution has the same quantile schema in the trajectory audit.
    write_csv('Distributions.csv',distributions)
    # Verify key numerical assertions independently of the displayed tables.
    for m,r in records.items():
        z=r['row'];p=next(p for p in proxy['metrics'] if p['method']==m)
        assert z['H']+z['misses']==8542 and z['H']==p['H']
        assert z['replay_backend_total_tokens']+z['gross_reused_tokens']==9490544
        assert z['gross_minus_aux_llm_tokens']==z['gross_reused_tokens']-z['actual_online_aux_total_tokens']
        assert p['proxy_positive']+p['proxy_negative']==z['H']
        assert 0<=p['proxy_credit_tokens']<=z['gross_reused_tokens']
    gate=read_csv(OUT/'gate_counts.csv')
    segments=read_csv(OUT/'trajectory_segments.csv')
    for q in range(1,5):
        g=next(x for x in gate if x['cohort_type']=='quarter' and x['cohort']==str(q))
        t=next(x for x in segments if x['method']=='filtered_gptcache' and x['segment_family']=='order_quartile' and x['segment']==f'Q{q}')
        assert int(g['events'])==int(t['requests'])
        assert int(g['HIT'])==int(t['hits'])
        assert int(g['baseline_tokens_B'])==int(t['baseline_tokens'])
    # Safe bounded preview for a collapsed native Sources receipt; no local paths or request text.
    def item(ident,title,label,files,summary,rows,columns,caveats,formula):
        return {'id':ident,'title':title,'queries':[{'id':ident+'-source',
            'source':{'label':label,'files':[{'label':f} for f in files],
                'filters':['E1 calibration','seed=142','每方法一条已完成轨迹'],
                'caveats':caveats},'summary':summary,'rows':rows,'columns':columns,
            'preview':{'kind':'aggregate','note':'由完整已提交轨迹计算的汇总；不展示请求或答案文本。'},
            'methods':[{'language':'calculation','code':formula}]}]}
    previews=[{k:v for k,v in r.items() if k in ('Method','N','HIT','MISS','HR_pct')} for r in core if r['N'] is not None]
    selected_cost=[{k:r['row'][k] for k in ('method','gross_reused_tokens','actual_online_aux_total_tokens',
        'online_physical_embedding_input_tokens','online_overhead_p50_ms','online_overhead_p95_ms')} for r in records.values()]
    gate_preview=[{'candidate_pairs':30520748,'rejected_pairs':8503941,'requests_with_rejection':5143,'requests':8542}]
    source_items=[
        item('calibration','五条完整校准轨迹','活动校准轨迹与完成收据',['trace.jsonl','result.json','calibration-queue-active7-v1.json'],
            '五种方法处理相同8542个请求；这些是单配置校准结果。',previews,list(previews[0]),
            ['42,710是方法事件曝光数，独立请求只有8,542。','尚未完成校准选点和held-out测试，不能据此作同风险最终排名。'],
            'HR = H / N × 100%; N = H + MISS'),
        item('cost-latency','Token与回放在线开销','Token账本与逐事件时序',['baseline_tokens.parquet','usage.jsonl','embedding-usage.jsonl','trace.jsonl'],
            '基准B为9490544 token；在线辅助LLM和答案编码按真实调用收据计算。',selected_cost,list(selected_cost[0]),
            ['后端MISS token是反事实估计，MISS实际回放答案。','在线开销不含真实后端生成、query编码和检查点；不是端到端响应时间。','答案编码token单列，未换算币值；LLM余额不是有效答案收益。'],
            'B = 2675464 + 6815080 = 9490544\nLLM-only balance = (gross reused tokens − measured online auxiliary LLM tokens) / B'),
        item('gate','候选过滤与Table VI可填写范围','属性gate审计',['trace.jsonl','experiment-plan-linux.md','table_vi_audit.json'],
            '当前只能统计实际轨迹候选拒绝；尚无四规则同快照test重放和独立有效性标签。',gate_preview,list(gate_preview[0]),
            ['候选对拒绝不等于移除无效命中；单一缓存条目会在多个请求中重复计数。','No gate相对自身的五个0是定义值，其余正式Table VI单元格为空。'],
            '8503941 / 30520748 × 100% = 27.8628197%\n5143 / 8542 × 100% = 60.2083821%'),
        item('proxy','离线答案余弦代理统计','已存答案向量及实际命中',['answer_vectors.npy','reference_answers.parquet','trace.jsonl','proxy_diagnostics.py'],
            '对实际HIT重算历史答案向量cosine，阈值固定0.8。',proxy['metrics'],
            ['method','H','proxy_positive','proxy_negative','proxy_credit_tokens','proxy_credit_tokens_per_request'],
            ['代理评分不是Terra或人工独立有效性判定。','不同方法的缓存状态不同；配对差异不能填入同快照Table VI。'],
            'proxy positive = answer cosine ≥ 0.8\nproxy credit = sum of b_i over proxy-positive HITs')]
    (OUT/'reviewed_sources.json').write_text(json.dumps({'schemaVersion':1,'items':source_items},ensure_ascii=False,indent=2)+'\n')
    # Full machine-readable CSVs plus concise user-oriented leading sheets.
    ordered=['Notes.csv','Table_VI_formal.csv','Current_calibration_summary.csv','Formal_quality_pending.csv','Population.csv']
    ordered += [p.name for p in sorted(OUT.glob('*.csv')) if p.name not in ordered]
    wb=openpyxl.Workbook();wb.remove(wb.active)
    used=set()
    for name in ordered:
        rows=read_csv(OUT/name)
        if not rows:continue
        title=Path(name).stem[:31];base=title;i=1
        while title in used:
            i+=1;title=base[:28]+str(i)
        used.add(title);ws=wb.create_sheet(title)
        headers=list(rows[0]);ws.append(headers)
        for row in rows:
            vals=[]
            for h in headers:
                v=row[h]
                if v=='':v=None
                elif h not in ('config_id','Config','event_id') and re.fullmatch(r'-?\d+',v):v=int(v)
                elif re.fullmatch(r'-?\d+\.\d+(?:[eE][+-]?\d+)?',v):v=float(v)
                vals.append(v)
            ws.append(vals)
        ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
        for cell in ws[1]:
            cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='19354A')
            cell.alignment=Alignment(wrap_text=True,vertical='center')
        ws.row_dimensions[1].height=44
        for cells in ws.iter_rows(min_row=2):
            for c in cells:
                if isinstance(c.value,float):c.number_format='0.0000'
                c.alignment=Alignment(vertical='top',wrap_text=True)
        for col,h in enumerate(headers,1):
            width=65 if h in ('Interpretation','Config') else min(35,max(16,len(h)+2))
            ws.column_dimensions[get_column_letter(col)].width=width
        ws.sheet_view.showGridLines=False
    target=OUT/'Table_VI_and_current_experiment_statistics.xlsx'
    wb.save(target)
    check=openpyxl.load_workbook(target,data_only=True)
    assert all(check['Table_VI_formal'].cell(r,c).value is None for r in range(3,6) for c in range(2,7))
    assert all(check['Table_VI_formal'].cell(2,c).value==0 for c in range(2,7))
    assert all(check['Formal_quality_pending'].cell(r,c).value is None for r in range(2,10) for c in range(2,11))
    manifest={'created_at_hkt':generated,'workbook':target.name,'sheets':check.sheetnames,
              'validation':'Counts, baseline reconciliation, proxy counts, missing-cell semantics and formal-template blanks passed.',
              'files':{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.suffix in ('.csv','.json','.py','.xlsx') and p.name!='artifact_manifest.json'}}
    (OUT/'artifact_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    with ZipFile(OUT/'statistics_and_reproduction.zip','w',ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file() and p.suffix in ('.csv','.json','.py','.xlsx'):
                z.write(p,p.name)
    print(json.dumps({'workbook':str(target),'sheet_count':len(check.sheetnames),'tables':ordered,'validation':'PASS'},ensure_ascii=False))


if __name__=='__main__':main()
