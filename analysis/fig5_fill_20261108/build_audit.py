"""Reconcile Fig. 5 with existing local artifacts; no model or cache runs."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq
from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path('/root/AttrSC')
OUT = Path(__file__).resolve().parent
TEMPLATE = Path('/root/.codex/attachments/03a724d6-0278-414c-ac6e-d2e72f587d46/challenge_results.xlsx')
POLICIES = ['GPTCache', 'Filtered GPTCache', 'GenCache', 'Cortex', 'Krites', 'vCache', 'MVR-Cache-online', 'AttrSC']
SLICES = ['Cross-class duplicate', 'Reversed roles', 'Changed quantity']
HEADERS = ['Policy', 'Slice', 'Exposure (%)', 'CI low (%)', 'CI high (%)', 'Invalid', 'Valid', 'Unresolved']
READ_PATHS = set()


def read_json(rel):
    p = ROOT / rel
    READ_PATHS.add(p)
    return json.loads(p.read_text())


def read_jsonl(rel):
    p = ROOT / rel
    READ_PATHS.add(p)
    return [json.loads(line) for line in p.open() if line.strip()]


def save_csv(name, columns, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    template = load_workbook(TEMPLATE, read_only=True, data_only=True)
    assert list(next(template['Results'].values)) == HEADERS
    expected_keys = [(p, s) for p in POLICIES for s in SLICES]
    original = list(template['Results'].values)[1:]
    assert [(r[0], r[1]) for r in original] == expected_keys
    assert all(x is None for r in original for x in r[2:8])
    template.close()
    READ_PATHS.add(TEMPLATE)

    source = ROOT / 'data/vCache_SemBenchmarkLmArena/train.parquet'
    # Project only identity/text; do not load 6.6 GB of answer/embedding columns.
    data = pq.read_table(source, columns=['id', 'ID_Set', 'prompt']).to_pylist()
    by_id = {int(r['id']): r for r in data}
    assert len(by_id) == len(data) == 63796
    assert len({r['ID_Set'] for r in data}) == 3500
    groups = defaultdict(list)
    for r in data:
        groups[r['prompt']].append(r)
    cross_groups = [g for g in groups.values() if len({r['ID_Set'] for r in g}) > 1]
    cross_ids = {int(r['id']) for g in cross_groups for r in g}
    cross_pairs = sum(sum(a['ID_Set'] != b['ID_Set'] for i, a in enumerate(g) for b in g[i+1:]) for g in cross_groups)
    assert (len(cross_groups), len(cross_ids), cross_pairs) == (339, 1236, 2525)

    old = 'results/lmarena_five_baselines_qwen'
    rows = read_jsonl(old + '/shared/rows.jsonl')
    warm, test = ([r for r in rows if r['split'] == split] for split in ['warmup', 'test'])
    assert (len(warm), len(test)) == (250, 2000)
    assert len({r['row_id'] for r in rows}) == len(rows)
    for r in rows:
        actual = by_id[r['row_id']]
        assert actual['prompt'] == r['query'] and actual['ID_Set'] == r['class_id']
    raw_cross_candidates = sum(t['class_id'] != w['class_id'] and t['query'] == w['query'] for t in test for w in warm)
    assert raw_cross_candidates == 0

    history = []
    summaries = {}
    for method, label in [('gptcache', 'GPTCache'), ('gencache', 'GenCache'), ('cortex', 'Cortex'), ('krites', 'Krites'), ('vcache', 'vCache')]:
        path = f'{old}/{method}/summary.json'
        d = read_json(path)
        summaries[label] = d
        m = d['metrics']
        assert m['hits'] + m['misses'] == m['queries'] == 2000
        assert m['correct_hits'] + m['incorrect_hits'] == m['hits']
        note = '250 warm; fixed cache; source-class proxy, not answer validity'
        if method == 'gencache': note += '; no programs and zero hits'
        if method == 'vcache': note += '; no online feedback and zero hits'
        history.append([label, 'fixed-250', 250, 2000, m['hits'], m['correct_hits'], m['incorrect_hits'], note, path])

    attrpath = 'results/attrsc_lmarena/summary_qwen.json'
    attr = read_json(attrpath)
    m = attr['attrsc']
    assert m['hits'] == 1694 and m['incorrect_hits'] == 12
    history.append(['AttrSC', 'fixed-250-qwen', 250, 2000, m['hits'], m['correct_hits'], m['incorrect_hits'], 'Lookup-only; cached answer is str(class_id), not a substantive answer', attrpath])
    for method, label in [('gencache', 'GenCache'), ('vcache', 'vCache')]:
        path = f'results/lmarena_gencache_vcache_native_qwen/{method}/summary.json'
        d = read_json(path)
        m = d['metrics']
        note = ('1000 warm; 10 of 250 classes replaced; class inferred from nearest exemplar, not unique program-output origin'
                if method == 'gencache' else '250 warm; online feedback uses dataset ID_Set labels; protocol differs from fixed-cache runs')
        history.append([label, 'native', d['shared_manifest']['warmup_queries'], m['queries'], m['hits'], m['correct_hits'], m['incorrect_hits'], note, path])
    history.extend([[p, 'no-applicable-run-found', None, None, None, None, None, 'No applicable SemCacheLMArena cache evaluation found; Arena runs/training are not substitutes', None]
                    for p in ['Filtered GPTCache', 'MVR-Cache-online']])

    # Independent reconstruction of the deterministic GPTCache top-1 decisions.
    texts = read_json(old + '/shared/texts.json')
    positions = {t: i for i, t in enumerate(texts)}
    vp = ROOT / old / 'shared/vectors.npy'
    READ_PATHS.add(vp)
    vectors = np.load(vp, allow_pickle=False)
    wv = np.array([vectors[positions[r['query']]] for r in warm])
    tv = np.array([vectors[positions[r['query']]] for r in test])
    wv /= np.linalg.norm(wv, axis=1, keepdims=True) + 1e-9
    tv /= np.linalg.norm(tv, axis=1, keepdims=True) + 1e-9
    sim = tv @ wv.T
    best = sim.argmax(axis=1)
    hits = sim[np.arange(len(test)), best] >= .85
    correct = np.array([r['class_id'] == warm[i]['class_id'] for r, i in zip(test, best)])
    assert (int(hits.sum()), int((hits & correct).sum()), int((hits & ~correct).sum())) == (1778, 1766, 12)
    false_ids = {r['row_id'] for r, h, c in zip(test, hits, correct) if h and not c}
    assert false_ids == {e['row_id'] for e in summaries['GPTCache']['false_hit_examples']}
    assert false_ids == {e['row_id'] for e in summaries['Krites']['false_hit_examples']}
    assert false_ids == {e['row_id'] for e in attr['false_hit_examples'] if e['attrsc']['hit']}
    pair_rows = [[t['row_id'], warm[i]['row_id'], bool(h), float(sim[n,i]), t['class_id'], warm[i]['class_id'],
                  t['query'] == warm[i]['query']] for n, (t, i, h) in enumerate(zip(test, best, hits))]
    save_csv('gptcache_reconstructed_pairs.csv', ['target_id','source_id','hit','cosine','target_class','source_class','raw_same_text'], pair_rows)

    trace = read_jsonl('results/lmarena_gencache_vcache_native_qwen/vcache/online_trace.jsonl')
    assert len(trace) == 2000 and [r['row_id'] for r in trace] == [r['row_id'] for r in test]
    vhits = [r for r in trace if r['action'] == 'EXPLOIT']
    assert len(vhits) == 616
    assert all(r['class_id'] == r['nearest_class_id'] and r['correct_hit'] for r in vhits)

    # Existing workbook flags describe requests; they are NOT answer judgments.
    flags_path = ROOT / 'docs/bad_bench_data.xlsx'
    READ_PATHS.add(flags_path)
    flags_book = load_workbook(flags_path, read_only=True, data_only=True)
    flags = list(flags_book['Bad_Bench_Data'].values)[1:]
    flag_sets = {cat: {int(r[0]) for r in flags if r[2] == cat} for cat in ['D_方向反转','I_数字/列表漂移']}
    assert len(flags) == 2481
    flag_counts = []
    for cat, ids in flag_sets.items():
        assert all(i in by_id for i in ids)
        classes = {int(r[1]) for r in flags if r[2] == cat}
        count_g = sum(r['row_id'] in ids and bool(h) for r, h in zip(test, hits))
        count_v = sum(r['row_id'] in ids for r in vhits)
        flag_counts.append([cat, len(ids), len(classes), sum(r['row_id'] in ids for r in test), count_g, count_g/1778*100, count_v, count_v/616*100,
                            'Candidate prompt flag only; neither a complete slice nor actual-answer V/I/U'])
    flags_book.close()
    dataset_stats = [
        ['Dataset rows', len(data), 'Rows, not HIT events'], ['Source classes', 3500, 'ID_Set'],
        ['Cross-class raw-identical groups', len(cross_groups), 'All source rows; not per-policy exposure'],
        ['Rows in cross-class raw-identical groups', len(cross_ids), 'All source rows; not per-policy exposure'],
        ['Cross-class raw-identical unordered pairs', cross_pairs, 'Potential pairs; not realized HITs'],
        ['Cross-class raw-identical warm-test pairs in fixed-250', raw_cross_candidates, 'Full 250 x 2000 candidate grid'],
    ]

    hist_H = {'GPTCache':1778, 'Cortex':1423, 'Krites':1778, 'vCache':616, 'AttrSC':1694}
    result_rows, historical_rows, cell_audit = [], [], []
    for policy, sl in expected_keys:
        result_rows.append([policy, sl] + [None]*6)
        value = 0.0 if sl == 'Cross-class duplicate' and policy in hist_H else None
        historical_rows.append([policy, sl, value, None, None, None, None, None])
        for field in HEADERS[2:]:
            available = value if field == 'Exposure (%)' else None
            if field in ['Invalid','Valid','Unresolved']:
                reason = 'No applicable independent challenge-sample human answer verdicts; unreviewed is not Unresolved or zero.'
            elif field.startswith('CI'):
                reason = 'No Fig. 5 probability-sample inclusion probabilities / cluster replicate design found; historical census has no inferred CI.'
            elif policy in ['Filtered GPTCache','MVR-Cache-online']:
                reason = 'No applicable historical SemCacheLMArena cache trace found.'
            elif sl != 'Cross-class duplicate':
                reason = 'No complete pair-level slice classification. Existing direction / numeric-list flags are not this slice.'
            elif policy == 'GenCache':
                reason = 'Initial run H=0 (Exposure undefined); native program-output run lacks unique auditable source origin.'
            else:
                reason = 'Historical census 0/H only. Fixed warm/test slice or class-feedback run differs from planned Fig. 5 population and protocol.'
            cell_audit.append([policy, sl, field, None, available, 'HISTORICAL_ONLY' if available is not None else 'MISSING_OR_UNDEFINED', reason])

    explanation = [
        ['结论', '正式Results的144个统计单元均未达到原Fig.5口径；Historical_exposure填入5个可验证历史普查点值。'],
        ['历史Exposure定义', '跨类同文HIT = target prompt与所选源prompt原文完全相同且ID_Set不同；分母为该历史run全部HIT。不是“target属于全数据集重复组”的比例。'],
        ['历史值边界', 'GPTCache/Cortex/Krites/AttrSC为250 warm、2000 test、seed42。vCache为有ID_Set反馈的native run，不是同协议横向比较。均不能外推到63796行完整数据集。'],
        ['AttrSC', '旧评估缓存的answer=str(class_id)，仅验证lookup，不能据此审核真实答案。'],
        ['GenCache', 'fixed-250 H=0，Exposure无定义；native H=346，但nearest exemplar class不等于生成程序答案的唯一来源。'],
        ['人工标签', '没有适用的独立挑战样本人工V/I/U。未审核不可记Unresolved，缺数据不可填0。当前Terra协议即使产出也属于AI参考，不是人工金标准。'],
        ['角色/数量', 'D_方向反转是电车驶向/驶离，非角色互换；I_数字/列表漂移是候选请求标记，非完整pair标签。'],
        ['置信区间', '没有Fig.5抽样设计，全部留空。没有用普通二项区间或三次seed标准差伪造CI。'],
        ['工作负载', '排除AnswerReuse-Arena校准/test及SemBenchmarkCombo的3500 singleton LM Arena子集。'],
        ['原始文件', '不覆盖源工作簿、历史summary或实验产物。Results保留原表结构，Historical_exposure不可无说明替换正式图。'],
        ['计算范围', '仅读取旧结果、连接ID、复算保存向量的GPTCache决策；没有新模型调用或新缓存实验。'],
    ]
    tables = [
        ('Results', HEADERS, result_rows, 'fig5_formal.csv'),
        ('Historical_exposure', HEADERS, historical_rows, 'fig5_historical_exposure.csv'),
        ('Cell_audit', ['Policy','Slice','Statistic','Formal_value','Historical_value','Status','Reason'], cell_audit, 'fig5_cell_audit.csv'),
        ('Historical_runs', ['Policy','Run','Warmup_N','Test_N','HITs','Class_proxy_positive','Class_proxy_negative','Scope_notes','Source'], history, 'historical_runs.csv'),
        ('Dataset_checks', ['Statistic','Value','Scope'], dataset_stats, 'dataset_checks.csv'),
        ('Candidate_flags', ['Prompt_flag','Dataset_flagged_rows','Dataset_flagged_classes','Test_flagged_requests','GPTCache_flagged_HIT_requests','GPTCache_flagged_share_pct','vCache_native_flagged_HIT_requests','vCache_native_flagged_share_pct','Caveat'], flag_counts, 'candidate_flags.csv'),
        ('说明', ['Item','Description'], explanation, 'readme.csv'),
    ]
    provenance = []
    for p in sorted(READ_PATHS):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        provenance.append([str(p), p.stat().st_size, digest, 'Read and hashed in this audit'])
    identity = read_json('results/attrsc_lmarena_paper_v1/semcache-input-identity.json')
    provenance.append([str(source), source.stat().st_size, identity['file']['sha256'], 'SHA-256 from archived identity manifest; projected rows/text checked here, not whole-file rehashed'])
    tables.append(('Provenance', ['Source','Bytes','SHA256','Verification'], provenance, 'provenance.csv'))

    book = Workbook()
    book.remove(book.active)
    for name, cols, records, filename in tables:
        save_csv(filename, cols, records)
        ws = book.create_sheet(name)
        ws.append(cols)
        for row in records: ws.append(row)
        ws.freeze_panes = 'C2' if name in ['Results','Historical_exposure','Cell_audit'] else 'A2'
        ws.auto_filter.ref = ws.dimensions
        for c in ws[1]:
            c.font = Font(bold=True, color='FFFFFF')
            c.fill = PatternFill('solid', fgColor='17365D')
            c.alignment = Alignment(wrap_text=True)
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(vertical='top', wrap_text=True)
                if c.row % 2 == 0: c.fill = PatternFill('solid', fgColor='F0F4F8')
                if isinstance(c.value, float): c.number_format = '0.0000'
        for i, col in enumerate(cols,1):
            ws.column_dimensions[get_column_letter(i)].width = 70 if col in ['Reason','Description','Scope_notes','Source','Caveat'] else min(40,max(20,len(col)+2))
    for i, (policy, sl) in enumerate(expected_keys,2):
        for j, field in enumerate(HEADERS[2:],3):
            record = cell_audit[(i-2)*6+j-3]
            book['Results'].cell(i,j).comment = Comment(record[-1], 'Data audit')
        if book['Historical_exposure'].cell(i,3).value is not None:
            book['Historical_exposure'].cell(i,3).comment = Comment(f'Historical census only: 0/{hist_H[policy]}. See 说明 and Historical_runs. No independent human verdicts.', 'Data audit')
    output = OUT / 'Fig5_data_audit.xlsx'
    book.save(output)
    checked = load_workbook(output, data_only=True, read_only=True)
    assert checked['Results'].max_row == checked['Historical_exposure'].max_row == 25
    assert sum(c.value is not None for row in checked['Results'].iter_rows(min_row=2,min_col=3,max_col=8) for c in row) == 0
    assert sum(c.value is not None for row in checked['Historical_exposure'].iter_rows(min_row=2,min_col=3,max_col=8) for c in row) == 5
    assert checked['Cell_audit'].max_row == 145
    checked.close()
    summary = {
        'created_at_hkt': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'source_thread': '01a1b9df-0279-7742-8987-a210cd164220',
        'formal_numeric_cells_filled': 0, 'historical_numeric_cells_filled': 5,
        'numeric_cells_audited': 144, 'rows': 24, 'new_model_calls': 0,
        'dataset_rows': 63796, 'dataset_classes': 3500,
        'cross_class_exact_groups': 339, 'cross_class_exact_rows':1236, 'cross_class_exact_unordered_pairs':2525,
        'fixed_slice_cross_class_exact_candidate_pairs': 0,
        'historical_exact_hit_denominators':hist_H,
        'gptcache_reconstruction': {'H':1778,'class_positive':1766,'class_negative':12},
        'candidate_flags': [dict(zip(tables[5][1],r)) for r in flag_counts],
        'checks_passed': ['template_24_rows_144_blank_cells','dataset_identity_and_unique_ids','raw_exact_groups_recomputed','warm_test_ids_and_text_match','all_raw_cross_class_candidates_checked','gptcache_metrics_reproduced','all_12_false_hit_ids_match','vcache_complete_trace_reconciled','export_reopened_and_144_cell_audit_checked'],
    }
    (OUT/'validation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
