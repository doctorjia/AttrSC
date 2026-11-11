#!/usr/bin/env python3
"""Finish local pilot diagnostics, audit exports, judge costing and budget artifacts.

May wait for the serial pilot supervisor. It has no formal-run or test-launch path.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_stream.checkpoint import atomic_json
from benchmarks.lmarena_paper.freeze import record, sha256
from scripts.pilot_attrsc_lmarena_paper import METHODS, lines, measured_child, now, read, report
from scripts.budget_attrsc_lmarena_pilot import audit_export, budget


def write_report(args):
    result = budget(args.output, args.bundle)
    summary = read(args.output / 'pilot-summary.json')
    status = read(args.output / 'status.json')
    rows = []
    for method in METHODS:
        r = summary['methods'][method]
        usage = r.get('physical_llm_usage') or {}
        emb = r.get('physical_embedding_usage') or {}
        seconds = sum(s['wall_seconds'] for s in r.get('stage_receipts', []))
        rows.append(f"| {method} | {r['events']} | {r.get('hits', 'NA')} | {seconds/60:.1f} | "
                    f"{usage.get('calls', 'NA')} | {emb.get('calls', 'NA')} | {r.get('accounting_complete', False)} |")
    forecasts = [r for r in result['forecasts'] if 'campaign_hours_model' in r]
    model_hours = sum(r['campaign_hours_model'] for r in forecasts)
    storage = sum(r['campaign_storage_gib_planning'] for r in forecasts)
    complete = status['status'] == 'ENGINEERING_FINISHED'
    profile_status = '已完成' if (args.output / 'cache-size-profile.json').exists() else '尚未完成'
    design = read(args.output / 'audit/design.json') if (args.output / 'audit/design.json').exists() else {}
    extra = []
    for name in ('primary_judge', 'secondary_judge'):
        path = args.output / name / 'offline-cost.json'
        if path.exists():
            cost = read(path)
            extra.append(f"- {name}：{cost.get('calls', 0)} 次实际调用，"
                         f"{cost.get('input_tokens', 0) + cost.get('output_tokens', 0):,} token；"
                         f"unknown calls={cost.get('unknown_calls', 0)}。")
    stress = args.output / 'gencache-construction-stress/result.json'
    if stress.exists():
        cost = read(stress).get('physical_llm_usage') or {}
        extra.append(f"- GenCache 定向构建检查：{cost.get('calls', 0)} 次实际生成式调用，"
                     f"{cost.get('input_tokens', 0) + cost.get('output_tokens', 0):,} token。"
                     '该顺序按 calibration query 邻域定向选择，单独计费，不进入概率审计或总体调用率。')
    text = f'''# AnswerReuse-Arena calibration pilot 与预算

更新时间：{now()}。范围为八方法的 calibration 工程 pilot；正式 calibration、test 与 operating-point 选点均未启动。

工程状态：`{status['status']}`。{'八方法均完成 100、600、1,000 条的连续恢复检查。' if complete else '未完成的方法保留实际 cursor 与错误，不作为合格结果。'}

| 方法 | 已处理请求 | HIT | 含启动/验证/恢复的分钟数 | 生成式调用 | 答案 embedding 调用 | 账本完整 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
{chr(10).join(rows)}

三阶段使用 calibration seed 142 和注册参考配置。每阶段是同一流的续跑，不把前缀重复计作新请求。`INTERRUPTED` 表示到达工程 stop-after 并保存干净断点，不表示正式完整轨迹。pilot 不参与选点或论文结果。

校准集为 {result['n_calibration']:,} 请求，测试集为 {result['n_test']:,} 请求。K=12 对应 288 条、{result['K12']['calibration_events']:,} 个校准事件；主测试上限 72 条、{result['K12']['main_test_events_upper']:,} 个事件。同一校准轨迹服务三档 ε，不再乘三；共同 no-cache 测试基准为 102,090 个事件。

当前参考配置/seed 的工程外推：K=12 校准加主测试约 {model_hours:,.1f} 计算小时，存储规划约 {storage:,.1f} GiB。该值不是排期承诺，也不是置信区间；逐方法假设、外推倍率、局部 cache-size 线性模型与费用见 `budget.json` / `budget.csv`。存储包含两代 checkpoint、最终答案/资源导出和 30% 规划余量；没有复制原始数据。其余配置、重复启动校验、队列、故障重跑、离线 judge 与人审另计。缺测方法不能按零成本解释。

只读诊断状态：{profile_status}。设计在 calibration 构造的 all-admit 缓存上覆盖 100、1,000、4,000 和 8,542 个条目，记录 lookup、decomposition、RSS 与状态不变检查，完成文件为 `cache-size-profile.json`。它与流式轨迹分开；34,030 条目的测试规模仍未实测。冻结向量不含历史 query encoding 的部署延迟或费用，不能把该项算成零。

独立离线判定仅用于测量工程调用、格式失败与预算，使用同一份最多 64 个去重实际答案任务，不向策略回传。两模型均保留全部尝试与实际 usage；相同主 judge 与部分在线策略同模型，第二模型也不能替代人工金标准。

{chr(10).join(extra)}

## 人审预算与待办

已导出 {design.get('frame_tasks', 'NA')} 个去重任务的 pilot 抽样框、{design.get('sample_tasks', 'NA')} 个双人盲审任务，以及事件映射、每层 N/n 和真实联合纳入概率。相同任务跨来源层出现时 π=1−∏(1−n_s/N_s)。原始事件 exposure 与权重不去重。`audit/reviewer_a.jsonl`、`audit/reviewer_b.jsonl` 隐藏方法、模型 verdict 和 proxy；第三人仲裁，记录实际耗时、理由与证据。

尚未收到真实双人人审，因此 human-minus-judge 残差方差、source clustering 设计效应、配对质量精度与标注速度保持待测；正式联合 replicate weights 尚未注册。这些任务属于 pilot 抽样框，不能用于宣称测试总体精度。

- 规划尺度：p=1%、95% 区间半宽 0.5pp/0.3pp，独立 HIT 近似分别需 1,522 / 4,226 个；实际分层、成簇与差值校正另算。
- 配对质量半宽 0.5pp，在假设差值方差 .01/.05/.10 时约需 1,537 / 7,684 / 15,367 个独立配对。正式预算取风险与质量要求中较严格者，并考虑有限总体、任务复用、非响应与未决。
- 每 1,000 个唯一任务，双人各 1/2/4 分钟时需 33.3/66.7/133.3 人时；若假设 20% 分歧、仲裁每项 3 分钟，再加 10 人时。这些是情景假设，需用真实记录替换。
- 未提供机器与人工单价，货币预算保持待填；不得把缺少单价记为零费用。

## 正式启动条件

先复核全部 pilot 账本与方法路径覆盖，完成真实双人人审与精度预算、正式联合抽样/replicate 设计、独占延迟窗口和磁盘容量校验，再签发相匹配的 M2 acceptance。若资源不足，优先缩减可选扩展；必要时在正式选点前统一减少八方法候选数并重新注册，不能静默删除 baseline。当前 12 候选注册保持原样，尚未启动正式网格。

pilot 修复了 runner 将 HF blob 父目录误作 tokenizer 目录的问题，改为核验具名 snapshot 的冻结文件。原失败目录与 P0 注册保留；本轮新注册在当前目录 `registration.json`，不会接着写旧版本目录。embedding 服务显式使用 6389，generation 使用 6388。旧 streaming campaign 的暂停状态保留。

详细证据：`pilot-plan.json`、`service-preflight.json`、`pilot-summary.json`、各方法 `stop-*-receipt.json` / `stop-*-resources.jsonl`、原始 trace/checkpoint/usage、`audit/design.json`、`budget.json`、`completion-receipt.json`。OS/GPU 峰值是 2 秒采样观测，服务共享同一张 GPU，不将其表述为精确独占峰值。
'''
    (args.output / 'REPORT.md').write_text(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bundle', type=Path, default=ROOT / 'results/attrsc_lmarena_paper_v1/data')
    p.add_argument('--wait', action='store_true')
    args = p.parse_args()
    args.output = args.output.resolve()
    if args.wait:
        while read(args.output / 'status.json')['status'] == 'RUNNING':
            import psutil
            identity = read(args.output / 'pilot-supervisor.json')
            try:
                process = psutil.Process(identity['pid'])
                live = process.create_time() == identity['create_time'] and process.status() != 'zombie'
            except psutil.NoSuchProcess:
                live = False
            if not live:
                atomic_json(args.output / 'status.json', {'status': 'INCOMPLETE',
                    'error': 'pilot supervisor exited before finishing', 'at_hkt': now()})
                break
            time.sleep(10)
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1'}
    try:
        atomic_json(args.output / 'completion-status.json', {'status': 'DIAGNOSTICS_RUNNING', 'at_hkt': now()})
        # A restarted supervisor may encounter a later clean cursor while
        # checking an earlier receipt. Finish any clean, resumable prefix;
        # unknown billing/errors are never retried into an accepted result.
        for method in METHODS:
            directory = args.output / 'runs' / method
            result_path = directory / 'result.json'
            if not result_path.exists():
                continue
            current = read(result_path)
            if current.get('status') == 'INTERRUPTED' and current.get('accounting_complete') and current['cursor'] < 1000:
                command = list(read(directory / 'stop-100-receipt.json')['command'])
                command[command.index('--stop-after') + 1] = '1000'
                python_env = dict(env)
                if method == 'mvr_cache_online':
                    bge = Path('/root/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5')
                    python_env['BGE_MODEL_PATH'] = str(bge / 'snapshots' / (bge / 'refs/main').read_text().strip())
                receipt = measured_child(command, python_env, directory, 'stop-1000')
                if receipt['exit_code'] or not read(result_path).get('accounting_complete'):
                    raise RuntimeError(f'{method} clean-prefix continuation failed')
        states = [read(args.output / 'runs' / method / 'result.json') for method in METHODS]
        if all(r.get('cursor') == 1000 and r.get('accounting_complete') for r in states):
            atomic_json(args.output / 'status.json', {'status': 'ENGINEERING_FINISHED', 'at_hkt': now(),
                                                     'clean_prefix_reconciliation': True})
        report(args)
        gencache = read(args.output / 'runs/gencache/result.json')
        if not (gencache.get('diagnostics') or {}).get('codegen_calls'):
            receipt = measured_child([sys.executable, str(ROOT / 'scripts/stress_attrsc_gencache_calibration.py'),
                '--bundle', str(args.bundle), '--registration', str(args.output / 'registration.json'),
                '--output', str(args.output / 'gencache-construction-stress')], env,
                args.output / 'diagnostics', 'gencache-construction-stress')
            stress = args.output / 'gencache-construction-stress/result.json'
            if receipt['exit_code'] or not stress.exists() or not read(stress).get('accounting_complete'):
                raise RuntimeError('GenCache construction stress failed or has unknown physical usage')
        profile = args.output / 'cache-size-profile.json'
        if not profile.exists():
            receipt = measured_child([sys.executable, str(ROOT / 'scripts/profile_attrsc_calibration_cache.py'),
                '--bundle', str(args.bundle), '--output', str(profile)], env, args.output / 'diagnostics', 'cache-size')
            if receipt['exit_code']:
                raise RuntimeError('cache-size diagnostic failed; inspect diagnostics/cache-size.log')
        if not (args.output / 'audit').exists():
            audit_export(args.output, args.bundle)
        tasks = lines(args.output / 'audit/tasks.jsonl')
        rng = np.random.default_rng(20261105)
        indices = sorted(rng.choice(len(tasks), min(64, len(tasks)), replace=False).tolist())
        subset = args.output / 'judge-pilot-tasks.jsonl'
        subset.write_text(''.join(json.dumps(tasks[i], ensure_ascii=True) + '\n' for i in indices))
        atomic_json(args.output / 'judge-pilot-sample.json', {'kind': 'SRS of pilot audit union tasks for engineering costing',
                    'seed': 20261105, 'N': len(tasks), 'n': len(indices), 'indices': indices})
        from benchmarks.lmarena_paper.cli import frozen_tokenizer_directory
        for judge, port, tokenizer in [('primary_judge', 6388, frozen_tokenizer_directory(args.bundle)),
                                       ('secondary_judge', 6390, ROOT / 'cache/llama31_pilot_tokenizer')]:
            receipt = measured_child([sys.executable, str(ROOT / 'scripts/run_attrsc_lmarena_paper.py'),
                '--bundle', str(args.bundle), 'judge', '--tasks', str(subset), '--output', str(args.output / judge),
                '--judge', judge, '--url', f'http://127.0.0.1:{port}', '--tokenizer-dir', str(tokenizer)],
                env, args.output / 'diagnostics', judge)
            if receipt['exit_code']:
                raise RuntimeError(f'{judge} failed; inspect diagnostic log')
            if read(args.output / judge / 'offline-cost.json').get('unknown_calls', 0):
                raise RuntimeError(f'{judge} has unknown physical billing')
        old = read(ROOT / 'analysis/attrsc_lmarena_paper_v1/p0_runtime_receipt.json')
        for path, expected in old['validation']['old_pause_sha256'].items():
            if sha256(ROOT / path) != expected:
                raise RuntimeError('historical pause controls changed during pilot')
        write_report(args)
        files = [record(p) for p in sorted(args.output.rglob('*')) if p.is_file()
                 and p.name in ('pilot-plan.json', 'pilot-summary.json', 'budget.json', 'REPORT.md',
                                'cache-size-profile.json', 'offline-cost.json', 'design.json')]
        atomic_json(args.output / 'completion-receipt.json', {'status': 'ENGINEERING_ARTIFACTS_WRITTEN', 'at_hkt': now(),
                    'formal_calibration_started': False, 'formal_test_started': False,
                    'human_precision_budget_status': 'PENDING_REAL_BLIND_REVIEWS',
                    'old_pause_controls_unchanged': True, 'files': files})
        complete = read(args.output / 'status.json')['status'] == 'ENGINEERING_FINISHED' and all(
            r.get('accounting_complete') for r in read(args.output / 'pilot-summary.json')['methods'].values())
        atomic_json(args.output / 'completion-status.json', {'status': 'ENGINEERING_FINISHED_HUMANS_PENDING' if complete else 'INCOMPLETE',
                                                          'at_hkt': now()})
    except Exception as exc:
        write_report(args)
        atomic_json(args.output / 'completion-status.json', {'status': 'INCOMPLETE', 'error': str(exc), 'at_hkt': now()})
        raise


if __name__ == '__main__':
    main()
