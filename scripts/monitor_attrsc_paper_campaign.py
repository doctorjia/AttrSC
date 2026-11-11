#!/usr/bin/env python3
"""Persist a progress table and wake the existing Codex chat every 30 minutes."""
from __future__ import annotations
import argparse
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import socket
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_stream.checkpoint import atomic_json
from benchmarks.lmarena_paper.contracts import content_id


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong'))


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def count(path):
    if not path.exists():
        return 0
    with path.open() as handle:
        return sum(line.endswith('\n') for line in handle)


METHOD_LABELS = {'gptcache': 'GPTCache', 'filtered_gptcache': 'Filtered GPTCache',
    'gencache': 'GenCache', 'cortex': 'Cortex', 'krites': 'Krites',
    'vcache': 'Reference vCache', 'mvr_cache_online': 'MVR-Cache-online', 'attrsc': 'AttrSC'}
CALIBRATION_EVENTS = 8542


def calibration_progress(root, extra):
    queue = read(root / extra['prepared_calibration_queue'], {}) if extra.get('prepared_calibration_queue') else {}
    controller = root / extra['m3_controller_directory'] if extra.get('m3_controller_directory') else None
    current = read(controller / 'current-job.json', {}) if controller else {}
    state = read(controller / 'status.json', {}) if controller else {}
    methods = {}
    for job in queue.get('jobs', []):
        method = job['method']
        stats = methods.setdefault(method, {'planned': 0, 'completed': 0, 'events': 0, 'current': '排队'})
        stats['planned'] += 1
        path = Path(job['output'])
        result = read(path / 'result.json', {})
        complete = result.get('status') == 'COMPLETE' and result.get('accounting_complete') is True \
            and result.get('cursor') == result.get('expected_requests') == CALIBRATION_EVENTS
        checkpoint = read(path / 'checkpoints/current.json', {}) if not complete else {}
        cursor = int(checkpoint['generation'].split('-')[1]) if checkpoint else result.get('cursor', 0)
        cursor = cursor if type(cursor) is int and 0 <= cursor <= CALIBRATION_EVENTS else 0
        stats['completed'] += int(complete)
        stats['events'] += cursor
        same_job = all(current.get(k) == job.get(k) for k in ('method', 'config_id', 'seed'))
        if same_job and state.get('status') in {'RUNNING', 'INCOMPLETE'} and not complete:
            stats['current'] = f'seed={job["seed"]}，配置 {job["config_id"]}；{cursor:,}/{CALIBRATION_EVENTS:,}（{cursor/CALIBRATION_EVENTS:.1%}）'
            if state.get('status') == 'INCOMPLETE':
                stats['current'] += '；INCOMPLETE，待修复'
        elif result.get('status') in {'INCOMPLETE', 'INTERRUPTED'} and not complete and stats['current'] == '排队':
            stats['current'] = f'断点 {cursor:,}/{CALIBRATION_EVENTS:,}；等待恢复'
    return methods


def markdown_rows(rows):
    return '\n'.join('| ' + ' | '.join(str(x).replace('|', '/') for x in row) + ' |' for row in rows) + '\n'


def table(root):
    active = read(root / 'active-pilot.json', {})
    pilot = root / active.get('terra_directory', 'pilot_139')
    judge_dir = root / active.get('local_judges_directory', 'pilot_139')
    progress = read(pilot / 'progress.json', {})
    roles = progress.get('roles', {})
    # Count committed files even when the first A/B pair has not finished yet.
    for role in ('A', 'B', 'C_initial', 'C_final'):
        roles[role] = len(list((pilot / 'audit' / role).glob('*.json')))
    finals = len(list((pilot / 'audit/final').glob('*.json')))
    primary = count(judge_dir / 'primary_judge/judgments.jsonl')
    secondary = count(judge_dir / 'secondary_judge/judgments.jsonl')
    acceptance = read(root / 'm2-acceptance.json', {})
    accepted = acceptance.get('status') == 'ACCEPTED' \
        and content_id({k: v for k, v in acceptance.items() if k != 'acceptance_id'}) == acceptance.get('acceptance_id') \
        and len(acceptance.get('methods', {})) == 8 \
        and all(m.get('status') == 'ACCEPTED' for m in acceptance['methods'].values())
    readiness = read(root / 'm2-readiness.json', {}).get('checks', {})
    ready_count = sum(v.get('status') == 'VERIFIED' for v in readiness.values())
    m2_detail = '验收通过' if accepted else f'{ready_count}/{len(readiness)} 项证据核验；等待剩余项' if readiness else '须核验 AI pilot、Unicode 全流、恢复、预算与来源'
    rows = [
        ('M0/M1 数据、来源划分与顺序冻结', '完成', '42,572 合格请求；calibration 8,542 / test 34,030'),
        ('八方法既有工程 pilot', '完成', '8/8 方法，各 1,000 事件（历史工程证据）'),
        ('新版 Terra 隔离与注册', '完成' if (pilot / 'registration.json').exists() else '未完成', '139 任务；A/B 隔离；C 先独立初判'),
        ('Terra A 初审', '完成' if roles['A'] == 139 else '未完成', f"{roles['A']}/139"),
        ('Terra B 初审', '完成' if roles['B'] == 139 else '未完成', f"{roles['B']}/139"),
        ('Terra C 仲裁/抽查', '未完成' if finals < 139 else '完成', f"独立初判 {roles['C_initial']}；仲裁 {roles['C_final']}；按 A/B 结果路由"),
        ('Terra 最终标签', '完成' if finals == 139 else '未完成', f'{finals}/139（{finals/139:.1%}）'),
        ('同样本 Qwen / Llama 评分', '完成' if primary == secondary == 139 else '未完成', f'Qwen {primary}/139；Llama {secondary}/139'),
        ('新版 M2 验收', '完成' if accepted else '未完成', m2_detail),
        ('E1 正式校准', '未完成', '0/288 轨迹；M2 通过后启动'),
        ('E2 主测试 / E5 属性 / E7 反馈', '未完成', '等待校准选点与 test 审核预算冻结'),
        ('E3/E4/E8/E9 与论文表图', '未完成', '待核心前置验收后推进')]
    extra = read(root / 'campaign-stages.json')
    if extra and extra.get('m2_engineering_directory'):
        engineering = root / extra['m2_engineering_directory']
        state = read(engineering / 'status.json', {})
        checkpoint = read(engineering / 'fullflow-gptcache/checkpoints/current.json', {})
        committed = int(checkpoint['generation'].split('-')[1]) if checkpoint else 0
        rows.insert(9, ('完整校准流工程验收', '完成' if state.get('status') == 'ENGINEERING_COMPLETE' else '未完成',
                       f'{committed}/8,542；{state.get("stage", state.get("status", "排队"))}'))
        native = read(engineering / 'diagnostics/native-mvr-receipt.json', {})
        rows.insert(10, ('新版 MVR 原生 GPU 训练/恢复验收', '完成' if native.get('exit_code') == 0 else '未完成',
                        '通过' if native.get('exit_code') == 0 else '等待/运行中'))
    if extra and extra.get('m2_live_probes_directory'):
        probes = root / extra['m2_live_probes_directory']
        state = read(probes / 'status.json', {})
        completed = int(state.get('completed_methods', 0))
        detail = f'{completed}/8 方法；50→100 条恢复与实际计费'
        if state.get('method'):
            events = count(probes / 'runs' / state['method'] / 'trace.jsonl')
            detail += f'；{state["method"]} {events}/{state.get("stop", 100)}'
        elif state.get('stage'):
            detail += '；' + state['stage']
        rows.insert(11, ('新版八方法真实服务验收', '完成' if state.get('status') == 'LIVE_PROBES_COMPLETE' else '未完成', detail))
    if extra and extra.get('m2_verifier_branches_directory'):
        branches = root / extra['m2_verifier_branches_directory']
        state = read(branches / 'status.json', {})
        done = state.get('status') == 'VERIFIER_BRANCHES_COMPLETE'
        calls = {m: read(branches / m / 'branch-receipt.json', {}).get('physical_llm_usage', {}).get('calls', 0)
                 for m in ('cortex', 'krites')}
        detail = f'Cortex {calls["cortex"]} 次；Krites {calls["krites"]} 次；实际验证调用'
        if not done:
            detail += '；' + state.get('method', state.get('stage', '排队'))
        rows.insert(12, ('Cortex/Krites 验证分支补验', '完成' if done else '未完成', detail))
    if extra and extra.get('prepared_calibration_queue'):
        queue = read(root / extra['prepared_calibration_queue'], {})
        jobs = queue.get('jobs', [])
        completed = sum(result.get('status') == 'COMPLETE' and result.get('accounting_complete') is True
                        for result in (read(Path(job['output']) / 'result.json', {}) for job in jobs))
        active = extra.get('formal_calibration_started') is True
        detail = f'{completed}/{len(jobs)} 原始轨迹；' + ('正式运行中' if active else '队列已准备；M2 通过后启动')
        controller = root / extra['m3_controller_directory'] if extra.get('m3_controller_directory') else None
        if controller:
            state = read(controller / 'status.json', {})
            current = read(controller / 'current-job.json', {})
            if state.get('status') == 'WAITING_M2_ACCEPTANCE':
                detail += '；nohup 控制器等待验收'
            elif state.get('status') == 'RUNNING' and current:
                path = Path(current['output'])
                result = read(path / 'result.json', {})
                checkpoint = read(path / 'checkpoints/current.json', {})
                cursor = int(checkpoint['generation'].split('-')[1]) if checkpoint else result.get('cursor', 0)
                detail += f'；{current["method"]} seed={current["seed"]} 已提交 {cursor}/8,542'
            elif state.get('status') == 'RAW_CALIBRATION_COMPLETE':
                detail += '；原始轨迹齐全，等待审核与选点'
            elif state.get('status') == 'INCOMPLETE':
                detail += '；控制器 INCOMPLETE，待修复'
        selected = extra.get('calibration_selection_complete') is True
        rows = [(label, '完成' if completed == len(jobs) and jobs and selected else '未完成', detail)
                if label == 'E1 正式校准' else (label, status, value) for label, status, value in rows]
    if extra and extra.get('m3_audit_pool_directory'):
        pool = read(root / extra['m3_audit_pool_directory'] / 'status.json', {})
        detail = f'{pool.get("unique_tasks", 0):,} 唯一任务；{pool.get("committed_formal_events", 0):,} 已提交事件；未冻结审核设计'
        if not pool:
            detail = '冻结数据预检/加载中；尚未冻结审核设计'
        rows.insert(next(i for i, row in enumerate(rows) if row[0] == 'E2 主测试 / E5 属性 / E7 反馈'),
                    ('正式校准审核任务池', '完成' if pool.get('status') == 'RAW_FRAME_COMPLETE_NOT_AUDIT_REGISTERED' else '未完成', detail))
    if extra and 'rows' in extra:
        # A later stage owner can provide measured rows without changing monitor code.
        rows = [tuple(row) for row in extra['rows']]
    methods = calibration_progress(root, extra or {})
    # Completed work remains in its evidence files; recurring reports show only
    # unfinished work. E1 raw runs get their own method table below.
    rows = [(label, status, detail) for label, status, detail in rows if status != '完成']
    if methods:
        rows = [('E1 审核与选点', status, '正式审核设计、预算与校准选点待完成')
                if label == 'E1 正式校准' else (label, status, detail)
                for label, status, detail in rows]
    text = f'实验进度（香港时间 {now():%Y-%m-%d %H:%M:%S}）\n'
    if rows:
        text += '\n未完成阶段\n\n| 实验/阶段 | 完成/未完成 | 进度 |\n|---|---|---|\n'
        text += markdown_rows(rows)
    method_rows = []
    for method in METHOD_LABELS:
        stats = methods.get(method)
        if not stats or stats['completed'] == stats['planned']:
            continue
        expected = stats['planned'] * CALIBRATION_EVENTS
        method_rows.append((METHOD_LABELS[method], '未完成', f'{stats["completed"]}/{stats["planned"]}',
            f'{stats["events"]:,}/{expected:,}（{stats["events"]/expected:.2%}）', stats['current']))
    if method_rows:
        completed = sum(s['completed'] for s in methods.values())
        planned = sum(s['planned'] for s in methods.values())
        text += f'\nE1 正式校准：各方法原始轨迹（合计 {completed}/{planned}）\n\n'
        text += '| 方法 | 完成/未完成 | 完整轨迹 | 累计事件进度 | 当前轨迹 |\n|---|---|---|---|---|\n'
        text += markdown_rows(method_rows)
        text += '\n原始轨迹完成后仍需独立审核与校准选点；各方法完整原始轨迹全部完成后将从本表隐藏。\n'
    status = read(pilot / 'status.json', {})
    if status.get('error'):
        text += '\n当前错误：' + status['error'] + '\n'
    for key in ('m2_engineering_directory', 'm2_live_probes_directory', 'm2_verifier_branches_directory',
                'm2_finalizer_directory', 'm3_controller_directory', 'm3_audit_pool_directory'):
        if extra and extra.get(key):
            state = read(root / extra[key] / 'status.json', {})
            if state.get('error'):
                text += f'\n{key} 当前错误：{state["error"]}\n'
    if progress.get('physical_token_usage') and finals < 139:
        text += '\nTerra 已记录用量：' + json.dumps(progress['physical_token_usage'], ensure_ascii=False) + '；货币费用未暴露时保留缺测。\n'
    (root / 'PROGRESS.md').write_text(text)
    reports = root / 'progress_reports'
    reports.mkdir(exist_ok=True)
    (reports / (now().strftime('%Y%m%d_%H%M%S') + '.md')).write_text(text)
    return text


class ChatClient:
    def __init__(self, path):
        import websocket
        sock = socket.socket(socket.AF_UNIX)
        sock.settimeout(20)
        sock.connect(str(path))
        self.ws = websocket.create_connection('ws://localhost/', socket=sock, timeout=20, suppress_origin=True)
        self.next_id = 0
        self.call('initialize', {'clientInfo': {'name': 'attrsc-progress-monitor', 'version': '1.0'},
                                'capabilities': {'experimentalApi': True}})
        self.ws.send(json.dumps({'method': 'initialized'}))

    def call(self, method, params):
        self.next_id += 1
        request_id = self.next_id
        self.ws.send(json.dumps({'id': request_id, 'method': method, 'params': params}))
        while True:
            message = json.loads(self.ws.recv())
            if message.get('id') == request_id:
                if 'error' in message:
                    raise RuntimeError(message['error'])
                return message['result']

    def close(self):
        self.ws.close()


def notify(args, message, *, probe=False):
    client = ChatClient(args.socket)
    try:
        status = client.call('thread/read', {'threadId': args.thread, 'includeTurns': False})['thread']['status']
        if probe:
            return {'probe': 'OK', 'status': status}
        if status['type'] == 'active':
            return {'deferred': 'chat active; retry without steering current user work'}
        extra = read(args.output / 'campaign-stages.json', {})
        method_scope = ('六个 baseline 与 AttrSC（暂时排除 GenCache）' if extra.get('active_scope_amendment')
                        else '七个 baseline 与 AttrSC')
        scope_note = (f"当前执行范围修订：{extra['active_scope_amendment']}；活动队列：{extra['prepared_calibration_queue']}。"
            '按七方法/252条校准轨迹核验；GenCache 的旧断点和费用保留在排除记录中，不恢复其 worker 或旧 controller。'
            '已有两条完整正式轨迹须按 carry-forward 来源验证，不冒充本次新执行。' if extra.get('active_scope_amendment') else '')
        prompt = ('这是用户已授权的每30分钟实验巡检触发，继续本聊天的原任务。先按下表向用户报告最新核实的进度，'
            '仅输出未完成项目，已完成的阶段、pilot、验收及其历史用量不要重复列出。'
            f'E1 原始轨迹用单独表格按{method_scope}展开，列出每方法完整轨迹数、累计事件进度和当前轨迹；'
            '完整原始轨迹已经全部完成的方法不再重复列出，审核与选点未完成时仍需在未完成阶段中保留。'
            '检查 nohup 进程、日志、账本和错误，常规实验工程错误自行修复并验证后恢复。'
            '若需要修改 AttrSC 方法（gate、阈值规则、属性提取语义、admission、compose 或学习规则），'
            '先提出具体补丁与影响等待用户确认，不自动修改方法。'
            '继续依照 docs/experiments/experiment-plan-linux.md 和 Terra AI 审核协议完成 M2→M3→核心实验；'
            '不得伪造 acceptance、越过未完成验收、复用旧前缀冒充正式结果、修改测试参数或恢复旧暂停 campaign。'
            '本轮结束前更新 campaign-stages.json（若阶段推进），保留当前 monitor 每30分钟触发。'
            '若全部实验实际完成，写 campaign-completion.json 的 complete=true 让 monitor 停止。'
            f'实验根目录：{args.output.resolve()}。{scope_note}\n\n' + message)
        result = client.call('turn/start', {'threadId': args.thread,
            'input': [{'type': 'text', 'text': prompt}], 'turnTrigger': 'scheduled_experiment_progress'})
        return {'delivered': True, 'turn_id': result['turn']['id']}
    finally:
        client.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--thread', required=True)
    p.add_argument('--socket', type=Path, default=Path('/root/.codex/app-server-control/app-server-control.sock'))
    p.add_argument('--interval', type=int, default=1800)
    p.add_argument('--once', action='store_true')
    p.add_argument('--probe', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.probe:
        print(json.dumps(notify(args, '', probe=True)))
        return
    if args.once:
        print(table(args.output))
        return
    lock = (args.output / 'monitor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = read(args.output / 'monitor.json', {})
    next_due = now() + timedelta(seconds=args.interval)
    if previous.get('thread_id') == args.thread and previous.get('interval_seconds') == args.interval:
        next_due = datetime.fromisoformat(previous['next_due_at_hkt'])
    identity = {'pid': os.getpid(), 'thread_id': args.thread, 'interval_seconds': args.interval,
                'started_at_hkt': now().isoformat(), 'next_due_at_hkt': next_due.isoformat()}
    atomic_json(args.output / 'monitor.json', identity)
    due = time.monotonic() + max(0, (next_due - now()).total_seconds())
    while not (args.output / 'STOP_MONITOR').exists():
        complete = read(args.output / 'campaign-completion.json', {}).get('complete') is True
        if time.monotonic() >= due or complete:
            message = table(args.output)
            try:
                receipt = notify(args, message)
                print(json.dumps({'at_hkt': now().isoformat(), **receipt}), flush=True)
                atomic_json(args.output / 'last-delivery.json', {'at_hkt': now().isoformat(), **receipt})
                if receipt.get('delivered'):
                    if complete:
                        break
                    due += args.interval
                    if due < time.monotonic():
                        due = time.monotonic() + args.interval
                    identity['next_due_at_hkt'] = (now() + timedelta(seconds=max(0, due - time.monotonic()))).isoformat()
                    atomic_json(args.output / 'monitor.json', identity)
            except Exception as error:
                print(json.dumps({'at_hkt': now().isoformat(), 'delivery_error': str(error)}), flush=True)
        time.sleep(min(30, max(1, due - time.monotonic())))


if __name__ == '__main__':
    main()
