#!/usr/bin/env python3
"""Read-only experiment health sampling and periodic reports to an existing chat.

Writes only its own monitoring directory. Never starts, stops, or repairs an
experiment. A successful delivery means the chat accepted the report request.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.monitor_attrsc_paper_campaign import ChatClient, METHOD_LABELS


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong'))


def read(path, errors):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        errors.append(f'{path}: {error}')
        return {}


def safe_count(value):
    return value if type(value) is int and value >= 0 else 0


def collect(root, previous=None):
    errors = []
    status = read(root / 'status.json', errors)
    stages = read(root / 'campaign-stages.json', errors)
    plan_name = status.get('restart_plan', 'restart-plan-active8-v2.json')
    plan = read(root / plan_name, errors)
    if not plan.get('jobs'):
        errors.append('active plan has no jobs; progress denominator unavailable')
    methods = {}
    current_jobs = []
    expected = plan.get('workload', {}).get('calibration_requests_per_trajectory', 8542)
    for job in plan.get('jobs', []):
        method = methods.setdefault(job['method'], {'planned': 0, 'complete': 0,
                                                   'requests': 0, 'partial': 0})
        method['planned'] += 1
        directory = Path(job['output'])
        result = read(directory / 'result.json', errors)
        cursor = safe_count(result.get('cursor'))
        complete = (result.get('status') == 'COMPLETE'
                    and result.get('accounting_complete') is True
                    and cursor == result.get('expected_requests') == expected)
        checkpoint = read(directory / 'checkpoints/current.json', errors) if not complete else {}
        generation = checkpoint.get('generation', '')
        try:
            cursor = max(cursor, int(generation.split('-')[1])) if generation else cursor
        except (IndexError, ValueError):
            errors.append(f'invalid checkpoint generation: {directory}')
        if not 0 <= cursor <= expected:
            errors.append(f'invalid request cursor: {directory}')
            cursor, complete = 0, False
        method['requests'] += cursor
        method['complete'] += int(complete)
        method['partial'] += int(bool(cursor) and not complete)
        if not complete and (cursor or result):
            current_jobs.append({'method': job['method'], 'config_id': job['config_id'],
                                 'seed': job['seed'], 'cursor': cursor,
                                 'status': result.get('status', 'CHECKPOINT_ONLY')})
    processes = []
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = [item.decode() for item in path.read_bytes().split(b'\0') if item]
            if not args or 'python' not in Path(args[0]).name:
                continue
            if not any('run_attrsc_' in Path(arg).name for arg in args[1:3]):
                continue
            if not any(arg == str(root) or arg.startswith(str(root) + '/') for arg in args):
                continue
            processes.append({'pid': int(path.parent.name), 'command': args})
        except (OSError, UnicodeDecodeError):
            continue
    memory = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in {'MemTotal', 'MemAvailable'}:
            memory[key] = int(value.split()[0]) * 1024
    disk = shutil.disk_usage(root)
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu',
                              '--format=csv,noheader,nounits'], capture_output=True,
                             text=True, timeout=15)
        gpu_status = {'ok': gpu.returncode == 0, 'detail':
                      (gpu.stdout if gpu.returncode == 0 else gpu.stderr or gpu.stdout).strip()[:700]}
    except (OSError, subprocess.TimeoutExpired) as error:
        gpu_status = {'ok': False, 'detail': str(error)}
    timestamp = now()
    requests = sum(item['requests'] for item in methods.values())
    rate = None
    if previous and previous.get('plan_id') == plan.get('plan_id'):
        seconds = (timestamp - datetime.fromisoformat(previous['at_hkt'])).total_seconds()
        delta = requests - previous.get('requests', 0)
        if seconds > 0 and delta >= 0:
            rate = delta / seconds
    completion = read(root / 'campaign-completion.json', errors)
    return {'at_hkt': timestamp.isoformat(), 'root': str(root), 'plan_id': plan.get('plan_id'),
            'status': status.get('status', 'UNKNOWN'),
            'stage': stages.get('stage', status.get('status', 'UNKNOWN')),
            'formal_runs_started': status.get('formal_runs_started', False),
            'calibration_budget_status': status.get('calibration_budget_status', 'UNKNOWN'),
            'm2_acceptance_issued': status.get('m2_acceptance_issued', False),
            'methods': methods, 'requests_per_trajectory': expected, 'requests': requests,
            'recent_requests_per_second': rate, 'current_jobs': current_jobs,
            'experiment_processes': processes, 'gpu': gpu_status, 'memory': memory,
            'disk': {'total': disk.total, 'free': disk.free},
            'load_average': list(os.getloadavg()), 'errors': errors,
            'complete': completion.get('complete') is True}


def table(snapshot):
    def row(*values):
        return '| ' + ' | '.join(str(value).replace('|', '/').replace('\n', ' ') for value in values) + ' |\n'
    text = f'实验进度与健康状况（香港时间 {snapshot["at_hkt"]}）\n\n'
    text += '| 方法 | 完整校准轨迹 | 已提交请求 | 进度 |\n|---|---:|---:|---:|\n'
    total_jobs = 0
    for name, stats in snapshot['methods'].items():
        total = stats['planned'] * snapshot['requests_per_trajectory']
        total_jobs += stats['planned']
        text += row(METHOD_LABELS.get(name, name), f'{stats["complete"]}/{stats["planned"]}',
                    f'{stats["requests"]:,}/{total:,}', f'{stats["requests"]/total:.2%}' if total else '缺测')
    completed = sum(stats['complete'] for stats in snapshot['methods'].values())
    text += row('合计', f'{completed}/{total_jobs}', f'{snapshot["requests"]:,}', '')
    text += '\n| 健康检查 | 状态 | 当前观测 |\n|---|---|---|\n'
    text += row('实验阶段', snapshot['status'], snapshot['stage'])
    pids = [str(item['pid']) for item in snapshot['experiment_processes']]
    text += row('本实验进程', '运行中' if pids else '未检测到', ', '.join(pids) or '当前计划没有活动worker')
    text += row('新注册与M2验收', '已记录验收' if snapshot['m2_acceptance_issued'] else '待完成',
                snapshot['calibration_budget_status'])
    text += row('GPU', '可用' if snapshot['gpu']['ok'] else '异常', snapshot['gpu']['detail'])
    memory = snapshot['memory']
    text += row('主存', '正常' if memory['MemAvailable'] >= 2 * 1024**3 else '偏低',
                f'可用 {memory["MemAvailable"]/1024**3:.1f} / {memory["MemTotal"]/1024**3:.1f} GiB')
    text += row('磁盘', '正常' if snapshot['disk']['free'] >= 5 * 1024**3 else '偏低',
                f'可用 {snapshot["disk"]["free"]/1024**3:.1f} GiB')
    rate = snapshot['recent_requests_per_second']
    text += row('本次采样间隔吞吐', '已测量' if rate is not None else '等待第二次采样',
                f'{rate:.4f} 请求/秒' if rate is not None else '尚无采样差值')
    text += row('状态/账本读取', '异常' if snapshot['errors'] else '正常',
                '; '.join(snapshot['errors'])[:1000] or '未发现读取错误；未将旧实验结果计入当前计划')
    if snapshot['current_jobs']:
        text += '\n当前部分轨迹：' + json.dumps(snapshot['current_jobs'], ensure_ascii=False) + '\n'
    text += '\n完整轨迹须同时满足全部请求完成和 accounting_complete；原始轨迹完成不代表审核选点完成。\n'
    return text


def sample(args):
    previous = read(args.output / 'latest.json', [])
    snapshot = collect(args.root, previous)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / 'latest.json', snapshot)
    message = table(snapshot)
    temporary = args.output / 'latest.md.tmp'
    temporary.write_text(message)
    temporary.replace(args.output / 'latest.md')
    history = args.output / 'reports'
    history.mkdir(exist_ok=True)
    (history / f'{now():%Y%m%d_%H%M%S}.md').write_text(message)
    return snapshot, message


def deliver(args, message):
    client = ChatClient(args.socket)
    try:
        status = client.call('thread/read', {'threadId': args.thread, 'includeTurns': False})['thread']['status']
        if status['type'] == 'active':
            return {'delivered': False, 'deferred': 'chat active'}
        prompt = ('执行用户要求的每30分钟实验进度与健康状况汇报。此触发仅授权只读巡检与向用户展示表格，'
                  '请勿启动实验、修改实验配置、修复或停止任何进程。'
                  '根据下面刚采集的观测，用中文向用户给出方法进度表和健康状况表，明确异常或阻碍。'
                  '若实验未启动，明确写未启动；不要把定时监控存活当成实验运行。'
                  '本次定时触发仅授权汇报；如发现异常，明确报告并保留现场。'
                  f'可核对监控文件 {args.output / "latest.json"}。以下是观测数据：\n\n' + message)
        result = client.call('turn/start', {'threadId': args.thread,
            'input': [{'type': 'text', 'text': prompt}], 'turnTrigger': 'scheduled_experiment_progress'})
        return {'delivered': True, 'turn_id': result['turn']['id']}
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--thread', required=True)
    parser.add_argument('--socket', type=Path,
                        default=Path('/root/.codex/app-server-control/app-server-control.sock'))
    parser.add_argument('--interval', type=int, default=1800)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    args.root, args.output = args.root.resolve(), args.output.resolve()
    if args.interval < 60:
        parser.error('interval must be at least 60 seconds')
    if args.once:
        print(sample(args)[1])
        return
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'monitor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = {'pid': os.getpid(), 'thread_id': args.thread, 'interval_seconds': args.interval,
                'started_at_hkt': now().isoformat(), 'read_only_experiment_monitor': True}
    sample(args)
    due = time.monotonic() + args.interval
    while not (args.output / 'STOP_MONITOR').exists():
        identity['next_due_at_hkt'] = (now() + timedelta(seconds=max(0, due - time.monotonic()))).isoformat()
        atomic_json(args.output / 'monitor.json', identity)
        if time.monotonic() >= due:
            snapshot, message = sample(args)
            try:
                receipt = deliver(args, message)
                atomic_json(args.output / 'last-delivery.json', {'at_hkt': now().isoformat(), **receipt})
                print(json.dumps(receipt, ensure_ascii=False), flush=True)
                if receipt['delivered']:
                    if snapshot['complete']:
                        identity['stopped_at_hkt'] = now().isoformat()
                        identity['reason'] = 'experiment complete; final report accepted'
                        atomic_json(args.output / 'monitor.json', identity)
                        return
                    due = time.monotonic() + args.interval
            except Exception as error:
                atomic_json(args.output / 'last-delivery.json',
                            {'at_hkt': now().isoformat(), 'delivered': False, 'error': str(error)})
                print(str(error), flush=True)
        remaining = due - time.monotonic()
        time.sleep(min(30, remaining) if remaining > 0 else 30)


if __name__ == '__main__':
    main()
