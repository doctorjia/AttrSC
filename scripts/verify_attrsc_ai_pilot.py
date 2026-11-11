#!/usr/bin/env python3
"""Verify completed AI pilot against raw isolated sessions, export usage/evidence/budget."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.ai_audit import verify_pilot, pilot_budget
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_stream.checkpoint import atomic_json


def write_once(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError('immutable audit verification changed: ' + str(path))
    else:
        atomic_json(path, value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--judges', type=Path, required=True)
    p.add_argument('--wait', action='store_true')
    args = p.parse_args()
    while True:
        checked = verify_pilot(args.pilot, args.judges)
        if isinstance(checked, dict):
            print(json.dumps(checked), flush=True)
            if not args.wait:
                return
            import psutil
            live = json.loads((args.pilot / 'supervisor.json').read_text())['pid']
            if not psutil.pid_exists(live) or psutil.Process(live).status() == 'zombie':
                raise RuntimeError('Terra supervisor exited before all audit tasks committed')
            time.sleep(20)
            continue
        verified, usage, finals, judges, frame = checked
        break
    budget = pilot_budget(verified, usage, finals, judges, frame)
    evidence = args.pilot / 'audit/evidence'
    evidence.mkdir(exist_ok=True)
    for row in usage:
        key = f'{row["role"]}-{row["blind_id"]}-{row["attempt"]}'
        write_once(evidence / f'{key}.json', {'task_id': row['task_id'], 'session_id': row['session_id'],
            'accessed_at_hkt': row['finished_at_hkt'], 'web_receipts': row['web_receipts'],
            'content_sha256': content_id(row['web_receipts'])})
    usage_path = args.pilot / 'usage.jsonl'
    text = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in usage)
    if usage_path.exists() and usage_path.read_text() != text:
        raise ValueError('immutable usage export changed')
    usage_path.write_text(text)
    write_once(args.pilot / 'budget.json', budget)
    verified['artifacts'] = {'usage_sha256': sha256(usage_path), 'budget_sha256': sha256(args.pilot / 'budget.json'),
                            'registration_sha256': sha256(args.pilot / 'registration.json')}
    verified['receipt_id'] = content_id(verified)
    write_once(args.pilot / 'audit/receipt.json', verified)
    print(json.dumps(verified, indent=2))


if __name__ == '__main__':
    main()
