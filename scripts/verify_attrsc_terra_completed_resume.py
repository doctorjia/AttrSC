#!/usr/bin/env python3
"""Read-only proof that completed Terra role reviews resume without a paid call."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.ai_audit import verify_pilot
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import record, sha256
from benchmarks.lmarena_paper.jsonl import read_jsonl
from benchmarks.lmarena_paper.selection import validate_registration
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts import run_attrsc_terra_pilot as terra


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def immutable_evidence(pilot, judges, registration):
    """Include every raw artifact used by verify_pilot, excluding auth/runtime state."""
    paths = {registration, pilot / 'registration.json', pilot / 'schema.json'}
    paths.update(pilot / f'prompt-{role}.txt' for role in terra.ROLE)
    for directory in (pilot / 'audit', pilot / 'private'):
        paths.update(p for p in directory.rglob('*') if p.is_file())
    for name in ('input.txt', 'events.jsonl', 'stderr.log', 'receipt.json', 'judgment.json'):
        paths.update((pilot / 'attempts').glob(f'*/*/*/{name}'))
    paths.update((pilot / 'attempts').glob('*/*/*/state/sessions/**/*.jsonl'))
    for name in ('primary_judge', 'secondary_judge'):
        paths.update(judges / name / filename for filename in
                     ('judge_manifest.json', 'judgments.jsonl', 'offline-usage.jsonl', 'offline-cost.json'))
    return [record(p) for p in sorted(paths)]


@contextmanager
def forbid_replay_and_writes():
    """The original completed fast path may only read; fail before any write/call."""
    path_open = Path.open

    def forbidden(*args, **kwargs):
        raise RuntimeError('completed review attempted a paid call or evidence mutation')

    def readonly_open(path, mode='r', *args, **kwargs):
        if any(flag in mode for flag in 'wax+'):
            forbidden()
        return path_open(path, mode, *args, **kwargs)

    with ExitStack() as stack:
        guards = [stack.enter_context(patch.object(terra.subprocess, name, side_effect=forbidden))
                  for name in ('Popen', 'run', 'check_output')]
        guards += [stack.enter_context(patch.object(terra, name, side_effect=forbidden))
                   for name in ('sandbox_command', 'environment', 'binary', 'atomic_json', 'append')]
        guards += [stack.enter_context(patch.object(Path, name, side_effect=forbidden))
                   for name in ('mkdir', 'unlink', 'rename', 'replace', 'touch')]
        guards.append(stack.enter_context(patch.object(terra.shutil, 'copyfile', side_effect=forbidden)))
        stack.enter_context(patch.object(Path, 'open', readonly_open))
        yield guards


def verify_completed_resume(pilot, judges, registration, output):
    pilot, judges, registration, output = (Path(p).resolve() for p in (pilot, judges, registration, output))
    require(not output.exists(), 'completed-resume receipt is immutable; use a fresh output file')
    require(not output.is_relative_to(pilot) and not output.is_relative_to(judges)
            and output != registration, 'output must be outside the original pilot and judges')
    before = immutable_evidence(pilot, judges, registration)
    verified = verify_pilot(pilot, judges)
    require(isinstance(verified, tuple) and verified[0].get('status') == 'VERIFIED', 'Terra raw pilot is incomplete')
    raw, usage = verified[:2]
    stored = read(pilot / 'audit/receipt.json')
    require(all(stored.get(k) == v for k, v in raw.items())
            and stored.get('receipt_id') == content_id({k: v for k, v in stored.items() if k != 'receipt_id'}),
            'stored pilot receipt differs from verified raw evidence')
    new = read(registration)
    validate_registration(new)
    evaluation = new['config']['evaluation']
    require(new['protocol_id'] == raw['protocol_id']
            and evaluation.get('pilot_receipt_sha256') == sha256(pilot / 'audit/receipt.json')
            and sha256(Path(evaluation['pilot_receipt_path'])) == sha256(pilot / 'audit/receipt.json'),
            'new registration does not retain the verified original Terra pilot')
    original = read(pilot / 'registration.json')
    require(original['registration_id'] == raw['registration_id']
            and original['executor_sha256'] == sha256(Path(terra.__file__)),
            'original Terra reviewer implementation changed')
    tasks = {row['task_id']: row for row in read_jsonl(pilot / 'audit/tasks.jsonl')}
    blind = read(pilot / 'private/blind-map.json')
    expected = {(row['role'], row['blind_id']) for row in usage}
    existing = {(role, p.stem) for role in terra.ROLE for p in (pilot / 'audit' / role).glob('*.json')}
    require(existing == expected and len({row['session_id'] for row in usage}) == raw['unique_sessions'],
            'completed roles or raw session coverage changed')
    resumed = 0
    with forbid_replay_and_writes() as guards:
        for role, bid in sorted(existing):
            path = pilot / 'audit' / role / f'{bid}.json'
            saved = read(path)
            # Always use the original role registration. The new registration only
            # binds this independent revalidation to the budgeted campaign.
            returned = terra.review(pilot, bid, tasks[blind[bid]], role, original)
            require(returned == saved, 'completed review returned different evidence')
            resumed += 1
        require(all(guard.call_count == 0 for guard in guards), 'completed review attempted work outside the read path')
    after = immutable_evidence(pilot, judges, registration)
    require(before == after, 'immutable evidence files changed during completed resume verification')
    receipt = {'schema_version': 1, 'status': 'VERIFIED_NO_REPLAYED_CALLS',
               'registration_id': new['registration_id'], 'implementation_sha256': new['implementation_sha256'],
               'original_registration_id': original['registration_id'], 'new_registration_id': new['registration_id'],
               'original_registration': record(pilot / 'registration.json'), 'new_registration': record(registration),
               'pilot_receipt': record(pilot / 'audit/receipt.json'), 'tasks': raw['tasks'],
               'raw_session_count': raw['unique_sessions'], 'completed_role_results': resumed,
               'replayed_calls': 0, 'paid_call_entrypoints_blocked': True, 'evidence_writes_blocked': True,
               'immutable_files': len(before), 'evidence_files_unchanged': True,
               'method_changes': False, 'evidence': before,
               'verification_code': [record(Path(__file__)), record(Path(terra.__file__))],
               'scope': 'Revalidate original completed pilot under its original evaluation registration; no new judgments or paid calls.'}
    receipt['receipt_id'] = content_id(receipt)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pilot', 'judges', 'registration', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    receipt = verify_completed_resume(args.pilot, args.judges, args.registration, args.output)
    print(json.dumps({k: v for k, v in receipt.items() if k not in {'evidence', 'verification_code'}}, indent=2))


if __name__ == '__main__':
    main()
