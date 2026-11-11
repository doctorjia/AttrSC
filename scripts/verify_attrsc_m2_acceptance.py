#!/usr/bin/env python3
"""Verify raw M2 evidence; issue acceptance only when every required check passes."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.ai_audit import verify_pilot
from benchmarks.lmarena_paper.contracts import JudgeTask, content_id
from benchmarks.lmarena_paper.freeze import record, sha256
from benchmarks.lmarena_paper.jsonl import read_jsonl
from benchmarks.lmarena_paper.runtime import FrozenSource, usage_summary
from benchmarks.lmarena_paper.selection import validate_registration
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.archive_attrsc_paper_run import inventory
from scripts.run_attrsc_m2_live_probes import embedding_costs

METHODS = ('gptcache', 'filtered_gptcache', 'gencache', 'cortex', 'krites', 'vcache', 'mvr_cache_online', 'attrsc')


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def test_names(path, minimum):
    cases = list(ET.parse(path).iter('testcase'))
    require(not any(c.find('failure') is not None or c.find('error') is not None for c in cases), 'regression failures')
    passed = {c.attrib['name'] for c in cases if c.find('skipped') is None}
    require(len(passed) >= minimum, 'missing required regression coverage')
    return passed


def bound_run(path, reg, method):
    manifest, result = read(path / 'run_manifest.json'), read(path / 'result.json')
    require(content_id({k: v for k, v in manifest.items() if k != 'binding'}) == manifest['binding'] == result['binding'],
            'run binding changed')
    require(manifest['registration_id'] == reg['registration_id'] and manifest['implementation_sha256'] == reg['implementation_sha256']
        and manifest['dataset_manifest_sha256'] == reg['dataset_manifest_sha256']
        and manifest['protocol_id'] == reg['protocol_id'] and manifest['evaluation_reference'] == 'ai_terra'
        and manifest['method'] == method and manifest['split'] == 'calibration' and manifest['purpose'] == 'pilot',
        'engineering run registration/source mismatch')
    usage = usage_summary(path / 'usage.jsonl')[0] if (path / 'usage.jsonl').exists() else {
        'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'unknown_calls': 0}
    require(usage == result['physical_llm_usage'] and not usage['unknown_calls'] and result['accounting_complete'],
            'physical LLM billing mismatch/unknown work')
    embedding = embedding_costs(path / 'embedding-usage.jsonl')
    require(not embedding['unknown_input_token_calls'] and not embedding['failed_calls'], 'unknown/failed embedding work')
    return manifest, result


def verify(root, *, issue=False):
    root = Path(root).resolve()
    if issue:
        require(not (root / 'm2-acceptance.json').exists(), 'acceptance immutable; inspect existing receipt instead of replacing it')
    stages = read(root / 'campaign-stages.json')
    engineering = root / stages['m2_engineering_directory']
    live = root / stages['m2_live_probes_directory']
    branches = root / stages['m2_verifier_branches_directory']
    active = read(root / 'active-pilot.json')
    pilot, judges = root / active['terra_directory'], root / active['local_judges_directory']
    reg = read(engineering / 'registration.json')
    checks, methods = {}, {}
    def check(name, action):
        try:
            checks[name] = {'status': 'VERIFIED', 'detail': action()}
        except (ValueError, KeyError, FileNotFoundError, ET.ParseError) as exc:
            checks[name] = {'status': 'INCOMPLETE', 'reason': str(exc)}

    def source_check():
        validate_registration(reg)
        require(reg['protocol_id'] == 'attrsc_lmarena_paper_ai_audit_v2', 'old protocol')
        source_manifest = read(engineering / 'source-manifest.json')
        require(content_id(source_manifest['files']) == source_manifest['source_id'], 'frozen source manifest changed')
        for name, expected in source_manifest['files'].items():
            require(sha256(engineering / 'frozen_src' / name) == expected, 'frozen source changed: ' + name)
        require({len(v) for v in reg['configurations'].values()} == {12} and set(reg['configurations']) == set(METHODS),
                'eight-method fixed grid changed')
        return {'registration_id': reg['registration_id'], 'source_id': source_manifest['source_id']}
    check('source_and_registration', source_check)

    def regression():
        passed = test_names(engineering / 'base-regression.xml', 69)
        for method in METHODS:
            for name in ('test_all_eight_context_permissions_actual_answers_and_resume',
                         'test_reference_reads_are_after_miss_and_future_changes_do_not_change_prefix'):
                require(f'{name}[{method}]' in passed, 'missing method semantics: ' + method)
        for name in ('test_unknown_usage_stays_incomplete_across_restart', 'test_gencache_records_actual_new_output_and_program_sources',
                     'test_filtered_and_attrsc_share_pure_selection_and_tie_order',
                     'test_online_verifier_receives_context_without_current_reference_and_ambiguous_is_unresolved',
                     'test_literal_unicode_and_newline_boundaries_in_final_export'):
            require(name in passed, 'missing semantics test: ' + name)
        native = test_names(engineering / 'native-mvr.xml', 1)
        require('test_paper_native_training_reindex_context_and_resume' in native, 'native training/reindex/resume not tested')
        return {'base_passed': len(passed), 'native_passed': len(native)}
    check('semantic_regressions_and_native_gpu', regression)

    def terra():
        verified = verify_pilot(pilot, judges)
        require(isinstance(verified, tuple), 'Terra pilot not complete')
        actual = verified[0]
        stored = read(pilot / 'audit/receipt.json')
        require(all(stored.get(k) == v for k, v in actual.items()), 'pilot receipt differs from raw sessions')
        require(content_id({k: v for k, v in stored.items() if k != 'receipt_id'}) == stored['receipt_id'], 'pilot receipt changed')
        require(actual['tasks'] == 139 and actual['unique_sessions'] == 324, 'unexpected pilot coverage')
        require(sha256(pilot / 'audit/receipt.json') == reg['config']['evaluation']['pilot_receipt_sha256'],
                'runtime registration not bound to verified AI pilot')
        resume = read(root / 'm2-engineering/terra-completed-resume.json')
        require(resume['status'] == 'VERIFIED_NO_REPLAYED_CALLS' and resume['evidence_files_unchanged'], 'missing Terra resume proof')
        return {'receipt_id': stored['receipt_id'], 'tasks': actual['tasks'], 'currency_cost': None,
                'currency_cost_status': 'NOT_EXPOSED_BY_SUBSCRIPTION_CLI'}
    check('terra_raw_evidence_usage_and_resume', terra)

    def live_check():
        require(read(live / 'status.json')['status'] == 'LIVE_PROBES_COMPLETE', 'live/GenCache stage still running')
        live_receipt, measured = read(live / 'receipt.json'), read(live / 'methods.json')
        require(live_receipt['status'] == 'VERIFIED' and set(measured) == set(METHODS), 'not all eight live methods verified')
        require(live_receipt['registration_id'] == reg['registration_id'] and live_receipt['methods'] == measured,
                'live receipt source mismatch')
        for method in METHODS:
            path = live / 'runs' / method
            manifest, result = bound_run(path, reg, method)
            require(result['status'] == 'INTERRUPTED' and result['cursor'] == 100, 'missing clean 100-event probe')
            require(sha256(path / 'trace.jsonl') == measured[method]['trace_sha256']
                    and sha256(path / 'result.json') == measured[method]['result_sha256'], 'live trace/result changed')
            prefix = read(live / f'{method}-prefix50.json')
            with (path / 'trace.jsonl').open('rb') as handle:
                require(hashlib.sha256(handle.read(prefix['trace_bytes'])).hexdigest() == prefix['trace_sha256'],
                        'resume changed committed prefix')
            require(len(read_jsonl(path / 'trace.jsonl')) == 100, 'live trace coverage')
            evidence = [engineering / 'base-regression.xml', path / 'run_manifest.json', path / 'result.json',
                        path / 'trace.jsonl', live / f'{method}-prefix50.json', live / 'receipt.json']
            if (path / 'usage.jsonl').exists(): evidence.append(path / 'usage.jsonl')
            if (path / 'embedding-usage.jsonl').exists(): evidence.append(path / 'embedding-usage.jsonl')
            mchecks = {'semantics': True, 'billing': True, 'recovery': True}
            if method == 'mvr_cache_online':
                diagnostic = result['diagnostics']
                require(diagnostic['native_backend']['device'] == 'cuda:0' and diagnostic['model_version'] >= 1
                    and diagnostic['index_version'] == diagnostic['model_version']
                    and any(u['actor_changed'] and u['published'] for u in diagnostic['training_updates']),
                    'missing real native CUDA training and matching reindex')
                for name, expected in diagnostic['native_backend']['source_sha256'].items():
                    require(sha256(Path(name)) == expected, 'native MVR source changed: ' + name)
                mchecks.update(cuda=True, training=True, reindex=True)
                evidence.append(engineering / 'native-mvr.xml')
            methods[method] = {'status': 'EVIDENCE_VERIFIED', 'runtime_environment_id': content_id(manifest['runtime_environment']),
                               'checks': mchecks, 'evidence': [record(p) for p in evidence]}
        path = live / 'gencache-construction'
        _, result = bound_run(path, reg, 'gencache')
        require(result['status'] == 'COMPLETE' and result['diagnostics']['codegen_calls'] > 0
                and result['diagnostics']['validation_calls'] > 0 and result['physical_llm_usage']['calls'] > 0,
                'no actual GenCache construction/validation')
        methods['gencache']['evidence'] += [record(path / name) for name in ('result.json', 'usage.jsonl', 'trace.jsonl')]
        return {'methods': 8, 'GenCache_physical_calls': result['physical_llm_usage']['calls']}
    check('eight_live_runs_and_gencache_construction', live_check)

    def verifier_check():
        require(read(branches / 'status.json')['status'] == 'VERIFIER_BRANCHES_COMPLETE', 'actual verifier branches still running')
        for method in ('cortex', 'krites'):
            path = branches / method
            _, result = bound_run(path, reg, method)
            receipt = read(path / 'branch-receipt.json')
            require(result['status'] == 'COMPLETE' and result['physical_llm_usage']['calls'] > 0
                and receipt['status'] == 'VERIFIED' and receipt['parameters'] == reg['config']['methods'][method]['parameters']
                and receipt['result_sha256'] == sha256(path / 'result.json') and receipt['usage_sha256'] == sha256(path / 'usage.jsonl'),
                'missing actual registered verifier usage')
            if method == 'krites':
                _, positions, _ = usage_summary(path / 'usage.jsonl')
                require(any(type(p) is int and p >= 512 for p in positions), 'Krites did not cross fixed prefix')
            methods[method]['evidence'] += [record(path / n) for n in ('design.json', 'branch-receipt.json', 'trace.jsonl', 'usage.jsonl')]
        return {m: read(branches / m / 'result.json')['physical_llm_usage'] for m in ('cortex', 'krites')}
    check('actual_cortex_krites_verification', verifier_check)

    def fullflow():
        path = engineering / 'fullflow-gptcache'
        pending = read(path / 'result.json')
        require(pending.get('status') == 'COMPLETE', '8542-request fullflow still running; final exports/resources pending')
        manifest, result = bound_run(path, reg, 'gptcache')
        require(result['status'] == 'COMPLETE' and result['cursor'] == result['expected_requests'] == 8542,
                'complete 8542-request calibration flow/export still pending')
        source = FrozenSource(read(engineering / 'source-manifest.json')['data_directory'])
        events = read_jsonl(path / 'trace.jsonl')
        require([e['query_id'] for e in events] == source.order('calibration', 142), 'fullflow order mismatch')
        require(content_id(source.order('calibration', 142)) == manifest['order_sha256'], 'fullflow registered order changed')
        for position, e in enumerate(events):
            qid = e['query_id']
            require(e['position'] == position and e['event_id'] == f'{manifest["binding"]}:{position}'
                and e['answer_sha256'] == content_id(e['answer']) and e['reference_task_id'] == source.references[qid]['reference_task_id'],
                'fullflow event/task identity changed')
            if e['kind'] == 'miss': require(e['answer'] == source.references[qid]['answer'], 'MISS replay changed')
            task = JudgeTask(**{k: e['request'][k] for k in ('query', 'context_json', 'temporal_reference', 'application_scope')}, answer=e['answer'])
            require(task.task_id == e['served_task_id'], 'fullflow served task identity changed')
        require(set(result['artifacts']) == {'trace.jsonl', 'answers.parquet', 'resources.jsonl'}, 'missing fullflow exports')
        for name, expected in result['artifacts'].items(): require(sha256(path / name) == expected, 'fullflow export hash changed')
        import pyarrow.parquet as pq
        answers = pq.read_table(path / 'answers.parquet', columns=['event_id', 'answer']).to_pylist()
        require([(e['event_id'], e['answer']) for e in events] == [(e['event_id'], e['answer']) for e in answers],
                'Parquet export changed answer bytes/Unicode')
        require(len(read_jsonl(path / 'resources.jsonl')) == 8542, 'resource export truncated')
        observations = read_jsonl(engineering / 'diagnostics/fullflow-gptcache-8542-resources.jsonl')
        require(observations and min(o['free_disk_bytes'] for o in observations) >= 5 * 1024**3, 'fullflow storage reserve violated')
        return {'events': len(events), 'artifacts': result['artifacts'], 'resources_samples': len(observations),
                'fullflow_receipt': record(engineering / 'diagnostics/fullflow-gptcache-8542-receipt.json')}
    check('complete_fullflow_unicode_exports_resources', fullflow)

    def storage():
        receipts = {}
        for path in (root / 'm2-engineering/storage-probe').glob('*.tar.zst.json'):
            v = read(path)
            require(content_id({k: x for k, x in v.items() if k != 'receipt_id'}) == v['receipt_id']
                    and v['status'] == 'VERIFIED' and sha256(path.with_name(path.name[:-5])) == v['archive_sha256'], 'archive proof changed')
            require(inventory(Path(v['source'])) == v['files'], 'closed engineering archive source changed')
            receipts[Path(v['source']).name] = v['receipt_id']
        require(set(receipts) == set(METHODS), 'missing per-method lossless archive/restore tests')
        budget_path = ROOT / 'results/attrsc_lmarena_paper_v1/p1_pilot_20261105_v2/budget.json'
        budget = read(budget_path)
        cal_gib = sum(f['campaign_storage_gib_planning'] for f in budget['forecasts'] if f['split'] == 'calibration')
        free = shutil.disk_usage(root).free / 1024**3
        require(free > cal_gib + 25, 'calibration storage plus working/verification space and reserve does not fit')
        return {'calibration_uncompressed_forecast_gib': cal_gib, 'free_gib': free,
            'workspace_and_reserve_gib': 25, 'forecast_limitation': 'prior pilot extrapolation, not guaranteed final size',
            'archive_receipts': receipts, 'test_gate': 'recheck rolling lossless archive capacity before test; this is calibration entry only'}
    check('storage_and_lossless_recovery', storage)

    complete = len(methods) == 8 and all(c['status'] == 'VERIFIED' for c in checks.values())
    report = {'schema_version': 1, 'status': 'READY' if complete else 'INCOMPLETE', 'checks': checks,
        'registration_id': reg['registration_id'], 'implementation_sha256': reg['implementation_sha256'],
        'checked_at_hkt': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'scope': 'M2 entry to formal calibration only; no test permission, point selection or formal audit quota claim',
        'method_changes': False, 'acceptance_issued': False}
    atomic_json(root / 'm2-readiness.json', report)
    if issue:
        require(complete, 'M2 evidence incomplete; acceptance not issued')
        for method in methods.values(): method['status'] = 'ACCEPTED'
        acceptance = {**report, 'status': 'ACCEPTED', 'acceptance_issued': True, 'methods': methods,
            'common_evidence': []}
        # Future progress refreshes and infrastructure edits must not mutate the
        # evidence to which a completed acceptance is bound.
        evidence = root / 'm2-acceptance-evidence' / content_id(report)
        evidence.mkdir(parents=True, exist_ok=False)
        atomic_json(evidence / 'readiness.json', report)
        shutil.copyfile(__file__, evidence / 'verifier.py')
        acceptance['common_evidence'] = [record(evidence / 'readiness.json'), record(evidence / 'verifier.py'),
            record(engineering / 'source-manifest.json'), record(pilot / 'audit/receipt.json')]
        full = engineering / 'fullflow-gptcache'
        acceptance['common_evidence'] += [record(full / name) for name in
            ('run_manifest.json', 'result.json', 'trace.jsonl', 'answers.parquet', 'resources.jsonl')]
        acceptance['common_evidence'].append(record(engineering / 'diagnostics/fullflow-gptcache-8542-receipt.json'))
        acceptance['acceptance_id'] = content_id(acceptance)
        path = root / 'm2-acceptance.json'
        require(not path.exists(), 'acceptance immutable; inspect existing receipt instead of replacing it')
        atomic_json(path, acceptance)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--issue', action='store_true')
    parser.add_argument('--wait', action='store_true', help='wait for actual engineering completion; never bypass pending checks')
    parser.add_argument('--output', type=Path, help='persistent finalizer status/log directory')
    args = parser.parse_args()
    root = args.root.resolve()
    lock = (root / 'm2-issuance.lock').open('a')
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.wait:
            report = verify(root, issue=args.issue)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return
        if not args.output or not args.issue:
            parser.error('--wait requires --output and --issue; it only issues after all real checks pass')
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=True)
        script_hash = sha256(Path(__file__))
        capture = out / 'verifier-at-launch.py'
        require(not capture.exists() or sha256(capture) == script_hash, 'finalizer prefix belongs to a different verifier; preserve it and use a fresh directory')
        dependency_paths = [ROOT / 'benchmarks/lmarena_paper' / f'{name}.py' for name in
                            ('ai_audit', 'contracts', 'freeze', 'jsonl', 'runtime', 'selection', 'data')]
        dependency_paths += [ROOT / 'scripts/archive_attrsc_paper_run.py', ROOT / 'scripts/run_attrsc_m2_live_probes.py']
        dependencies = {str(p): sha256(p) for p in dependency_paths}
        atomic_json(out / 'verification-dependencies.json', dependencies)
        shutil.copyfile(__file__, out / 'verifier-at-launch.py')
        atomic_json(out / 'supervisor.json', {'pid': os.getpid(), 'started_at_hkt': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
            'verifier_sha256': script_hash, 'mode': 'wait for fullflow, then verify all seven raw-evidence checks'})
        try:
            stages = read(root / 'campaign-stages.json')
            engineering = root / stages['m2_engineering_directory']
            while True:
                state = read(engineering / 'status.json')
                require(state['status'] != 'INCOMPLETE', 'fullflow engineering failed; inspect before acceptance')
                if state['status'] == 'ENGINEERING_COMPLETE':
                    break
                atomic_json(out / 'status.json', {'status': 'WAITING_FULLFLOW',
                    'at_hkt': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(), 'acceptance_issued': False})
                time.sleep(10)
            require(sha256(Path(__file__)) == script_hash, 'acceptance verifier changed while waiting; inspect before restarting')
            require(all(sha256(Path(name)) == expected for name, expected in dependencies.items()),
                    'verification dependency changed while waiting; inspect before restarting')
            report = verify(root, issue=True)
            acceptance = read(root / 'm2-acceptance.json')
            stages = read(root / 'campaign-stages.json')
            stages.update({'m2_acceptance_issued': True, 'm2_readiness': '7/7 raw-evidence checks VERIFIED',
                'pending': ['complete 288 fresh formal calibration trajectories',
                            'independent calibration Qwen/Terra/Llama scoring with frozen probability quotas and 2000 joint replicates',
                            'freeze calibration-only points or explicit infeasibility before test'],
                'updated_at_hkt': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()})
            if not stages.get('formal_calibration_started'):
                stages['stage'] = 'M2_ACCEPTED_CALIBRATION_QUEUED'
            atomic_json(root / 'campaign-stages.json', stages)
            atomic_json(out / 'status.json', {'status': 'ACCEPTANCE_ISSUED', 'acceptance_id': acceptance['acceptance_id'],
                'at_hkt': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(), 'checks': 7})
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        except BaseException as exc:
            atomic_json(out / 'status.json', {'status': 'INCOMPLETE', 'error': str(exc),
                'at_hkt': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()})
            raise


if __name__ == '__main__':
    main()
