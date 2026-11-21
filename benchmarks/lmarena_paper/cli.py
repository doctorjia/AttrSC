"""Paper-v1 command line. No action launches the historical streaming campaign."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from benchmarks.lmarena_stream.checkpoint import atomic_json
from .contracts import content_id
from .freeze import record as file_record
from .evaluation import analyze_runs, export_tasks, load_judgments
from .runtime import FrozenSource, environment_identity, implementation_identity, run
from .selection import choose, register, validate_points, validate_registration, write_points
from .reporting import main_rows

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def frozen_tokenizer_directory(bundle):
    """Resolve the named HF snapshot, then verify every frozen tokenizer file.

    File identities resolve symlinks to blob paths. The blobs directory itself
    has no tokenizer filenames and cannot be passed to AutoTokenizer.
    """
    manifest = read(Path(bundle) / 'dataset_manifest.json')
    records = manifest['tokenizer_files']
    parent = Path(records[0]['path']).parent
    revision = read(Path(bundle) / 'protocol.json')['baseline']['tokenizer_revision']
    directory = parent.parent / 'snapshots' / revision if parent.name == 'blobs' else parent
    actual = [file_record(p) for p in sorted(directory.iterdir()) if p.is_file()]
    if actual != records:
        raise ValueError('named tokenizer snapshot differs from frozen file identities')
    return directory


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, default=ROOT / 'results/attrsc_lmarena_paper_v1/data')
    sub = p.add_subparsers(dest='action', required=True)
    reg = sub.add_parser('register')
    reg.add_argument('--config', type=Path, default=ROOT / 'configs/attrsc_lmarena_paper_runtime_v1.json')
    reg.add_argument('--output', type=Path, required=True)
    play = sub.add_parser('run')
    play.add_argument('--registration', type=Path, required=True)
    play.add_argument('--method', required=True)
    play.add_argument('--config-id')
    play.add_argument('--split', choices=['calibration', 'test'], default='calibration')
    play.add_argument('--seed', type=int, default=142)
    play.add_argument('--purpose', choices=['pilot', 'formal'], default='pilot')
    play.add_argument('--points', type=Path)
    play.add_argument('--epsilon', type=float, choices=[.01, .02, .05], default=.02)
    play.add_argument('--acceptance', type=Path)
    play.add_argument('--output', type=Path, required=True)
    play.add_argument('--stop-after', type=int)
    play.add_argument('--generation-url', default='http://127.0.0.1:6388')
    play.add_argument('--embedding-url', default='http://127.0.0.1:6389')
    play.add_argument('--device', default='cuda:0')
    tasks = sub.add_parser('export-tasks')
    tasks.add_argument('--runs', type=Path, nargs='+', required=True)
    tasks.add_argument('--output', type=Path, required=True)
    judge = sub.add_parser('judge')
    judge.add_argument('--tasks', type=Path, required=True)
    judge.add_argument('--output', type=Path, required=True)
    judge.add_argument('--judge', choices=['primary_judge', 'secondary_judge'], default='primary_judge')
    judge.add_argument('--url', default='http://127.0.0.1:6388')
    judge.add_argument('--tokenizer-dir', type=Path, required=True)
    analysis = sub.add_parser('analyze')
    analysis.add_argument('--registration', type=Path, required=True)
    analysis.add_argument('--runs', type=Path, nargs='+', required=True)
    analysis.add_argument('--judgments', type=Path, required=True)
    analysis.add_argument('--audit', type=Path)
    analysis.add_argument('--output', type=Path, required=True)
    selection = sub.add_parser('select')
    selection.add_argument('--registration', type=Path, required=True)
    selection.add_argument('--analyses', type=Path, nargs='+', required=True)
    selection.add_argument('--output', type=Path, required=True)
    table = sub.add_parser('export-table')
    table.add_argument('--registration', type=Path, required=True)
    table.add_argument('--points', type=Path, required=True)
    table.add_argument('--analyses', type=Path, nargs='*', default=[])
    table.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    if args.action in {'select', 'export-table'}:
        registration = read(args.registration)
        validate_registration(registration)
        candidates = {}
        for path in args.analyses:
            record = read(path)
            check = {k: v for k, v in record.items() if k != 'analysis_id'}
            if content_id(check) != record['analysis_id']:
                raise ValueError('analysis identity changed')
            method, cid = record['method'], record['config_id']
            if cid in candidates.setdefault(method, {}):
                raise ValueError('duplicate pooled configuration analysis')
            candidates[method][cid] = record
        if args.action == 'select':
            points = choose(registration, candidates)
            write_points(args.output, points)
            print(json.dumps({'frozen_points_id': points['frozen_points_id'], 'operating_points':
                              [{k: v for k, v in point.items() if k != 'calibration_summary'} for point in points['operating_points']]}))
            return
        points = read(args.points)
        validate_points(points, registration)
        if args.output.exists():
            raise FileExistsError(args.output)
        rows = main_rows(registration, points, candidates)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for path, values in [(args.output, rows), (args.output.with_name(args.output.stem + '_shared_qwen.csv'),
                                                 [r for r in rows if r['representation'] in {'shared_qwen', 'common_reference'}])]:
            with path.open('x', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(values)
        atomic_json(args.output.with_suffix('.json'), {'rows': rows, 'analyses': candidates,
                    'frozen_points_id': points['frozen_points_id'],
                    'note': 'Intervals, unresolved bounds and per-order estimates are retained in analyses.'})
        atomic_json(args.output.with_name('method_variants.json'), registration['config']['methods'])
        print(json.dumps({'rows': len(rows), 'output': str(args.output)}))
        return
    source = FrozenSource(args.bundle)
    if args.action == 'register':
        result = register(source, read(args.config), args.output)
        print(json.dumps({'registration_id': result['registration_id'], 'candidates':
                          {m: len(v) for m, v in result['configurations'].items()}}))
    elif args.action == 'export-tasks':
        print(json.dumps(export_tasks(source, args.runs, args.output)))
    elif args.action == 'analyze':
        registration = read(args.registration)
        audit = read(args.audit) if args.audit else None
        if registration['protocol_id'] == 'attrsc_lmarena_paper_ai_audit_v2':
            from .ai_audit import load_ai_audit
            if args.audit is None:
                raise ValueError('AI analysis requires independently verified Terra audit')
            audit = load_ai_audit(args.audit)
        result = analyze_runs(source, read(args.registration), args.runs, load_judgments(args.judgments),
                              audit=audit)
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, result)
        print(json.dumps({'status': result['summary']['status'], 'analysis_id': result['analysis_id']}))
    elif args.action == 'judge':
        from transformers import AutoTokenizer
        from .services import FrozenOllamaLLM, judge_tasks
        identity = source.protocol['evaluation'][args.judge]
        identity = {**identity, 'tokenizer_files': [file_record(p) for p in sorted(args.tokenizer_dir.iterdir()) if p.is_file()],
                    'decode': source.protocol['evaluation']['decode']}
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
        backend = FrozenOllamaLLM(args.url, identity, seed=20261105, max_tokens=1024)
        try:
            result = judge_tasks(args.tasks, args.output, backend, identity=identity,
                count_input=lambda system, prompt: len(tokenizer.apply_chat_template(
                    [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}],
                    tokenize=True, add_generation_prompt=True)), max_output=1024)
            print(json.dumps(result))
        finally:
            backend.close()
    elif args.action == 'run':
        registration = read(args.registration)
        validate_registration(registration)
        if registration['dataset_manifest_sha256'] != source.verification['dataset_manifest_sha256']:
            raise ValueError('registration uses another dataset')
        if registration['implementation_sha256'] != implementation_identity():
            raise ValueError('implementation changed since registration')
        frozen_id = None
        if args.purpose == 'pilot' and args.split != 'calibration':
            raise ValueError('engineering pilots use calibration only')
        if args.split == 'test':
            if not args.points:
                raise ValueError('test requires frozen operating points')
            points = read(args.points)
            validate_points(points, registration)
            point = next(p for p in points['operating_points'] if p['method'] == args.method and p['epsilon'] == args.epsilon)
            if point['status'] != 'SELECTED':
                raise ValueError(f'no frozen point: {point["status"]}')
            if args.config_id is not None and args.config_id != point['config_id']:
                raise ValueError('test cannot replace frozen configuration')
            if point['runtime_environment_id'] != content_id(environment_identity()):
                raise ValueError('test environment differs from selected calibration runtime')
            cid, frozen_id = point['config_id'], points['frozen_points_id']
        else:
            cid = args.config_id
        parameters = registration['configurations'][args.method].get(cid)
        if parameters is None:
            raise ValueError('supply a config-id from the registered grid')
        if args.purpose == 'formal':
            if not args.acceptance:
                raise ValueError('formal replay requires method M2 acceptance evidence')
            acceptance = read(args.acceptance)
            method_acceptance = acceptance.get('methods', {}).get(args.method, {})
            required_checks = {'semantics', 'billing', 'recovery'}
            if args.method == 'mvr_cache_online':
                required_checks |= {'cuda', 'training', 'reindex'}
            if args.split == 'calibration' and registration['config'].get('calibration_budget'):
                required_checks |= {'calibration_step_budget', 'shared_calibration_resources'}
            if acceptance.get('registration_id') != registration['registration_id'] \
                    or acceptance.get('implementation_sha256') != registration['implementation_sha256'] \
                    or method_acceptance.get('status') != 'ACCEPTED' \
                    or method_acceptance.get('runtime_environment_id') != content_id(environment_identity()) \
                    or not required_checks <= set(k for k, v in method_acceptance.get('checks', {}).items() if v is True) \
                    or not method_acceptance.get('evidence'):
                raise ValueError('method has no matching M2 acceptance')
            for evidence in method_acceptance['evidence']:
                actual = file_record(Path(evidence['path']))
                if actual['sha256'] != evidence['sha256']:
                    raise ValueError('M2 acceptance evidence changed')
        if args.method in {'attrsc', 'filtered_gptcache'}:
            from attrsc.decompose.rule_based import _get_nlp
            if _get_nlp() is None:
                raise RuntimeError('spaCy NER missing; refuse silent extractor degradation')
        from benchmarks.lmarena_stream.embedding import StableOllamaEmbedding, EmbeddingUsage
        from .services import FrozenOllamaLLM
        args.output.mkdir(parents=True, exist_ok=True)
        config = registration['config']
        usage = EmbeddingUsage(args.output / 'embedding-usage.jsonl', config['storage_reserve_bytes'])
        encoder = StableOllamaEmbedding(args.embedding_url, lock_path=args.output.parent / 'embedding-service.lock',
                                        observer=usage.observer('online_answer_encoding'))
        llm = None
        if args.method in {'gencache', 'cortex', 'krites'}:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(frozen_tokenizer_directory(args.bundle),
                                                       local_files_only=True)
            llm = FrozenOllamaLLM(args.generation_url, config['online_model'], seed=args.seed,
                count_input=lambda system, prompt: len(tokenizer.apply_chat_template(
                    ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': prompt}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False)))
        try:
            result = run(source, args.output, method=args.method, parameters=parameters, split=args.split, seed=args.seed,
                         llm=llm, answer_encoder=encoder, device=args.device,
                         training=config['methods'][args.method].get('training'),
                         calibration_budget=config.get('calibration_budget'),
                         stop_after=args.stop_after, checkpoint_every=config['checkpoint_every'],
                         reserve=config['storage_reserve_bytes'], purpose=args.purpose,
                         registration_id=registration['registration_id'], frozen_point_id=frozen_id,
                         protocol_id=config['protocol_id'],
                         evaluation_reference=config.get('evaluation', {}).get('evaluation_reference'))
            print(json.dumps(result))
        finally:
            usage.close()
            encoder.close()
            if llm:
                llm.close()


if __name__ == '__main__':
    main()
