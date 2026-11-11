#!/usr/bin/env python
"""Independent nohup evaluation worker with a preflight, heartbeat, budget and exit records."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from baseline.mvr_cache.common import sha256,write_json
import psutil


def worker(args):
    out=args.out.resolve();status=out.with_suffix('.status.json')
    ledger_path=ROOT/'results/mvr_cache/training/budget.json'
    checkpoint_hash=sha256(args.checkpoint);shared_hash=sha256(args.shared_dir/'manifest.json')
    shared=json.loads((args.shared_dir/'manifest.json').read_text())
    if shared.get('benchmark') not in {
        'AnswerReuse-Arena-track-b-decontaminated-v1',
        'attrsc_LMArena-track-b-decontaminated-v1',
    }:
        raise ValueError('This worker requires the frozen common decontaminated subset')
    parent=out.parent;parent.mkdir(parents=True,exist_ok=True)
    base={'worker_pid':os.getpid(),'worker_parent_pid':os.getppid(),'session_id':os.getsid(0),
        'sighup_ignored':signal.getsignal(signal.SIGHUP)==signal.SIG_IGN,
        'checkpoint_sha256':checkpoint_hash,'shared_manifest_sha256':shared_hash,'out':str(out),
        'seeds':[42,43,44],'delta':.02}
    def publish(state,**extra):
        write_json(status,base|{'state':state,'updated_unix':time.time()}|extra)
    child=None;stages=[];started=time.monotonic();passed=False;failure=None
    with (ROOT/'results/mvr_cache/gpu-experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=json.loads(ledger_path.read_text())
        prior=sum(x['charged_seconds'] for x in ledger['charged_attempts'])
        remaining=int(ledger['authorized_seconds']-prior)
        cap=min(args.budget_seconds or remaining,remaining)
        if cap<600:raise ValueError('Insufficient remaining single-GPU budget')
        charge_path=str(out)
        if any(x['path']==charge_path for x in ledger['charged_attempts']):raise ValueError('Budget already reserved for this output')
        ledger['charged_attempts'].append({'path':charge_path,'charged_seconds':cap,'reserved_seconds':cap,
            'provisional':True,'reason':'Active nohup evaluation reservation, not actual final elapsed time'})
        write_json(ledger_path,ledger)
        base.update(budget_seconds=cap,previous_charged_seconds=prior,started_unix=time.time())
        deadline=started+cap-15
        def run_stage(name,destination,extra):
            nonlocal child
            command=[sys.executable,'-u',str(ROOT/'scripts/eval_mvr_cache_attrsc_lmarena.py'),
                '--checkpoint',str(args.checkpoint.resolve()),'--shared-dir',str(args.shared_dir.resolve()),
                '--out',str(destination),'--delta','0.02',*extra]
            stage_started=time.time()
            with destination.with_suffix('.log').open('x') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                publish('running',phase=name,evaluation_pid=child.pid,progress_file=str(destination/'progress.json'))
                while child.poll() is None:
                    elapsed=time.monotonic()-started
                    try:rss=psutil.Process(child.pid).memory_info().rss
                    except psutil.NoSuchProcess:rss=0
                    if time.monotonic()>=deadline or rss>28*1024**3:
                        child.kill();child.wait()
                        raise RuntimeError('Evaluation reached its hard budget or 28 GiB host-memory cap')
                    progress=destination/'progress.json'
                    publish('running',phase=name,evaluation_pid=child.pid,elapsed_seconds=elapsed,
                        cumulative_charged_seconds=prior+elapsed,process_rss_gib=rss/1024**3,
                        progress=json.loads(progress.read_text()) if progress.exists() else None,
                        progress_file=str(progress))
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:pass
                result=child.returncode
            stages.append({'stage':name,'pid':child.pid,'exit_code':result,'started_unix':stage_started,
                'finished_unix':time.time(),'command':command})
            write_json(out.with_suffix('.exits.json'),{'stages':stages})
            if result:raise RuntimeError(f'{name} exited with code {result}')
            manifest=json.loads((destination/'manifest.json').read_text())
            if (not manifest['complete'] or manifest['checkpoint_sha256']!=checkpoint_hash
                or manifest['shared_manifest_sha256']!=shared_hash):raise AssertionError(f'{name} identity/completion mismatch')
            return manifest
        try:
            smoke=out.with_name(out.name+'-preflight')
            run_stage('preflight',smoke,['--seeds','42','--max-events','128'])
            manifest=run_stage('full',out,['--seeds','42','43','44'])
            expected=shared['selection']['semantic_pair_endpoint_query_count']
            if {s['seed'] for s in manifest['summaries']}!={42,43,44}:raise AssertionError('Missing round')
            import numpy as np
            for row in manifest['summaries']:
                if row['events']!=expected or row['debug_max_events'] is not None:raise AssertionError('Partial run')
                order=np.load(args.shared_dir/f"order_seed_{row['seed']}.npy",allow_pickle=False)
                events=0
                with (out/f"seed_{row['seed']}"/'trace.jsonl').open() as handle:
                    for events,line in enumerate(handle,1):
                        record=json.loads(line)
                        if record['event']!=events or record['query_id']!=int(order[events-1]):raise AssertionError('Trace order mismatch')
                        if record['hit'] and record['feedback_calls']:raise AssertionError('Hit received feedback')
                if events!=expected:raise AssertionError('Truncated trace')
            if sha256(args.checkpoint)!=checkpoint_hash or sha256(args.shared_dir/'manifest.json')!=shared_hash:
                raise AssertionError('Frozen checkpoint or subset changed')
            metrics={}
            for key in ('hit_rate','precision','recall_tpr','fpr'):
                values=[r[key] for r in manifest['summaries']]
                metrics[key]={'mean':statistics.mean(values),'sample_std':statistics.stdev(values),'per_seed':values}
            values=[r['high_level_metrics']['net_tokens_saved_per_evaluated_query'] for r in manifest['summaries']]
            metrics['net_tokens_saved_per_evaluated_query']={
                'mean':statistics.mean(values),'sample_std':statistics.stdev(values),'per_seed':values}
            write_json(out/'aggregate.json',{'complete':True,'checkpoint_sha256':checkpoint_hash,
                'shared_manifest_sha256':shared_hash,'events_per_round':expected,'seeds':[42,43,44],
                'total_events':sum(r['events'] for r in manifest['summaries']),'metrics':metrics,
                'net_saved_tokens_per_seed':[r['high_level_metrics']['net_saved_tokens'] for r in manifest['summaries']],
                'token_accounting':manifest['token_accounting'],
                'trace_order_and_no_hit_feedback_checks_passed':True,
                'comparison_note':'Compare only with systems rerun on this exact common subset; legacy full-set scores are not comparable'})
            passed=True
        except BaseException as exc:
            failure=traceback.format_exc()
            write_json(out.with_suffix('.error.json'),{'failed_unix':time.time(),'reason':str(exc),'traceback':failure})
        finally:
            if child is not None and child.poll() is None:child.kill();child.wait()
            elapsed=time.monotonic()-started
            ledger=json.loads(ledger_path.read_text())
            charge=next(x for x in ledger['charged_attempts'] if x['path']==charge_path)
            charge.update(charged_seconds=elapsed,provisional=False,reason='Completed common-subset MVR evaluation and preflight' if passed else 'Failed evaluation; partial elapsed time retained')
            write_json(ledger_path,ledger)
            publish('complete' if passed else 'failed',stages=stages,elapsed_seconds=elapsed,
                cumulative_charged_seconds=sum(x['charged_seconds'] for x in ledger['charged_attempts']),
                aggregate=str(out/'aggregate.json') if passed else None,error=str(out.with_suffix('.error.json')) if failure else None)
    return 0 if passed else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'results/mvr_cache/training/formal-resume-1/splitter.ckpt')
    p.add_argument('--shared-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--budget-seconds',type=int)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args();args.out=args.out.resolve();args.shared_dir=args.shared_dir.resolve()
    if args.worker:return worker(args)
    if args.out.exists() or args.out.with_suffix('.launch.json').exists():raise FileExistsError('Fresh output required')
    if not args.checkpoint.is_file() or not (args.shared_dir/'manifest.json').is_file():raise FileNotFoundError('Missing checkpoint/shared manifest')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
    env.pop('PYTHONPATH',None)
    command=[shutil.which('nohup') or '/usr/bin/nohup',sys.executable,'-u',str(Path(__file__).resolve()),
        '--worker','--checkpoint',str(args.checkpoint.resolve()),'--shared-dir',str(args.shared_dir),
        '--out',str(args.out)]
    if args.budget_seconds:command+=['--budget-seconds',str(args.budget_seconds)]
    with args.out.with_suffix('.nohup.log').open('x') as log:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,
            stderr=subprocess.STDOUT,close_fds=True,start_new_session=True)
    record={'pid':process.pid,'started_unix':time.time(),'command':command,
        'out':str(args.out),'status':str(args.out.with_suffix('.status.json')),'independent_os_session':True}
    write_json(args.out.with_suffix('.launch.json'),record)
    write_json(ROOT/'results/mvr_cache/active-evaluation.json',record)
    print(json.dumps(record,indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
