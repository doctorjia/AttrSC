"""Paired scheduling experiment on immutable copies of formal checkpoints.

Only scheduling gates are added outside timed decide/score/update calls. The
unchanged formal worker, adapters, parameters, orders and live services execute
every request. Trial artifacts remain separate from all official results.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_stream.checkpoint import atomic_json, Codec, digest

OUT = Path(__file__).parent
FORMAL = ROOT / 'results/attrsc_lmarena_streaming_v2/p5_formal'
METHODS = ('attrsc', 'gptcache', 'cortex', 'krites', 'vcache', 'gencache')
ENV = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
       'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
       'TOKENIZERS_PARALLELISM': 'false', 'PYTHONHASHSEED': '0',
       'PYTHONUNBUFFERED': '1', 'HF_HUB_OFFLINE': '1'}
CHILDREN = []


def member(tagged, key):
    return next(v for k, v in tagged['items'] if k == key)


def read(path):
    return json.loads(Path(path).read_text())


def live(pid):
    try:
        os.kill(pid, 0)
        stat = Path(f'/proc/{pid}/stat').read_text()
        return stat.split(') ', 1)[1].split()[0] != 'Z'
    except (ProcessLookupError, FileNotFoundError):
        return False


def log(message):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), message, flush=True)


def current_hash():
    spec = importlib.util.spec_from_file_location('formal_cli', ROOT/'scripts/run_attrsc_lmarena_streaming.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.implementation_hash()


def mark_status(**values):
    prior = read(OUT/'status.json') if (OUT/'status.json').exists() else {}
    atomic_json(OUT/'status.json', {**prior, **values, 'updated_at': time.time()})


def worker(args):
    import warnings
    warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')
    from benchmarks.lmarena_stream.runner import BundleSource
    from benchmarks.lmarena_stream.formal import run_trial
    manifest = read(args.directory/'campaign.json')
    assert current_hash() == manifest.get('active_implementation_sha256', manifest['implementation_sha256'])
    job = next(j for j in manifest['jobs'] if j['id'] == args.job)
    trial = args.directory/'runs'/args.job
    runtime = trial/'probe'
    runtime.mkdir(exist_ok=True)
    cursor = read(args.directory/'probe-plan.json')['cursors'][job['method']]
    original = BundleSource.examples

    def gated_examples(source, seed):
        for position, example in enumerate(original(source, seed)):
            if position == cursor:
                atomic_json(runtime/'ready.json', {'at': time.time(), 'pid': os.getpid(), 'cursor': cursor})
                # No current query reaches the policy before its scheduling gate.
                while not (runtime/'release.json').exists():
                    time.sleep(.025)
                atomic_json(runtime/'started.json', {'at': time.time(), 'cursor': cursor})
            yield example

    BundleSource.examples = gated_examples
    started = time.time()
    try:
        result = run_trial(args.directory, args.job, stop_after=cursor+args.queries)
        assert result['status'] == 'interrupted'
        assert result['summary']['requests'] == cursor+args.queries
        atomic_json(runtime/'done.json', {'at': time.time(), 'worker_started_at': started,
                                        'requests': result['summary']['requests'], 'status': 'ok'})
    except BaseException:
        atomic_json(runtime/'error.json', {'at': time.time(), 'traceback': traceback.format_exc()})
        raise


def freeze():
    before = read(OUT/'before.json')
    deadline = time.monotonic()+3600
    while live(before['supervisor_pid']) or any(live(v['pid']) for v in before['workers'].values()):
        if time.monotonic() > deadline:
            raise TimeoutError('Formal workers did not finish their safe boundaries; no forced kill permitted.')
        mark_status(phase='waiting_for_formal_boundary', active=[k for k,v in before['workers'].items() if live(v['pid'])])
        time.sleep(5)
    c = read(FORMAL/'campaign.json')
    assert current_hash() == c.get('active_implementation_sha256', c['implementation_sha256'])
    base = OUT/'frozen'
    base.mkdir()
    atomic_json(base/'campaign.json', c)
    jobs = [j for j in c['jobs'] if j['reference'] and j['seed']==42 and j['method'] in METHODS]
    preserved, cursors = {}, {}
    for job_id, old in before['workers'].items():
        src = FORMAL/'runs'/job_id
        pointer = read(src/'checkpoints/current.json')
        generation = src/'checkpoints'/pointer['generation']
        manifest = read(generation/'manifest.json')
        raw = read(generation/'state.json')
        cursor = member(member(raw, 'engine'), 'cursor')
        status = read(src/'status.json')
        assert cursor >= before['statuses'][job_id]['requests'], (job_id,cursor,before['statuses'][job_id])
        assert status['status'] == 'interrupted', (job_id,status)
        preserved[job_id] = {'cursor':cursor, 'generation':pointer['generation'],
                             'checkpoint_manifest_sha256':digest(generation/'manifest.json'),
                             'events_sha256':digest(src/'events.jsonl'),
                             'billing_sha256':digest(src/'billing.jsonl')}
        if job_id not in {j['id'] for j in jobs}:
            continue
        dst = base/'runs'/job_id
        (dst/'checkpoints'/pointer['generation']).mkdir(parents=True)
        for f in generation.iterdir():
            os.link(f,dst/'checkpoints'/pointer['generation']/f.name)
        atomic_json(dst/'checkpoints/current.json', pointer)
        # Event and billing files must be copied: trial startup truncates event tails.
        for name in ('events.jsonl','billing.jsonl'):
            shutil.copy2(src/name,dst/name)
        cursors[job_id.split('/')[0]] = cursor
    atomic_json(OUT/'preserved.json',preserved)
    plan = {'queries_per_method':32, 'methods':list(METHODS), 'cursors':cursors,
            'mode_order':['concurrent','serial','grouped','grouped','serial','concurrent'],
            'groups':[['attrsc','gptcache','krites','vcache'],['cortex'],['gencache']],
            'warm_start':'All six workers restore the same frozen boundary before release; model services stay resident.',
            'scope':'Non-MVR scheduling probe only; real LLM calls, unchanged algorithms; not formal benchmark results.'}
    atomic_json(base/'probe-plan.json',plan)
    atomic_json(OUT/'plan.json',plan)
    log('Formal progress safely saved; frozen six-method checkpoint copies created: '+str(cursors))
    return c,jobs,plan


def clone_round(name,jobs,plan):
    base=OUT/'frozen';dest=OUT/'rounds'/name
    dest.mkdir(parents=True)
    shutil.copy2(base/'campaign.json',dest/'campaign.json')
    shutil.copy2(base/'probe-plan.json',dest/'probe-plan.json')
    for j in jobs:
        src=base/'runs'/j['id'];dst=dest/'runs'/j['id']
        (dst/'checkpoints').mkdir(parents=True)
        pointer=read(src/'checkpoints/current.json')
        (dst/'checkpoints'/pointer['generation']).mkdir()
        for f in (src/'checkpoints'/pointer['generation']).iterdir():
            os.link(f,dst/'checkpoints'/pointer['generation']/f.name)
        shutil.copy2(src/'checkpoints/current.json',dst/'checkpoints/current.json')
        for n in ('events.jsonl','billing.jsonl'):
            shutil.copy2(src/n,dst/n)
    return dest


def wait_until(processes,predicate,timeout,description):
    deadline=time.monotonic()+timeout
    while not predicate():
        for method,(proc,d) in processes.items():
            if (d/'probe/error.json').exists():
                raise RuntimeError(f'{description}: {method}: '+read(d/'probe/error.json')['traceback'])
            if proc.poll() is not None and proc.returncode:
                raise RuntimeError(f'{description}: {method} exited {proc.returncode}; inspect {d}/worker.log')
        if time.monotonic()>deadline:
            raise TimeoutError(description)
        time.sleep(.1)


def semantic_signature(event):
    return {k:event.get(k) for k in ('position','query_id','kind','prompt_sha256','answer_sha256',
            'candidate_entry_id','baseline_estimate','feedback_reason','real_observations')} | {
            'equivalent':event['score']['equivalent'],
            'admissions':event['report']['admissions'],
            'synthetic_anchors':event['report']['synthetic_anchors'],
            'training_stop_reason_counts':event['report']['training_stop_reason_counts']}


def summarize(dest,jobs,plan,mode,timestamps):
    result={'mode':mode,'directory':str(dest),'timestamps':timestamps,'methods':{}}
    for j in jobs:
        m=j['method'];d=dest/'runs'/j['id'];cursor=plan['cursors'][m]
        events=[json.loads(l) for l in (d/'events.jsonl').open() if l.strip()]
        window=events[cursor:]
        assert len(window)==plan['queries_per_method']
        assert [e['position'] for e in window]==list(range(cursor,cursor+len(window)))
        signatures=[semantic_signature(e) for e in window]
        costs=collections.defaultdict(collections.Counter)
        for event in window:
            for cost in event['costs']:
                costs[cost['category']].update({k:v for k,v in cost.items() if k!='category'})
        ready=read(d/'probe/ready.json')['at'];start=read(d/'probe/started.json')['at'];end=read(d/'probe/done.json')['at']
        result['methods'][m]={'queries':len(window),'ready_at':ready,'started_at':start,'finished_at':end,
            'active_wall_seconds':end-start,'queue_seconds':start-ready,
            'phase_seconds':{k:sum(e[k+'_seconds'] for e in window) for k in ('serving','scoring','feedback','update')},
            'costs':{k:dict(v) for k,v in costs.items()},
            'signature_sha256':hashlib.sha256(json.dumps(signatures,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'signatures':signatures,'score_similarities':[e['score']['similarity'] for e in window]}
    result['workload_makespan_seconds']=max(v['finished_at'] for v in result['methods'].values())-timestamps['first_release_at']
    result['total_probe_seconds']=time.time()-timestamps['round_started_at']
    result['summed_active_worker_seconds']=sum(v['active_wall_seconds'] for v in result['methods'].values())
    atomic_json(dest/'measurement.json',result)
    return result


def run_round(index,mode,jobs,plan):
    name=f'{index+1:02d}_{mode}';mark_status(phase='preparing_round',round=name)
    dest=clone_round(name,jobs,plan);processes={};started=time.time()
    atomic_json(dest/'services-before.json',service_state())
    for j in jobs:
        d=dest/'runs'/j['id'];f=(d/'worker.log').open('wb')
        proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'worker','--directory',str(dest),
            '--job',j['id'],'--queries',str(plan['queries_per_method'])],cwd=ROOT,env=ENV,
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        f.close();CHILDREN.append(proc);processes[j['method']]=(proc,d)
    wait_until(processes,lambda:all((d/'probe/ready.json').exists() for _,d in processes.values()),300,'restore all workers')
    groups=([[m] for m in METHODS] if mode=='serial' else [list(METHODS)] if mode=='concurrent' else plan['groups'])
    first=None
    for i,group in enumerate(groups):
        at=time.time();first=at if first is None else first
        for m in group:
            atomic_json(processes[m][1]/'probe/release.json',{'at':at,'group':i})
        mark_status(phase='running_round',round=name,group=group,first_release_at=first)
        log(f'{name}: released {group}')
        wait_until(processes,lambda:all((processes[m][1]/'probe/done.json').exists() for m in group),1800,f'{name}: {group}')
        log(f'{name}: group completed after {time.time()-at:.1f} seconds')
    for proc,d in processes.values():
        proc.wait(timeout=30)
        if proc.returncode:
            raise RuntimeError(f'Worker failed after completion: {d}')
    result=summarize(dest,jobs,plan,mode,{'round_started_at':started,'first_release_at':first})
    atomic_json(dest/'services-after.json',service_state())
    log(f'{name}: total workload makespan {result["workload_makespan_seconds"]:.1f} seconds')
    return result


def service_state():
    import httpx
    output={}
    for port in (6388,6389):
        response=httpx.get(f'http://127.0.0.1:{port}/api/ps',timeout=10,trust_env=False)
        response.raise_for_status();output[str(port)]=response.json()
    return output


def verify_formal():
    saved=read(OUT/'preserved.json')
    for job_id,s in saved.items():
        d=FORMAL/'runs'/job_id;pointer=read(d/'checkpoints/current.json')
        assert pointer['generation']==s['generation']
        assert digest(d/'checkpoints'/s['generation']/'manifest.json')==s['checkpoint_manifest_sha256']
        assert digest(d/'events.jsonl')==s['events_sha256']
        assert digest(d/'billing.jsonl')==s['billing_sha256']
    return {'verified_at':time.time(),'all_seven_formal_checkpoints_unchanged_during_probe':True,
            'cursors':{j:s['cursor'] for j,s in saved.items()}}


def resume():
    before=read(OUT/'before.json')
    if live(before['supervisor_pid']):
        return {'status':'original_supervisor_still_exiting','pid':before['supervisor_pid']}
    # No official implementation/configuration changes are made by this probe.
    result=subprocess.run([sys.executable,str(ROOT/'scripts/run_attrsc_lmarena_streaming.py'),
        'launch','--directory',str(FORMAL)],cwd=ROOT,env=ENV,capture_output=True,text=True,check=True)
    receipt={'at':time.time(),'launch':json.loads(result.stdout.strip())}
    atomic_json(OUT/'resume.json',receipt)
    log('Original formal campaign resumed: '+result.stdout.strip())
    return receipt


def controller():
    results=[];resumed=False
    mark_status(phase='starting',controller_pid=os.getpid())
    try:
        c,jobs,plan=freeze()
        atomic_json(OUT/'services-initial.json',service_state())
        for i,mode in enumerate(plan['mode_order']):
            results.append(run_round(i,mode,jobs,plan))
            atomic_json(OUT/'measurements.json',results)
        baseline=results[0]['methods'];comparisons=[]
        for i,r in enumerate(results):
            comparisons.append({'round':i+1,'mode':r['mode'],'methods':{m:{
                'same_semantic_trace':v['signature_sha256']==baseline[m]['signature_sha256'],
                'max_score_delta':max(abs(a-b) for a,b in zip(v['score_similarities'],baseline[m]['score_similarities']))}
                for m,v in r['methods'].items()}})
        integrity=verify_formal()
        atomic_json(OUT/'integrity.json',{'formal':integrity,'probe_trace_comparisons':comparisons})
        all_equal=all(v['same_semantic_trace'] for x in comparisons for v in x['methods'].values())
        grouped=collections.defaultdict(list)
        for r in results:grouped[r['mode']].append(r['workload_makespan_seconds'])
        import statistics
        summaries={m:{'seconds':v,'mean_seconds':statistics.mean(v),'min_seconds':min(v),'max_seconds':max(v)} for m,v in grouped.items()}
        winner=min(summaries,key=lambda m:summaries[m]['mean_seconds']) if all_equal else None
        atomic_json(OUT/'summary.json',{'modes':summaries,'winner':winner,'all_semantic_traces_equal':all_equal,
            'queries_per_method_per_round':plan['queries_per_method'],'rounds':len(results),
            'scope':'Six non-MVR methods; unchanged code, exact same checkpoint/input window; no scan/vector optimizations.',
            'limitations':['Short current-state windows; not a full-stream or MVR-training scheduling validation.',
                'Model services shared within each mode; counterbalanced two repetitions reduce cache/order bias.',
                'Startup/restoration standardized by preloading all six workers; workload makespan includes final checkpoints.']})
        mark_status(phase='completed',winner=winner)
    except BaseException:
        atomic_json(OUT/'error.json',{'at':time.time(),'traceback':traceback.format_exc()})
        mark_status(phase='failed')
        traceback.print_exc()
        raise
    finally:
        # Never leave duplicate profiling workers running alongside resumed trials.
        for proc in CHILDREN:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
        for proc in CHILDREN:
            if proc.poll() is None:
                proc.wait(timeout=900)
        if (OUT/'preserved.json').exists():
            atomic_json(OUT/'formal-preservation-before-resume.json',verify_formal())
        receipt=resume()
        mark_status(resume=receipt)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['run','worker','resume'])
    parser.add_argument('--directory',type=Path)
    parser.add_argument('--job')
    parser.add_argument('--queries',type=int)
    args=parser.parse_args()
    if args.command=='worker':worker(args)
    elif args.command=='resume':resume()
    else:controller()
