#!/usr/bin/env python3
"""Reconcile costs/storage of completed formal calibration runs, read-only.

Running trajectories and shared preparation/judging costs are explicitly outside
this snapshot. Replay generation-token estimates are separate from real calls.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_paper.jsonl import read_jsonl
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.run_attrsc_calibration_campaign import read,validate_plan,validate_acceptance,completed_job


def require(value,message):
    if not value: raise ValueError(message)


def suspension_annotations(root, job_id, binding):
    """Attach verified human pause provenance without altering raw measurements."""
    annotations=[]
    for launch_path in sorted((root/'resumptions').glob('*/launch.json')):
        launch=read(launch_path)
        item=launch.get('timing_annotation')
        if not item: continue
        require(content_id({k:v for k,v in launch.items() if k!='launch_id'})==launch['launch_id'],
                'resumption launch identity changed')
        path=Path(item['path'])
        require(sha256(path)==item['sha256'], 'resumption timing annotation changed')
        annotation=read(path)
        require(content_id({k:v for k,v in annotation.items() if k!='annotation_id'})==annotation['annotation_id'],
                'timing annotation identity changed')
        if annotation['job_id']!=job_id: continue
        require(annotation['run_binding']==binding and annotation['raw_logs_unchanged'] is True,
                'timing annotation run identity changed')
        pause_item=launch['pause_receipt']
        require(sha256(Path(pause_item['path']))==pause_item['sha256'], 'pause evidence changed')
        pause=read(pause_item['path'])
        require(content_id({k:v for k,v in pause.items() if k!='pause_id'})==pause['pause_id']
                and pause['run_binding']==binding and pause['current_job']['job_id']==job_id
                and pause['paused_at_hkt']==annotation['paused_at_hkt'], 'pause identity mismatch')
        resumed=[e['SIGCONT_at_hkt'] for e in launch['process_resume_events'] if e['role']=='worker']
        require(resumed==[annotation['resumed_at_hkt']], 'worker resumption time mismatch')
        seconds=(datetime.fromisoformat(annotation['resumed_at_hkt'])-
                 datetime.fromisoformat(annotation['paused_at_hkt'])).total_seconds()
        require(seconds>0 and abs(seconds-annotation['suspension_seconds'])<1e-6,
                'suspension interval mismatch')
        annotations.append({'annotation':{**item,'annotation_id':annotation['annotation_id']},
            'resumption_launch':str(launch_path),'pause_receipt':pause_item,
            'paused_at_hkt':annotation['paused_at_hkt'],'resumed_at_hkt':annotation['resumed_at_hkt'],
            'suspension_seconds':seconds,'timing_use':annotation['timing_use']})
    return annotations


def summarize(root):
    stages=read(root/'campaign-stages.json')
    scoped=bool(stages.get('active_scope_amendment'))
    if scoped:
        from scripts.attrsc_campaign_scope import load_active,verify_completion
        queue,scope,reg,acceptance=load_active(root)
    else:
        queue=read(root/'m3/calibration-queue.json')
        reg=validate_plan(root,queue)
        acceptance=validate_acceptance(root,reg)
    controller=root/stages['m3_controller_directory']
    records=[]
    for job in queue['jobs']:
        jid=content_id(job)
        receipt_path=controller/'job-receipts'/f'{jid}.json'
        if not receipt_path.exists(): continue
        receipt=read(receipt_path)
        if scoped: verify_completion(root,job,queue,scope,reg,acceptance,receipt_path)
        require(content_id({k:v for k,v in receipt.items() if k!='receipt_id'})==receipt['receipt_id']
            and receipt['job_id']==jid and receipt['queue_id']==queue['queue_id']
            and receipt['status']=='COMPLETE_RAW_TRAJECTORY','completion receipt identity changed')
        result=completed_job(job,reg,acceptance)
        run=Path(job['output'])
        pointer=read(run/'checkpoint-archive.json')
        archive=Path(pointer['archive'])
        arc=read(Path(pointer['receipt']))
        require(content_id({k:v for k,v in arc.items() if k!='receipt_id'})==arc['receipt_id']
            and arc['receipt_id']==receipt['checkpoint_archive']['receipt_id']==pointer['receipt_id']
            and arc['archive_sha256']==sha256(archive)==receipt['checkpoint_archive']['archive_sha256']
            and pointer['status']=='CHECKPOINTS_ARCHIVED','completed checkpoint archive changed')
        timing, decisions=Counter(),Counter()
        B,H_tokens,T_gen,N=0,0,0,0
        for event in read_jsonl(run/'trace.jsonl'):
            N+=1;B+=event['baseline_tokens'];decisions[event['kind']]+=1
            if event['kind']=='hit': H_tokens+=event['baseline_tokens']
            elif event['kind']=='miss': T_gen+=event['baseline_tokens']
            else: raise ValueError('invalid HIT/MISS record')
            for key in ('lookup_seconds','update_seconds','online_seconds','audit_hash_seconds'):
                timing[key]+=event[key]
        require(N==result['events']==8542 and H_tokens+T_gen==B,'replay token accounting does not reconcile')
        measured=read(receipt['measurement_receipt']['path'] if scoped else controller/'diagnostics'/f'{jid}-receipt.json')
        suspensions=suspension_annotations(root,jid,result['binding'])
        records.append({'job_id':jid,'method':job['method'],'config_id':job['config_id'],'seed':job['seed'],
            'completion_receipt_id':receipt['receipt_id'],'run_binding':result['binding'],
            'execution_origin':receipt.get('execution_origin','ORIGINAL_FORMAL_TRAJECTORY'),
            'carried_forward_from':receipt.get('carried_forward_from'),
            'events':N,'decisions':dict(decisions),'replay_baseline_tokens_B':B,
            'replay_miss_generation_tokens_Tgen':T_gen,'gross_reused_tokens_before_validity':H_tokens,
            'valid_reused_tokens':None,'validity_status':'NOT_SCORED_FORMAL_AUDIT_PENDING',
            'physical_llm_usage':result['llm_usage'],'physical_embedding_usage':result['embedding_usage'],
            'wall_seconds_runner_including_setup_and_export':measured['wall_seconds'],
            'recorded_user_suspensions':suspensions,
            'timing_qualification':('RAW_TIMING_HAS_SUSPENSION_OVERLAP; wall/event/GPU elapsed fields '
                'spanning the recorded pause are not unqualified active latency; no subtraction applied.'
                if suspensions else 'No user suspension recorded in verified resumption receipts.'),
            'event_timing_sums_seconds':dict(timing),'sampled_peaks':measured['sampled_peaks'],
            'storage':{'uncompressed_at_archive_bytes':arc['uncompressed_bytes'],'archive_bytes':archive.stat().st_size,
                'retained_live_files_bytes':sum(p.stat().st_size for p in run.rglob('*') if p.is_file()),
                'checkpoint_bytes_preserved_in_archive':receipt['checkpoint_archive']['checkpoint_bytes_in_archive'],
                'archive_sha256':arc['archive_sha256']},
            'artifacts':{'trace_sha256':sha256(run/'trace.jsonl'),'result_sha256':sha256(run/'result.json'),
                         'completion_receipt_sha256':sha256(receipt_path)}})
    llm,emb=Counter(),Counter()
    for row in records:
        llm.update(row['physical_llm_usage']);emb.update(row['physical_embedding_usage'])
    return {'status':'RECONCILED_COMPLETED_RAW_CALIBRATION_COST_SNAPSHOT',
        'protocol_id':reg['protocol_id'],'queue_id':queue['queue_id'],'acceptance_id':acceptance['acceptance_id'],
        'scope_id':queue.get('scope_id'),
        'completed_raw_trajectories':len(records),'planned_raw_trajectories':len(queue['jobs']),
        'physical_llm_totals_completed_only':dict(llm),'physical_embedding_totals_completed_only':dict(emb),
        'records':records,'currency_cost':None,'currency_status':'NOT_EXPOSED; not zero',
        'exclusions':['Running/queued trajectories; absent records are not zero-cost completed work.',
            'Shared frozen vector/token/reference preparation; M2 engineering; all Terra/Qwen/Llama offline auditing.',
            'Validity-based credit and operating-point eligibility remain unknown until formal independent evaluation.'],
        'timing_note':'Timing fields have nested/different measurement endpoints; do not add lookup/update to online_seconds. Audit hashing is separately measured orchestration overhead. Preserve raw timings and qualify each recorded user suspension; this snapshot does not derive active latency by subtraction.',
        'storage_note':'Archive inventory measures the complete run. measured_child disk_after_bytes measures its diagnostics directory, not the run directory.',
        'formal_analysis_or_acceptance_issued':False,'model_calls_by_this_summarizer':0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    root=args.root.resolve()
    result=summarize(root)
    stamp=datetime.now(ZoneInfo('Asia/Hong_Kong'))
    result['at_hkt']=stamp.isoformat();result['summarizer_sha256']=sha256(Path(__file__))
    result['snapshot_id']=content_id(result)
    output=root/'m3/cost-snapshots'/f'{stamp.strftime("%Y%m%dT%H%M%S")}.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    require(not output.exists(),'preserve earlier cost snapshots')
    atomic_json(output,result)
    atomic_json(root/'m3/formal-cost-ledger.json',{'snapshot':str(output),'snapshot_id':result['snapshot_id'],
        'snapshot_sha256':sha256(output),'completed_raw_trajectories':len(result['records']),'at_hkt':stamp.isoformat()})
    print(json.dumps({'snapshot':str(output),'completed_raw_trajectories':len(result['records']),
        'llm':result['physical_llm_totals_completed_only'],'embedding':result['physical_embedding_totals_completed_only']}))


if __name__=='__main__':main()
