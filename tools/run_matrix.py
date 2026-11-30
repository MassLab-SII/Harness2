"""Bounded campaign runner. New episode directories, immutable identities, no zero fill."""
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from harness2.cli import verify_sources,sha,read_execution,environment_source_hash
from harness2.config import HarnessConfig
from harness2.history import REASONING_REPLAY
from harness2.records import validate_episode_record
from harness2.judge import CompletionJudge
from harness2.runner import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','model','base-url','env-config','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--key-env',default='BENCHMARK_API_KEY');p.add_argument('--parameters');p.add_argument('--osworld-root')
    p.add_argument('--harness-id',action='append');p.add_argument('--task-id',action='append')
    p.add_argument('--concurrency',type=int,default=4);p.add_argument('--execute',action='store_true')
    p.add_argument('--reasoning-replay',choices=REASONING_REPLAY,required=True)
    p.add_argument('--request-timeout',type=int,required=True)
    p.add_argument('--completion-judge-config',required=True)
    args=p.parse_args()
    if not 1<=args.concurrency<=32:p.error('concurrency must be in [1,32]')
    plan_path=Path(args.plan).resolve();plan=json.loads(plan_path.read_text())
    ids=[c['id'] for c in plan['conditions']];tasks=plan['task_ids']
    chosen=args.harness_id or ids;chosen_tasks=args.task_id or tasks
    if len(set(chosen))!=len(chosen) or len(set(chosen_tasks))!=len(chosen_tasks):p.error('duplicate selection')
    if set(chosen)-set(ids) or set(chosen_tasks)-set(tasks):p.error('unknown harness/task')
    count=len(chosen)*len(chosen_tasks)*plan['repeats']
    print(json.dumps({'mode':'execute' if args.execute else 'preview','episodes':count,'model':args.model,'concurrency':args.concurrency}),flush=True)
    if not args.execute:return
    source_sha=verify_sources()
    if source_sha!=plan['source_manifest_sha256']:raise ValueError('source differs from execution plan')
    if not os.environ.get(args.key_env):p.error('missing credential environment variable')
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=True)
    # A file lock prevents duplicate launchers for this output. Progress JSON
    # alone is never treated as proof that a process is alive.
    lock=(output/'campaign.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    params=json.loads(Path(args.parameters).read_text()) if args.parameters else {}
    judge_identity=CompletionJudge.from_config(args.completion_judge_config).identity()
    # Resolve expected task identity once per selected task, before any worker.
    expected_configs = {}
    for harness in chosen:
        rows = [c for c in plan['conditions'] if c['id'] == harness]
        if len(rows) != 1: raise ValueError('ambiguous harness in plan')
        config = HarnessConfig(**{k: v for k, v in rows[0].items() if k != 'id'})
        if config.id != harness: raise ValueError('harness identity mismatch')
        expected_configs[harness] = config.to_dict()
    expected_tasks = {}
    for task_id in chosen_tasks:
        _, _, task, row = read_execution(plan_path, chosen[0], task_id)
        expected_tasks[task_id] = (
            hashlib.sha256(json.dumps(task, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            row['sha256'])
    environment = json.loads(Path(args.env_config).read_text())
    mode = environment.get('backend', 'remote')
    if mode == 'local':
        if not args.osworld_root: raise ValueError('local backend needs --osworld-root')
        environment_sha = environment_source_hash(args.osworld_root)
    elif mode == 'remote':
        # This is only the local adapter identity, not remote image provenance.
        environment_sha = sha(ROOT / 'harness2/backend.py')
    else:
        raise ValueError('unknown environment backend')
    identity={'plan_sha256':sha(plan_path),'source_manifest_sha256':source_sha,'model':args.model,
        'provider_endpoint_sha256':hashlib.sha256(args.base_url.encode()).hexdigest(),'provider_parameters':params,
        'environment_config_sha256':sha(args.env_config),'harness_ids':chosen,'task_ids':chosen_tasks,'repeats':plan['repeats'],
        'suite_sha256':plan['suite_sha256'],'osworld_source_sha256':environment_sha,'reasoning_replay':args.reasoning_replay,
        'provider_request':{'timeout_seconds':args.request_timeout,'transport_retries':2},'completion_judge':judge_identity}
    manifest_path=output/'campaign.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())!=identity:raise ValueError('campaign identity changed')
    else:write_json(manifest_path,identity)
    jobs=[]
    for repeat in range(plan['repeats']):
        for ti,task in enumerate(chosen_tasks):
            offset=(ti+repeat)%len(chosen)
            for harness in chosen[offset:]+chosen[:offset]:jobs.append((harness,task,repeat))
    (output/'launcher_logs').mkdir(exist_ok=True)
    completed=0;existing=0;infra=[];pending=[]
    def destination(job):
        h,t,r=job;return output/h/f'repeat_{r}'/t
    def expected_record(job):
        h,t,r = job
        keys = ('model','plan_sha256','source_manifest_sha256','provider_endpoint_sha256',
                'provider_parameters','environment_config_sha256','suite_sha256','osworld_source_sha256','reasoning_replay','provider_request','completion_judge')
        return {'task_id': t, 'harness_id': h, 'config': expected_configs[h],
                'task_sha256': expected_tasks[t][0],
                'provenance': {**{k: identity[k] for k in keys}, 'repeat': r,
                               'source_task_sha256': expected_tasks[t][1]}}
    for job in jobs:
        dest=destination(job)
        if not dest.exists(): pending.append(job);continue
        if not (dest/'result.json').exists() or not (dest/'manifest.json').exists():
            raise ValueError('incomplete episode requires review: '+str(dest))
        m=json.loads((dest/'manifest.json').read_text());prov=m.get('provenance',{})
        result=json.loads((dest/'result.json').read_text())
        if (result.get('status')!='scored' or result.get('score') is None
            or any(e.get('kind')=='cleanup_error' for e in result.get('events',[]))):
            raise ValueError('existing episode requires infrastructure review: '+str(dest))
        validate_episode_record(m, result, expected=expected_record(job))
        existing+=1
    total_pending=len(pending);cursor=0;active={};fatal=False;stop_requested=False
    def progress(status):
        write_json(output/'progress.json',{'status':status,'pid':os.getpid(),'planned':count,
            'existing_results':existing,'new_results':completed,'remaining_unstarted':total_pending-cursor,
            'active':[{'harness_id':j[0],'task_id':j[1],'repeat':j[2]} for j in active.values()],
            'infrastructure_failures':infra,'updated_at':time.time()})
    def launch(job):
        h,t,r=job;dest=destination(job)
        cmd=[sys.executable,'-B','-m','harness2','run','--plan',str(plan_path),'--harness-id',h,
             '--task-id',t,'--model',args.model,'--base-url',args.base_url,'--key-env',args.key_env,
             '--repeat',str(r),'--reasoning-replay',args.reasoning_replay,'--request-timeout',str(args.request_timeout),'--completion-judge-config',str(Path(args.completion_judge_config).resolve()),'--env-config',str(Path(args.env_config).resolve()),'--output',str(dest)]
        if args.parameters:cmd.extend(['--parameters',str(Path(args.parameters).resolve())])
        if args.osworld_root:cmd.extend(['--osworld-root',str(Path(args.osworld_root).resolve())])
        log=output/'launcher_logs'/f'{h}__{r}__{t}.log'
        with log.open('a') as stream:
            returned=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if returned.returncode!=0 or not (dest/'result.json').exists():
            return {'status':'launcher_error','task_id':t,'harness_id':h}
        return json.loads((dest/'result.json').read_text())
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        while cursor<total_pending or active:
            stop_requested=stop_requested or (output/'STOP_DISPATCH').exists()
            while not fatal and not stop_requested and cursor<total_pending and len(active)<args.concurrency:
                job=pending[cursor];cursor+=1;active[pool.submit(launch,job)]=job
            progress('draining_after_infrastructure_failure' if fatal else 'draining_requested' if stop_requested else 'running')
            if not active:break
            done,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
            for future in done:
                job=active.pop(future)
                try:
                    result=future.result()
                    if result.get('status') != 'launcher_error':
                        manifest=json.loads((destination(job)/'manifest.json').read_text())
                        validate_episode_record(manifest,result,expected=expected_record(job))
                except Exception as exc:result={'status':'launcher_error','error_type':type(exc).__name__}
                completed+=1
                print(json.dumps({'harness':job[0],'task':job[1],'status':result['status'],'score':result.get('score'),'decisions':result.get('decisions')}),flush=True)
                if result['status'] != 'scored' or any(e.get('kind')=='cleanup_error' for e in result.get('events',[])):
                    infra.append({'job':job,'status':result['status']});fatal=True
    progress('infrastructure_review_required' if fatal else 'dispatch_stopped' if stop_requested else 'completed')
    if fatal:raise SystemExit(2)

if __name__=='__main__':main()
