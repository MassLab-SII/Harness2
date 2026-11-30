import argparse
import hashlib
import json
from pathlib import Path
import sys
from . import __version__
from .config import HarnessConfig,matrix,FORMATS,LEGACY_FORMATS,TOOL_GROUPS,HISTORIES,IMAGE_COUNTS,RESOLUTIONS,SELECTIONS,DEFAULT_MAX_DECISIONS
from .prompt import render_prompt
from .protocol import decode_response
from .tools import ToolGroup
from .runner import run_episode,write_json
from .history import REASONING_REPLAY
from .suite import load_suite,load_task

ROOT=Path(__file__).resolve().parents[1]
# The fixed 55-task OSWorld scope used in the paper, shipped with the repository.
DEFAULT_SUITE=ROOT/'suites/osworld55/suite.json'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_sources():
    path=ROOT/'SOURCE_MANIFEST.json';data=json.loads(path.read_text())
    for row in data['files']:
        target=(ROOT/row['path']).resolve()
        if ROOT.resolve() not in target.parents or sha(target)!=row['sha256']:
            raise ValueError('source manifest mismatch: '+row['path'])
    actual={str(p.relative_to(ROOT)) for folder in ('harness2','tools','tests') for p in (ROOT/folder).rglob('*.py')}
    declared={r['path'] for r in data['files'] if r['path'].endswith('.py')}
    if actual!=declared: raise ValueError('source manifest has missing or extra source files')
    return sha(path)

def environment_source_hash(root):
    files=sorted((Path(root).resolve()/'desktop_env').rglob('*.py'))
    if not files: raise ValueError('OSWorld root must contain desktop_env')
    rows=[(str(p.relative_to(Path(root).resolve())),sha(p)) for p in files]
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()

def harness_flags(p):
    p.add_argument('--format',choices=FORMATS+LEGACY_FORMATS,default='native_tool_calls')
    p.add_argument('--tools',choices=TOOL_GROUPS,default='unified_schema')
    p.add_argument('--images',choices=IMAGE_COUNTS,type=int,default=5)
    p.add_argument('--history',choices=HISTORIES,default='full')
    p.add_argument('--resolution',choices=RESOLUTIONS,default='1920x1080')

def read_execution(plan_path,harness_id,task_id):
    source_sha=verify_sources();plan=json.loads(Path(plan_path).read_text());suite_path=Path(plan['suite_path'])
    if plan['source_manifest_sha256']!=source_sha: raise ValueError('source differs from frozen plan')
    if sha(suite_path)!=plan['suite_sha256']: raise ValueError('suite differs from frozen plan')
    rows=[c for c in plan['conditions'] if c['id']==harness_id]
    if len(rows)!=1: raise ValueError('unknown harness ID')
    config=HarnessConfig(**{k:v for k,v in rows[0].items() if k!='id'})
    if config.id!=harness_id: raise ValueError('harness identity mismatch')
    suite=load_suite(suite_path);rows=[r for r in suite['tasks'] if r['id']==task_id]
    if len(rows)!=1 or task_id not in plan['task_ids']: raise ValueError('unknown task ID')
    return plan,config,load_task(suite_path,rows[0]),rows[0]

def run_from_args(args):
    from .backend import OSWorldBackend,RemoteOSWorldBackend
    from .provider import ChatCompletionProvider
    from .judge import CompletionJudge
    import os
    plan,config,task,row=read_execution(args.plan,args.harness_id,args.task_id)
    if not 0<=args.repeat<plan['repeats']: raise ValueError('repeat out of range')
    if Path(args.output).exists(): raise FileExistsError(args.output)
    if not os.environ.get(args.key_env): raise ValueError('missing credential variable')
    params=json.loads(Path(args.parameters).read_text()) if args.parameters else {}
    env_args=json.loads(Path(args.env_config).read_text())
    if not 30<=args.request_timeout<=3600: raise ValueError('request timeout must be in [30, 3600] seconds')
    provider=ChatCompletionProvider(args.model,args.base_url,args.key_env,params,timeout=args.request_timeout)
    judge=CompletionJudge.from_config(args.completion_judge_config)
    backend_name=env_args.pop('backend','remote')
    if backend_name=='remote':
        backend=RemoteOSWorldBackend(**env_args,pause_seconds=config.pause_seconds,job_id='harness2-'+__version__+'-'+args.task_id)
        env_sha=sha(ROOT/'harness2/backend.py')
    elif backend_name=='local':
        if not args.osworld_root: raise ValueError('local backend needs --osworld-root')
        env_sha=environment_source_hash(args.osworld_root)
        sys.path.insert(0,str(Path(args.osworld_root).resolve()))
        from desktop_env.desktop_env import DesktopEnv
        waits={k:env_args.pop(k) for k in ('setup_wait_seconds','grade_wait_seconds') if k in env_args}
        env_args.update(action_space='pyautogui',require_a11y_tree=False,require_terminal=False)
        backend=OSWorldBackend(DesktopEnv(**env_args),config.pause_seconds,**waits)
    else: raise ValueError('unknown environment backend')
    return run_episode(config,task,provider,backend,args.output,{
        'model':args.model,'repeat':args.repeat,'provider_parameters':params,'suite_sha256':plan['suite_sha256'],
        'source_manifest_sha256':verify_sources(),'osworld_source_sha256':env_sha,
        'environment_config_sha256':sha(args.env_config),'provider_endpoint_sha256':hashlib.sha256(args.base_url.encode()).hexdigest(),
        'source_task_sha256':row['sha256'],'development_exposure':row.get('development_exposure'),
        'runtime_verified_before_run':row.get('runtime_verified',False),'plan_sha256':sha(args.plan),
        'reasoning_replay':args.reasoning_replay,
        'provider_request':{'timeout_seconds':args.request_timeout,'transport_retries':provider.retries},
        'completion_judge':judge.identity()},reasoning_replay=args.reasoning_replay,completion_judge=judge)

def main(argv=None):
    p=argparse.ArgumentParser(description='Harness^2 '+__version__+': cross-harness evaluation of GUI agents on OSWorld')
    commands=p.add_subparsers(dest='command',required=True)
    prompt=commands.add_parser('prompt');harness_flags(prompt)
    dec=commands.add_parser('decode');harness_flags(dec);dec.add_argument('--response',required=True)
    plan=commands.add_parser('matrix');plan.add_argument('--suite',default=str(DEFAULT_SUITE));plan.add_argument('--output',required=True)
    plan.add_argument('--selection',choices=('main126',),default='main126')
    plan.add_argument('--repeats',type=int,default=1);plan.add_argument('--max-decisions',type=int,default=DEFAULT_MAX_DECISIONS)
    run=commands.add_parser('run')
    for name in ('plan','harness-id','task-id','model','base-url','env-config','output'):run.add_argument('--'+name,required=True)
    run.add_argument('--key-env',default='BENCHMARK_API_KEY');run.add_argument('--parameters');run.add_argument('--osworld-root')
    run.add_argument('--repeat',type=int,default=0)
    # Required: replay provider reasoning fields, or omit them (e.g. GPT/Claude).
    run.add_argument('--reasoning-replay',choices=REASONING_REPLAY,required=True)
    # Required: per-attempt socket timeout for non-streaming model requests.
    run.add_argument('--request-timeout',type=int,required=True)
    # Required: JSON with base_url, model, token_file (mode 600) for the completion judge.
    run.add_argument('--completion-judge-config',required=True)
    check=commands.add_parser('validate');check.add_argument('--suite',default=str(DEFAULT_SUITE))
    report=commands.add_parser('report');report.add_argument('--results',required=True);report.add_argument('--reference',default=HarnessConfig().id)
    # Table 1 metrics from a score matrix file: {configs, tasks, models: [{id, label, scores[config][task]}]}.
    scores=commands.add_parser('metrics');scores.add_argument('--scores',required=True);scores.add_argument('--markdown',action='store_true')
    args=p.parse_args(argv)
    if args.command=='prompt': print(render_prompt(args.format,ToolGroup(args.tools,tuple(map(int,args.resolution.split('x'))))))
    elif args.command=='decode':
        from dataclasses import asdict
        group=ToolGroup(args.tools,tuple(map(int,args.resolution.split('x'))));raw=Path(args.response).read_text()
        if args.format=='native_tool_calls':
            message=json.loads(raw);parsed=decode_response(message.get('content'),args.format,group.tools,message.get('tool_calls'))
        else: parsed=decode_response(raw,args.format,group.tools)
        calls=parsed.calls
        config=HarnessConfig(args.format,args.tools,args.images,args.history,args.resolution)
        print(json.dumps({'calls':[call.to_dict() for call in calls], 'completion':parsed.completion,
                          'execution':[] if parsed.completion else [asdict(plan) for plan in group.compile_calls(calls,*config.size)]},ensure_ascii=False,indent=2))
    elif args.command=='matrix':
        if args.repeats<1:p.error('repeats must be positive')
        suite_path=Path(args.suite).resolve();suite=load_suite(suite_path)
        for row in suite['tasks']:load_task(suite_path,row)
        configs=matrix(args.selection,max_decisions=args.max_decisions);n_tasks=suite['task_count']
        data={'plan_id':'harness2-'+__version__+'-'+args.selection,'selection':args.selection,'suite_path':str(suite_path),
              'suite_sha256':sha(suite_path),'conditions':[{'id':c.id,**c.to_dict()} for c in configs],
              'task_ids':[r['id'] for r in suite['tasks']],'repeats':args.repeats,
              'episodes_per_model':len(configs)*n_tasks*args.repeats,'execution_started':False,
              'reference_condition':HarnessConfig().id,'source_manifest_sha256':verify_sources(),
              'metrics':{'score':'upstream task grader or zero after three format failures',
                         'comparisons':'common model/task/repeat only'}}
        output=Path(args.output);output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',data)
        print(json.dumps({'conditions':len(configs),'tasks':n_tasks,'episodes_per_model':data['episodes_per_model']}))
    elif args.command=='validate':
        source_sha=verify_sources();suite=load_suite(args.suite)
        for row in suite['tasks']:load_task(args.suite,row)
        print(json.dumps({'valid':True,'tasks':suite['task_count'],'all_conditions':len(matrix()),'selected_conditions':len(matrix('main126')),'source_manifest_sha256':source_sha}))
    elif args.command=='report':
        from .report import aggregate
        print(json.dumps(aggregate(args.results,args.reference),ensure_ascii=False,indent=2))
    elif args.command=='metrics':
        from .metrics import score_file_metrics, markdown_table
        rows=score_file_metrics(args.scores)
        print(markdown_table(rows) if args.markdown else json.dumps(rows,ensure_ascii=False,indent=2))
    else: print(json.dumps(run_from_args(args),ensure_ascii=False))

if __name__=='__main__': main()
