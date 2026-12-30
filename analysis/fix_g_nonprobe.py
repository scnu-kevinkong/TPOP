import json,os,subprocess,glob,shutil,time
R='/root/work/ICML2027/peoplejoin/runs/reactive_official'; ANN='/root/work/ICML2027/analysis'
PY='/root/work/ICML2027/hiddenbench_env/bin/python'
man={m['index']:m['datum_id'] for m in json.load(open(f'{R}/configs/planner_manifest.json'))}
rev={v:k for k,v in man.items()}
probe_idx=json.load(open(f'{ANN}/probe_indices.json'))
def probe_ok(f): return 'please provide the actual relevant records you have' in open(f,errors='ignore').read()
def model_env(mk, simurl):
    env=os.environ.copy()
    env.update({'PYTHONPATH':'.:src','PATH':'/root/work/ICML2027/hiddenbench_env/bin:'+env.get('PATH',''),
                'NLTK_DATA':'/root/work/ICML2027/nltk_data','NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,1,localhost' if False else '127.0.0.1,localhost'})
    for k in ['PLANNER_API_KEY','PEOPLEJOIN_NO_EXTRA_BODY','PEOPLEJOIN_DISABLE_THINKING','PEOPLEJOIN_FORCE_TEMPERATURE','PEOPLEJOIN_REASONING_EFFORT','PEOPLEJOIN_FREE_KEEP_QUEUE']:
        env.pop(k,None)
    if mk=='27B':
        env['PEOPLEJOIN_FREE_MAXTOKENS']='64'; base=simurl; mname='Qwen3.8-27B'
    else:
        env['PLANNER_API_KEY']=os.environ['GLM_API_KEY']; env['PEOPLEJOIN_NO_EXTRA_BODY']='1'
        env['PEOPLEJOIN_REASONING_EFFORT']='high'; env['PEOPLEJOIN_FREE_MAXTOKENS']='400'
        base=os.environ['GLM_BASE_URL']; mname='glm-5.4'
    env['PEOPLEJOIN_FREE_NEUTRAL']='1'
    return env,base,mname
jobs=[]
for mk,simurl,portb in [('27B','http://127.0.0.1:8002/v1','9940'),('glmH','http://127.0.0.1:8003/v1','9950')]:
    ms='27' if mk=='27B' else 'glm'
    for cond in ['G1','G2','G3','G4']:
        tag=f'r4_{ms}{cond}n'; out=f'{R}/topk2_{tag}_outputs'
        bad=[i for i in probe_idx if os.path.exists(f'{out}/{man[i]}.conversation.txt') and not probe_ok(f'{out}/{man[i]}.conversation.txt')]
        if bad: jobs.append((mk,cond,tag,simurl,portb,bad))
print('jobs',[(j[2],len(j[5])) for j in jobs], flush=True)
for mk,cond,tag,simurl,portb,bad in jobs:
    env,base,mname=model_env(mk,simurl)
    tmp=f'/tmp/nonprobe_{tag}.json'; json.dump(bad,open(tmp,'w'))
    W=min(8,len(bad))
    procs=[]
    for w in range(W):
        cmd=[PY,'run_planner_tagged.py','--worker',str(w),'--workers',str(W),'--mode','topk2','--tag','_'+tag,
             '--port-base',portb,'--base-url',base,'--model-name',mname,'--sim-model','Qwen3.8-27B',
             '--sim-base-url',simurl,'--indices-file',tmp,'--free','--attempt','60',
             '--probe-file',f'{ANN}/probe_{cond}n.json']
        log=open(f'{R}/logs/fixnp_{tag}_w{w}.log','a')
        procs.append((subprocess.Popen(cmd,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT),log))
    for p,l in procs: p.wait(); l.close()
    left=sum(1 for i in probe_idx if os.path.exists(f'{R}/topk2_{tag}_outputs/{man[i]}.conversation.txt') and not probe_ok(f'{R}/topk2_{tag}_outputs/{man[i]}.conversation.txt'))
    print('fixed',tag,'left_bad',left, flush=True)
    # rescore
    menv=os.environ.copy(); menv.update({'PYTHONPATH':'.:src','PATH':'/root/work/ICML2027/hiddenbench_env/bin:'+menv.get('PATH',''),
      'NLTK_DATA':'/root/work/ICML2027/nltk_data','NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'})
    with open(f'{R}/logs/fixnp_score_{tag}.log','a') as lf:
        subprocess.run([PY,'score_parallel.py','--inputs',f'{R}/topk2_{tag}_outputs','--base-url',simurl,'--shards','8',
                        '--out',f'{R}/topk2_{tag}_metrics.json','--tag','r4fixnp_'+tag],cwd=R,env=menv,stdout=lf,stderr=subprocess.STDOUT)
    print('scored',tag, flush=True)
print('ALL_FIX_DONE')
