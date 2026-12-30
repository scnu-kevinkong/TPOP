import json, os, sys, time, subprocess, shutil

R='/root/work/ICML2027/peoplejoin/runs/reactive_official'
ANN='/root/work/ICML2027/analysis'
PY='/root/work/ICML2027/hiddenbench_env/bin/python'
REPO='/root/work/ICML2027/peoplejoin/peoplejoin'

def valid(p):
    try:
        if os.path.getsize(p) <= 100: return False
        json.load(open(p)); return True
    except Exception:
        return False

def main():
    mk, task, tag, simurl, portb = sys.argv[1:6]
    W = int(sys.argv[6]) if len(sys.argv)>6 else 8
    isG = task.startswith('G')
    idxlist = json.load(open(f'{ANN}/probe_indices.json' if isG else f'{ANN}/redirection_100_indices.json'))
    man = {m['index']:m['datum_id'] for m in json.load(open(f'{R}/configs/planner_manifest.json'))}
    if isG:
        mode='topk2'
    else:
        mode='topk2' if task.endswith('2') else 'topk'
    outdir=f'{R}/{mode}_{tag}_outputs'
    metfile=f'{R}/{mode}_{tag}_metrics.json'
    os.makedirs(outdir, exist_ok=True)

    env=os.environ.copy()
    env.update({'PYTHONPATH':'.:src','PATH':'/root/work/ICML2027/hiddenbench_env/bin:'+env.get('PATH',''),
                'NLTK_DATA':'/root/work/ICML2027/nltk_data','NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'})
    for k in ['PLANNER_API_KEY','PEOPLEJOIN_NO_EXTRA_BODY','PEOPLEJOIN_DISABLE_THINKING','PEOPLEJOIN_FORCE_TEMPERATURE','PEOPLEJOIN_REASONING_EFFORT','PEOPLEJOIN_FREE_KEEP_QUEUE']:
        env.pop(k,None)
    # delete stray runner-env vars not needed
    if mk=='27B':
        base=simurl; mname='Qwen3.8-27B'
        env['PEOPLEJOIN_FREE_MAXTOKENS']='64'
    elif mk=='glmH':
        base=os.environ['GLM_BASE_URL']; mname='glm-5.4'
        env['PLANNER_API_KEY']=os.environ['GLM_API_KEY']
        env['PEOPLEJOIN_NO_EXTRA_BODY']='1'
        env['PEOPLEJOIN_REASONING_EFFORT']='high'
        env['PEOPLEJOIN_FREE_MAXTOKENS']='400'
    else:
        raise SystemExit('bad mk')
    env['PEOPLEJOIN_FREE_NEUTRAL']='1'
    if not isG:
        env['PEOPLEJOIN_FREE_KEEP_QUEUE']='1'

    extra=[]
    if isG:
        probe=f'{ANN}/probe_{task}n.json'
        extra += ['--probe-file', probe, '--indices-file', f'{ANN}/probe_indices.json']
    else:
        extra += ['--indices-file', f'{ANN}/redirection_100_indices.json']
        if task.startswith('m'): extra.append('--mask')
        if task.endswith('5'): extra += ['--topk-k','5']
    tagarg='_'+tag
    print(f'START {tag} {mk} {task} mode={mode} W={W}', flush=True)
    missing_idx=None
    for attempt in range(1,5):
        bad=[i for i in idxlist if not valid(f'{outdir}/{man[i]}.datum.json')]
        if not bad:
            break
        print(f'{tag} attempt{attempt} missing={len(bad)}', flush=True)
        tmp=f'/tmp/r4miss_{tag}.json'; json.dump(bad, open(tmp,'w'))
        procs=[]
        for w in range(W):
            log=open(f'{R}/logs/r4fix_{tag}_w{w}.log','a')
            cmd=[PY,'run_planner_tagged.py','--worker',str(w),'--workers',str(W),'--mode',mode,
                 '--tag',tagarg,'--port-base',str(portb),'--base-url',base,'--model-name',mname,
                 '--sim-model','Qwen3.8-27B','--sim-base-url',simurl,
                 '--indices-file',tmp,'--free','--attempt',str(30+attempt)] + extra
            p=subprocess.Popen(cmd,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT)
            procs.append((p,log))
        for p,log in procs:
            p.wait(); log.close()
    remaining=[i for i in idxlist if not valid(f'{outdir}/{man[i]}.datum.json')]
    print(f'GEN_DONE {tag} remaining={len(remaining)}', flush=True)
    # score
    menv=os.environ.copy()
    menv.update({'PYTHONPATH':'.:src','PATH':'/root/work/ICML2027/hiddenbench_env/bin:'+menv.get('PATH',''),
                 'NLTK_DATA':'/root/work/ICML2027/nltk_data','NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'})
    ok=False
    for s in range(2):
        cmd=[PY,'score_parallel.py','--inputs',outdir,'--base-url',simurl,'--shards','8','--out',metfile,'--tag','r4_'+tag]
        with open(f'{R}/logs/r4fix_score_{tag}.log','a') as lf:
            subprocess.run(cmd,cwd=R,env=menv,stdout=lf,stderr=subprocess.STDOUT)
        try:
            d=json.load(open(metfile)); cnt=d['reference_overlap_using_llm']['reference_overlap_using_llm_count']
            if cnt==len(idxlist): ok=True; break
        except Exception: pass
    print(f'SCORED {tag} ok={ok}', flush=True)
    # clean task logs to save disk
    shutil.rmtree(f'{R}/logs/planner_{mode}_{tag}', ignore_errors=True)

if __name__=='__main__':
    main()
