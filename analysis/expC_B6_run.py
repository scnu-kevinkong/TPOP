#!/usr/bin/env python3
import json,os,sys,subprocess,shutil,argparse
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_run as E
R=E.R; ANN=E.ANN; PY=E.PY; man=E.man; probe_idx=E.probe_idx
def jobs():
    return [dict(tag=f'expC_{mk}_{world}_{pol}_b6',mk=mk,world=world,pol=pol)
            for world in ['C1','C2'] for pol in ['follow','search'] for mk in ['q27','glmH']]
def run_job(j,simurl,portb,W=10):
    tag=j['tag']; mk=j['mk']; world=j['world']; pol=j['pol']
    env,base,mname=E.model_env(mk,simurl)
    for k in ['PEOPLEJOIN_FREE_KEEP_QUEUE','PEOPLEJOIN_FREE_NEUTRAL','PEOPLEJOIN_FORCE_H1','PEOPLEJOIN_OPTION_ID']:
        env.pop(k,None)
    env['PEOPLEJOIN_STOP_AFTER_CONTACTS']='6'
    probe=f'{ANN}/probe_C_{world}.json'
    args=['--probe-file',probe,'--indices-file',f'{ANN}/probe_indices.json','--max-contacts','6']
    if pol=='search': args += ['--mask']
    outdir=f'{R}/topk2_{tag}_outputs'; metfile=f'{R}/topk2_{tag}_metrics.json'
    print(f'START {tag} W={W}',flush=True)
    for attempt in range(1,4):
        bad=[i for i in probe_idx if not E.valid(f'{outdir}/{man[i]}.datum.json')]
        if not bad: break
        print(f'{tag} attempt{attempt} missing={len(bad)}',flush=True)
        tmp=f'/tmp/expCB6_miss_{tag}_{attempt}.json'; json.dump(bad,open(tmp,'w'))
        ww=min(W,max(1,len(bad))); E.kill_ports(portb,portb+ww+2)
        procs=[]; logs=[]
        for w in range(ww):
            lf=open(f'{R}/logs/expCB6_{tag}_w{w}.log','a'); logs.append(lf)
            cmd=[PY,'run_planner_tagged.py','--worker',str(w),'--workers',str(ww),'--mode','topk2',
                 '--tag','_'+tag,'--port-base',str(portb),'--base-url',base,'--model-name',mname,
                 '--sim-model','Qwen3.8-27B','--sim-base-url',simurl,'--attempt',str(10+attempt)]+args+['--indices-file',tmp]
            procs.append((subprocess.Popen(cmd,cwd=R,env=env,stdout=lf,stderr=subprocess.STDOUT),lf))
        for p,lf in procs: p.wait(); lf.close()
    remaining=[i for i in probe_idx if not E.valid(f'{outdir}/{man[i]}.datum.json')]
    print(f'GEN_DONE {tag} remaining={len(remaining)}',flush=True)
    menv=os.environ.copy(); menv.update({'PYTHONPATH':'.:src','PATH':'/root/work/ICML2027/hiddenbench_env/bin:'+menv.get('PATH',''),
        'NLTK_DATA':'/root/work/ICML2027/nltk_data','NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'})
    for attempt in range(1,3):
        if os.path.exists(metfile):
            try:
                d=json.load(open(metfile)); cnt=d['reference_overlap_using_llm']['reference_overlap_using_llm_count']
                if cnt==len(probe_idx): break
            except Exception: pass
        with open(f'{R}/logs/expCB6_score_{tag}.log','a') as lf:
            subprocess.run([PY,'score_parallel.py','--inputs',outdir,'--base-url',simurl,'--shards','8','--out',metfile,'--tag','expCB6_'+tag],cwd=R,env=menv,stdout=lf,stderr=subprocess.STDOUT)
    try:
        d=json.load(open(metfile)); cnt=d['reference_overlap_using_llm']['reference_overlap_using_llm_count']; match=round(d['reference_overlap_using_llm']['reference_overlap_using_llm'],2)
    except Exception: cnt=0; match=None
    print(f'SCORED {tag} n={cnt} Match={match}',flush=True)
    shutil.rmtree(f'{R}/logs/planner_topk2_{tag}',ignore_errors=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--lane',type=int,required=True); ap.add_argument('--lanes',type=int,default=3)
    ap.add_argument('--portb',type=int,default=60000); ap.add_argument('--sim',required=True); a=ap.parse_args()
    js=jobs(); mine=[j for i,j in enumerate(js) if i%a.lanes==a.lane]
    print('lane jobs',[j['tag'] for j in mine],flush=True)
    for idx,j in enumerate(mine):
        try: run_job(j,a.sim,a.portb+idx*10)
        except Exception as e: print('ERROR',j['tag'],repr(e),flush=True)
    print('EXPCB6_LANE_DONE',flush=True)
if __name__=='__main__': main()
