#!/usr/bin/env python3
import json,os,sys,subprocess,shutil,argparse
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_run as E
R=E.R; ANN=E.ANN; PY=E.PY; man=E.man; probe_idx=E.probe_idx

def jobs():
    out=[]
    for rel in ['H','L']:
        for ev in ['S','W']:
            for cap in [2,6]:
                for pol in ['follow','search','free']:
                    out.append(dict(tag=f'cal_q27_{rel}_{ev}_{pol}_b{cap}', mk='q27', rel=rel, ev=ev, cap=cap, pol=pol))
    for rel in ['H','L']:
        for ev in ['S','W']:
            for cap in [2,6]:
                out.append(dict(tag=f'cal_glmH_{rel}_{ev}_free_b{cap}', mk='glmH', rel=rel, ev=ev, cap=cap, pol='free'))
    return out

def run_job(j,simurl,portb,W=10):
    tag=j['tag']; rel=j['rel']; ev=j['ev']; cap=j['cap']; pol=j['pol']; mk=j['mk']
    env,base,mname=E.model_env(mk,simurl)
    for k in ['PEOPLEJOIN_STOP_AFTER_CONTACTS','PEOPLEJOIN_MASK','PEOPLEJOIN_FREE_NEUTRAL','PEOPLEJOIN_FORCE_H1']:
        env.pop(k,None)
    probe=f"{ANN}/probe_cal_{rel}_{ev}.json"
    args=['--probe-file',probe,'--indices-file',f'{ANN}/probe_indices.json','--max-contacts',str(cap)]
    if pol=='follow':
        env['PEOPLEJOIN_STOP_AFTER_CONTACTS']='2'
    elif pol=='search':
        env['PEOPLEJOIN_STOP_AFTER_CONTACTS']='2'; args += ['--mask']
    elif pol=='free':
        env['PEOPLEJOIN_FREE_NEUTRAL']='1'; env['PEOPLEJOIN_FORCE_H1']='1'; args += ['--free']
    else: raise SystemExit('bad pol')
    outdir=f'{R}/topk2_{tag}_outputs'; metfile=f'{R}/topk2_{tag}_metrics.json'
    print(f'START {tag} cap={cap} W={W}',flush=True)
    for attempt in range(1,4):
        bad=[i for i in probe_idx if not E.valid(f'{outdir}/{man[i]}.datum.json')]
        if not bad: break
        print(f'{tag} attempt{attempt} missing={len(bad)}',flush=True)
        tmp=f'/tmp/cal_miss_{tag}_{attempt}.json'; json.dump(bad,open(tmp,'w'))
        ww=min(W,max(1,len(bad))); E.kill_ports(portb,portb+ww+2)
        procs=[]; logs=[]
        for w in range(ww):
            logf=open(f'{R}/logs/cal_{tag}_w{w}.log','a'); logs.append(logf)
            cmd=[PY,'run_planner_tagged.py','--worker',str(w),'--workers',str(ww),'--mode','topk2',
                 '--tag','_'+tag,'--port-base',str(portb),'--base-url',base,'--model-name',mname,
                 '--sim-model','Qwen3.8-27B','--sim-base-url',simurl,'--attempt',str(10+attempt)]+args+['--indices-file',tmp]
            p=subprocess.Popen(cmd,cwd=R,env=env,stdout=logf,stderr=subprocess.STDOUT)
            procs.append((p,logf))
        for p,lf in procs: p.wait(); lf.close()
    remaining=[i for i in probe_idx if not E.valid(f'{outdir}/{man[i]}.datum.json')]
    print(f'GEN_DONE {tag} remaining={len(remaining)}',flush=True)
    menv=os.environ.copy(); menv.update({'PYTHONPATH':'.:src','PATH':'/root/work/ICML2027/hiddenbench_env/bin:'+menv.get('PATH',''),
        'NLTK_DATA':'/root/work/ICML2027/nltk_data','NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'})
    ok=False
    for attempt in range(1,3):
        if os.path.exists(metfile):
            try:
                d=json.load(open(metfile)); cnt=d['reference_overlap_using_llm']['reference_overlap_using_llm_count']
                if cnt==len(probe_idx): ok=True; break
            except Exception: pass
        with open(f'{R}/logs/cal_score_{tag}.log','a') as lf:
            subprocess.run([PY,'score_parallel.py','--inputs',outdir,'--base-url',simurl,'--shards','8','--out',metfile,'--tag','cal_'+tag],cwd=R,env=menv,stdout=lf,stderr=subprocess.STDOUT)
    try:
        d=json.load(open(metfile)); cnt=d['reference_overlap_using_llm']['reference_overlap_using_llm_count']; match=round(d['reference_overlap_using_llm']['reference_overlap_using_llm'],2)
    except Exception: cnt=0; match=None
    print(f'SCORED {tag} n={cnt} Match={match}',flush=True)
    shutil.rmtree(f'{R}/logs/planner_topk2_{tag}',ignore_errors=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--lane',type=int,required=True); ap.add_argument('--lanes',type=int,default=3)
    ap.add_argument('--portb',type=int,default=18000); ap.add_argument('--sim',required=True)
    a=ap.parse_args(); js=jobs(); mine=[j for i,j in enumerate(js) if i%a.lanes==a.lane]
    print('lane jobs',[j['tag'] for j in mine],flush=True)
    for idx,j in enumerate(mine):
        try: run_job(j,a.sim,a.portb+idx*10)
        except Exception as e: print('ERROR',j['tag'],repr(e),flush=True)
    print(f'CAL_LANE{a.lane}_DONE',flush=True)
if __name__=='__main__': main()
