#!/usr/bin/env python3
import json,os,sys,subprocess,shutil,argparse
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_run as E
R=E.R; ANN=E.ANN; PY=E.PY; man=E.man; probe_idx=E.probe_idx
LEVELS=['p014','p031','p037','p045','p050','p060','p067','p073','p086']
# compute actual p tags from probe filenames to avoid mismatch
def levels():
    import glob
    fs=sorted(glob.glob(f'{ANN}/probe_P0_p*.json'))
    return [os.path.basename(f).replace('probe_P0_','').replace('.json','') for f in fs]
def jobs():
    out=[]; lv=levels()
    for mk in ['q27','glmH']:
        for lv1 in lv:
            out.append(dict(tag=f'expP0_{mk}_{lv1}_free_b2',mk=mk,lv=lv1))
    return out
def run_job(j,simurl,portb,W=10):
    tag=j['tag']; mk=j['mk']; lv=j['lv']
    env,base,mname=E.model_env(mk,simurl)
    for k in ['PEOPLEJOIN_STOP_AFTER_CONTACTS','PEOPLEJOIN_OPTION_ID']: env.pop(k,None)
    env.update({'PEOPLEJOIN_FREE_NEUTRAL':'1','PEOPLEJOIN_FORCE_H1':'1','PEOPLEJOIN_FREE_KEEP_QUEUE':'1'})
    probe=f'{ANN}/probe_P0_{lv}.json'
    args=['--probe-file',probe,'--indices-file',f'{ANN}/probe_indices.json','--free','--max-contacts','2']
    outdir=f'{R}/topk2_{tag}_outputs'
    print(f'START {tag} W={W}',flush=True)
    for attempt in range(1,4):
        bad=[i for i in probe_idx if not E.valid(f'{outdir}/{man[i]}.datum.json')]
        if not bad: break
        print(f'{tag} attempt{attempt} missing={len(bad)}',flush=True)
        tmp=f'/tmp/expP0_miss_{tag}_{attempt}.json'; json.dump(bad,open(tmp,'w'))
        ww=min(W,max(1,len(bad))); E.kill_ports(portb,portb+ww+2)
        procs=[]; logs=[]
        for w in range(ww):
            lf=open(f'{R}/logs/expP0g_{tag}_w{w}.log','a'); logs.append(lf)
            cmd=[PY,'run_planner_tagged.py','--worker',str(w),'--workers',str(ww),'--mode','topk2',
                 '--tag','_'+tag,'--port-base',str(portb),'--base-url',base,'--model-name',mname,
                 '--sim-model','Qwen3.8-27B','--sim-base-url',simurl,'--attempt',str(10+attempt)]+args+['--indices-file',tmp]
            procs.append((subprocess.Popen(cmd,cwd=R,env=env,stdout=lf,stderr=subprocess.STDOUT),lf))
        for p,lf in procs: p.wait(); lf.close()
    remaining=[i for i in probe_idx if not E.valid(f'{outdir}/{man[i]}.datum.json')]
    print(f'GEN_DONE {tag} remaining={len(remaining)}',flush=True)
    # no scoring: choices are read from outputs; judge not needed for P0 autonomous choice
    shutil.rmtree(f'{R}/logs/planner_topk2_{tag}',ignore_errors=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--lane',type=int,required=True); ap.add_argument('--lanes',type=int,default=3)
    ap.add_argument('--portb',type=int,default=36000); ap.add_argument('--sim',required=True); a=ap.parse_args()
    js=jobs(); mine=[j for i,j in enumerate(js) if i%a.lanes==a.lane]
    print('lane jobs',len(mine),[j['tag'] for j in mine],flush=True)
    for idx,j in enumerate(mine):
        try: run_job(j,a.sim,a.portb+idx*10)
        except Exception as e: print('ERROR',j['tag'],repr(e),flush=True)
    print('EXPP0G_LANE_DONE',flush=True)
if __name__=='__main__': main()
