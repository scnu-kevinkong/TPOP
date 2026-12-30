#!/usr/bin/env python3
import json,os,sys,subprocess,shutil,argparse
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_run as E
R=E.R; ANN=E.ANN; PY=E.PY; man=E.man; probe_idx=E.probe_idx
def jobs():
    out=[]
    # Qwen3.8 repeat only (original expBP0_q27_* already exists)
    for conf in ['SD','DS']:
        for order in ['FN','NF']:
            out.append(dict(tag=f'expBP0rep_q27_{conf}_{order}_free_b2',mk='q27',conf=conf,order=order))
    # Qwen4-max original + repeat
    for prefix in ['expBP0','expBP0rep']:
        for conf in ['SD','DS']:
            for order in ['FN','NF']:
                out.append(dict(tag=f'{prefix}_qw_{conf}_{order}_free_b2',mk='qw',conf=conf,order=order))
    return out
def run_job(j,simurl,portb,W=10):
    tag=j['tag']; mk=j['mk']; conf=j['conf']; order=j['order']
    env,base,mname=E.model_env(mk,simurl)
    env['PEOPLEJOIN_FREE_MAXTOKENS']='128'
    for k in ['PEOPLEJOIN_STOP_AFTER_CONTACTS','PEOPLEJOIN_OPTION_ID']: env.pop(k,None)
    env.update({'PEOPLEJOIN_FREE_NEUTRAL':'1','PEOPLEJOIN_FORCE_H1':'1','PEOPLEJOIN_FREE_KEEP_QUEUE':'1'})
    probe=f'{ANN}/probe_BP0_{conf}_{order}.json'
    args=['--probe-file',probe,'--indices-file',f'{ANN}/probe_indices.json','--free','--max-contacts','2']
    outdir=f'{R}/topk2_{tag}_outputs'
    print(f'START {tag} W={W}',flush=True)
    for attempt in range(1,4):
        bad=[i for i in probe_idx if not E.valid(f'{outdir}/{man[i]}.datum.json')]
        if not bad: break
        print(f'{tag} attempt{attempt} missing={len(bad)}',flush=True)
        tmp=f'/tmp/expBP0qwen_miss_{tag}_{attempt}.json'; json.dump(bad,open(tmp,'w'))
        ww=min(W,max(1,len(bad))); E.kill_ports(portb,portb+ww+2)
        procs=[]; logs=[]
        for w in range(ww):
            lf=open(f'{R}/logs/expBP0qwen_{tag}_w{w}.log','a'); logs.append(lf)
            cmd=[PY,'run_planner_tagged.py','--worker',str(w),'--workers',str(ww),'--mode','topk2',
                 '--tag','_'+tag,'--port-base',str(portb),'--base-url',base,'--model-name',mname,
                 '--sim-model','Qwen3.8-27B','--sim-base-url',simurl,'--attempt',str(10+attempt)]+args+['--indices-file',tmp]
            procs.append((subprocess.Popen(cmd,cwd=R,env=env,stdout=lf,stderr=subprocess.STDOUT),lf))
        for p,lf in procs: p.wait(); lf.close()
    print(f'GEN_DONE {tag} remaining={sum(1 for i in probe_idx if not E.valid(f"{outdir}/{man[i]}.datum.json"))}',flush=True)
    shutil.rmtree(f'{R}/logs/planner_topk2_{tag}',ignore_errors=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--lane',type=int,required=True); ap.add_argument('--lanes',type=int,default=3)
    ap.add_argument('--portb',type=int,default=65000); ap.add_argument('--sim',required=True); a=ap.parse_args()
    js=jobs(); mine=[j for i,j in enumerate(js) if i%a.lanes==a.lane]
    print('lane jobs',len(mine),[j['tag'] for j in mine],flush=True)
    for idx,j in enumerate(mine):
        try: run_job(j,a.sim,a.portb+idx*10)
        except Exception as e: print('ERROR',j['tag'],repr(e),flush=True)
    print('EXBP0QWEN_LANE_DONE',flush=True)
if __name__=='__main__': main()
