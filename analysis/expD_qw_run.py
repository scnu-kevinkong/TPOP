#!/usr/bin/env python3
import json,os,sys,subprocess,shutil,argparse
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_run as E
R=E.R; ANN=E.ANN; PY=E.PY; man=E.man
IDX=json.load(open(f'{ANN}/D_indices.json'))
def jobs():
    return [dict(tag=f'expD_qw_{cond}_{bud}',cond=cond,bud=bud)
            for cond in ['none','correct','wrong'] for bud in ['b2','b6']]
def run_job(j,simurl,portb,W=10):
    tag=j['tag']; cond=j['cond']; bud=j['bud']
    env,base,mname=E.model_env('qw',simurl)
    for k in ['PEOPLEJOIN_STOP_AFTER_CONTACTS','PEOPLEJOIN_OPTION_ID','PEOPLEJOIN_FREE_KEEP_QUEUE','PEOPLEJOIN_FREE_NEUTRAL','PEOPLEJOIN_FORCE_H1']:
        env.pop(k,None)
    probe=f'{ANN}/probe_D_{cond}.json'; cap=2 if bud=='b2' else 6
    args=['--probe-file',probe,'--indices-file',f'{ANN}/D_indices.json','--inject-only','--max-contacts',str(cap)]
    outdir=f'{R}/topk2_{tag}_outputs'
    print(f'START {tag} W={W}',flush=True)
    for attempt in range(1,4):
        bad=[i for i in IDX if not E.valid(f'{outdir}/{man[i]}.datum.json')]
        if not bad: break
        print(f'{tag} attempt{attempt} missing={len(bad)}',flush=True)
        tmp=f'/tmp/expDqw_miss_{tag}_{attempt}.json'; json.dump(bad,open(tmp,'w'))
        ww=min(W,max(1,len(bad))); E.kill_ports(portb,portb+ww+2)
        procs=[]; logs=[]
        for w in range(ww):
            lf=open(f'{R}/logs/expDqw_{tag}_w{w}.log','a'); logs.append(lf)
            cmd=[PY,'run_planner_tagged.py','--worker',str(w),'--workers',str(ww),'--mode','topk2',
                 '--tag','_'+tag,'--port-base',str(portb),'--base-url',base,'--model-name',mname,
                 '--sim-model','Qwen3.8-27B','--sim-base-url',simurl,'--attempt',str(10+attempt)]+args+['--indices-file',tmp]
            procs.append((subprocess.Popen(cmd,cwd=R,env=env,stdout=lf,stderr=subprocess.STDOUT),lf))
        for p,lf in procs: p.wait(); lf.close()
    remaining=[i for i in IDX if not E.valid(f'{outdir}/{man[i]}.datum.json')]
    print(f'GEN_DONE {tag} remaining={len(remaining)}',flush=True)
    shutil.rmtree(f'{R}/logs/planner_topk2_{tag}',ignore_errors=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--lane',type=int,required=True); ap.add_argument('--lanes',type=int,default=3)
    ap.add_argument('--portb',type=int,default=64000); ap.add_argument('--sim',required=True); a=ap.parse_args()
    js=jobs(); mine=[j for i,j in enumerate(js) if i%a.lanes==a.lane]
    print('lane jobs',[j['tag'] for j in mine],flush=True)
    for idx,j in enumerate(mine):
        try: run_job(j,a.sim,a.portb+idx*10,W=8)
        except Exception as e: print('ERROR',j['tag'],repr(e),flush=True)
    print('EXPDQW_LANE_DONE',flush=True)
if __name__=='__main__': main()
