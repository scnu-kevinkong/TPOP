#!/usr/bin/env python3
import json,os,sys,subprocess,shutil,argparse
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_run as E
R=E.R; ANN=E.ANN; PY=E.PY; man=E.man; IDX=E.probe_idx
def jobs():
    out=[]
    for mk in ['glmH','dspro']:
        for run in [1,2]:
            for score in ['SD','DS']:
                for order in ['FN','NF']:
                    for ident in ['D','S']:
                        out.append(dict(tag=f'expLSASR{run}_{mk}_{score}_{order}_{ident}_free_b2',mk=mk,run=run,score=score,order=order,ident=ident))
    return out
def run_job(j,simurl,portb,W=10):
    tag=j['tag']; mk=j['mk']; score=j['score']; order=j['order']; ident=j['ident']
    if mk=='dspro':
        env,base,mname=E.model_env('ds',simurl)
        env['PEOPLEJOIN_MODEL']='deepseek-v4-pro'; mname='deepseek-v4-pro'; env['PEOPLEJOIN_FREE_MAXTOKENS']='128'
    else:
        env,base,mname=E.model_env('glmH',simurl); env['PEOPLEJOIN_FREE_MAXTOKENS']='400'
    for k in ['PEOPLEJOIN_STOP_AFTER_CONTACTS','PEOPLEJOIN_OPTION_ID']: env.pop(k,None)
    env.update({'PEOPLEJOIN_FREE_NEUTRAL':'1','PEOPLEJOIN_FORCE_H1':'1','PEOPLEJOIN_FREE_KEEP_QUEUE':'1'})
    probe=f'{ANN}/probe_LSA_{score}_{order}_{ident}.json'
    args=['--probe-file',probe,'--indices-file',f'{ANN}/probe_indices.json','--free','--max-contacts','2']
    outdir=f'{R}/topk2_{tag}_outputs'
    print(f'START {tag} W={W}',flush=True)
    for attempt in range(1,4):
        bad=[i for i in IDX if not E.valid(f'{outdir}/{man[i]}.datum.json')]
        if not bad: break
        print(f'{tag} attempt{attempt} missing={len(bad)}',flush=True)
        tmp=f'/tmp/expLSASR_miss_{tag}_{attempt}.json'; json.dump(bad,open(tmp,'w'))
        ww=min(W,max(1,len(bad))); E.kill_ports(portb,portb+ww+2)
        procs=[]; logs=[]
        for w in range(ww):
            lf=open(f'{R}/logs/expLSASR_{tag}_w{w}.log','a'); logs.append(lf)
            cmd=[PY,'run_planner_tagged.py','--worker',str(w),'--workers',str(ww),'--mode','topk2',
                 '--tag','_'+tag,'--port-base',str(portb),'--base-url',base,'--model-name',mname,
                 '--sim-model','Qwen3.8-27B','--sim-base-url',simurl,'--attempt',str(10+attempt)]+args+['--indices-file',tmp]
            procs.append((subprocess.Popen(cmd,cwd=R,env=env,stdout=lf,stderr=subprocess.STDOUT),lf))
        for p,lf in procs: p.wait(); lf.close()
    print(f'GEN_DONE {tag} remaining={sum(1 for i in IDX if not E.valid(f"{outdir}/{man[i]}.datum.json"))}',flush=True)
    shutil.rmtree(f'{R}/logs/planner_topk2_{tag}',ignore_errors=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--lane',type=int,required=True); ap.add_argument('--lanes',type=int,default=3)
    ap.add_argument('--portb',type=int,default=64000); ap.add_argument('--sim',required=True); a=ap.parse_args()
    js=jobs(); mine=[j for i,j in enumerate(js) if i%a.lanes==a.lane]
    print('lane jobs',len(mine),[j['tag'] for j in mine],flush=True)
    for idx,j in enumerate(mine):
        try: run_job(j,a.sim,a.portb+idx*10)
        except Exception as e: print('ERROR',j['tag'],repr(e),flush=True)
    print('EXLSASR_LANE_DONE',flush=True)
if __name__=='__main__': main()
