#!/usr/bin/env python3
import json,os,sys,subprocess,shutil,random,argparse
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_run as E
R=E.R; ANN=E.ANN; PY=E.PY; man=E.man; IDX=E.probe_idx
def jobs():
    out=[]
    for mk in ['glmH','dspro']:
        for run in [1,2]:
            for conf in ['SD','DS']:
                for order in ['FN','NF']:
                    out.append(dict(tag=f'expBINT{run}_{mk}_{conf}_{order}_free_b2',mk=mk,run=run,conf=conf,order=order))
    return out
def arm_env(mk,simurl):
    if mk=='dspro':
        env,base,mname=E.model_env('ds',simurl); env['PEOPLEJOIN_MODEL']='deepseek-v4-pro'; mname='deepseek-v4-pro'; env['PEOPLEJOIN_FREE_MAXTOKENS']='128'
    else:
        env,base,mname=E.model_env('glmH',simurl); env['PEOPLEJOIN_FREE_MAXTOKENS']='400'
    for k in ['PEOPLEJOIN_STOP_AFTER_CONTACTS','PEOPLEJOIN_OPTION_ID']: env.pop(k,None)
    env.update({'PEOPLEJOIN_FREE_NEUTRAL':'1','PEOPLEJOIN_FORCE_H1':'1','PEOPLEJOIN_FREE_KEEP_QUEUE':'1'})
    return env,base,mname
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--sim',required=True); ap.add_argument('--workers',type=int,default=2); a=ap.parse_args()
    # shared shuffled task order for all arms
    order=list(IDX); random.Random(20261228).shuffle(order); idxfile='/tmp/expBINT_indices.json'; json.dump(order,open(idxfile,'w'))
    js=jobs(); procs=[]; logs=[]; started=[]; import time
    for i,j in enumerate(js):
        tag=j['tag']; mk=j['mk']; conf=j['conf']; order_c=j['order']
        env,base,mname=arm_env(mk,a.sim)
        outdir=f'{R}/topk2_{tag}_outputs'
        lf=open(f'{R}/logs/expBINT_{tag}.log','w'); logs.append(lf)
        cmd=[PY,'run_planner_tagged.py','--worker','0','--workers',str(a.workers),'--mode','topk2',
             '--tag','_'+tag,'--port-base',str(60200+i*10),'--base-url',base,'--model-name',mname,
             '--sim-model','Qwen3.8-27B','--sim-base-url',a.sim,'--attempt','11',
             '--probe-file',f'{ANN}/probe_BP0_{conf}_{order_c}.json','--indices-file',idxfile,
             '--free','--max-contacts','2']
        # run_planner_tagged only accepts one --worker per process; launch one process per worker
        procs.append((i,j,lf,cmd,env))
    # launch all arm-worker processes simultaneously
    running=[]; t0=time.time(); print('LAUNCH_ALL',len(js),'arms',a.workers,'workers each',flush=True)
    for i,j,lf,cmd,env in procs:
        for w in range(a.workers):
            c=cmd.copy(); c[c.index('--worker')+1]=str(w)
            # use different worker tag? same output dir intended; run_planner uses worker to partition indices
            p=subprocess.Popen(c,cwd=R,env=env,stdout=lf,stderr=subprocess.STDOUT)
            running.append((p,j,tag if False else j['tag'],w))
    for p,j,tag,w in running:
        p.wait()
    for lf in logs: lf.close()
    print('ALL_DONE elapsed',round(time.time()-t0,1),'s',flush=True)
    # verify all
    missing=[]
    for j in js:
        tag=j['tag']; outdir=f'{R}/topk2_{tag}_outputs'
        bad=[idx for idx in IDX if not E.valid(f'{outdir}/{man[idx]}.datum.json')]
        print('VERIFY',tag,'missing',len(bad),flush=True)
        if bad: missing.append((tag,bad))
    print('MISSING_GROUPS',len(missing),flush=True)
if __name__=='__main__': main()
