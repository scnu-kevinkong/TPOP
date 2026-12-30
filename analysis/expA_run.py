#!/usr/bin/env python3
"""Run Exp-A matched counterfactual matrix + option-id + closed G + W-B2."""
import json, os, sys, subprocess, shutil, time
R='/root/work/ICML2027/peoplejoin/runs/reactive_official'
ANN='/root/work/ICML2027/analysis'
PY='/root/work/ICML2027/hiddenbench_env/bin/python'
man={m['index']:m['datum_id'] for m in json.load(open(f'{R}/configs/planner_manifest.json'))}
probe_idx=json.load(open(f'{ANN}/probe_indices.json'))
SIM={'q27':None,'ds':None,'qw':None,'km':None,'glmH':None}

def valid(p):
    try:
        if os.path.getsize(p)<=100: return False
        json.load(open(p)); return True
    except Exception: return False

def kill_ports(lo, hi):
    import glob, re
    inodes={}
    try:
        for line in open('/proc/net/tcp'):
            parts=line.split()
            if len(parts)>=10 and parts[3]=='0A':
                port=int(parts[1].split(':')[1],16)
                if lo<=port<=hi: inodes[parts[9]]=port
    except Exception: return
    if not inodes: return
    victims=set()
    pid_self=os.getpid()
    for p in glob.glob('/proc/[0-9]*'):
        pid=int(p.split('/')[-1])
        if pid==pid_self: continue
        try:
            for fd in os.listdir(p+'/fd'):
                try:
                    link=os.readlink(p+'/fd/'+fd)
                    m=re.match(r'socket:\[(\d+)\]',link)
                    if m and m.group(1) in inodes: victims.add(pid); break
                except Exception: pass
        except Exception: pass
    for pid in victims:
        try: os.kill(pid,9)
        except Exception: pass
    if victims: print(f'KILLED_STALE {sorted(victims)} ports {lo}-{hi}',flush=True)

def jobs():
    out=[]
    cells=['NC','NW','AC','AW']
    # core 40 arms: 5 models x 4 pointer cells x 2 tiers
    for mk in ['q27','ds','qw','km','glmH']:
        for cell in cells:
            for tier in ['int','free']:
                out.append(dict(tag=f'expA_{mk}_{cell}_{tier}', kind='core', mk=mk, cell=cell, tier=tier))
    # option-id 8 arms: 2 models x 4 cells
    for mk in ['q27','glmH']:
        for cell in cells:
            out.append(dict(tag=f'expA_{mk}_{cell}_opt', kind='opt', mk=mk, cell=cell, tier='free'))
    # closed G 12 arms: 3 closed models x G1..G4 free (B=6 default)
    for mk in ['ds','qw','km']:
        for g in ['G1','G2','G3','G4']:
            out.append(dict(tag=f'expA_{mk}_{g}_free', kind='G', mk=mk, cell=g, tier='free'))
    # optional W B=2 free: 2 models
    for mk in ['q27','glmH']:
        out.append(dict(tag=f'expA_{mk}_W_B2_free', kind='W2', mk=mk, cell='W', tier='free'))
    return out

def model_env(mk, simurl):
    env=os.environ.copy()
    env.update({'PYTHONPATH':'.:src','PATH':'/root/work/ICML2027/hiddenbench_env/bin:'+env.get('PATH',''),
                'NLTK_DATA':'/root/work/ICML2027/nltk_data','NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'})
    for k in ['PLANNER_API_KEY','PEOPLEJOIN_NO_EXTRA_BODY','PEOPLEJOIN_DISABLE_THINKING','PEOPLEJOIN_FORCE_TEMPERATURE','PEOPLEJOIN_REASONING_EFFORT','PEOPLEJOIN_FREE_KEEP_QUEUE','PEOPLEJOIN_OPTION_ID']:
        env.pop(k,None)
    if mk=='q27':
        base=simurl; mname='Qwen3.8-27B'; env['PEOPLEJOIN_FREE_MAXTOKENS']='64'
    elif mk=='ds':
        base=os.environ['DEEPSEEK_BASE_URL']; mname='deepseek-flash'
        env['PLANNER_API_KEY']=os.environ['DEEPSEEK_API_KEY']; env['PEOPLEJOIN_NO_EXTRA_BODY']='1'
        env['PEOPLEJOIN_DISABLE_THINKING']='1'; env['PEOPLEJOIN_FREE_MAXTOKENS']='64'
    elif mk=='qw':
        base=os.environ['QWEN_BASE_URL']; mname='qwen4-max'
        env['PLANNER_API_KEY']=os.environ['QWEN_API_KEY']; env['PEOPLEJOIN_NO_EXTRA_BODY']='1'
        env['PEOPLEJOIN_DISABLE_THINKING']='1'; env['PEOPLEJOIN_FREE_MAXTOKENS']='64'
    elif mk=='km':
        base=os.environ.get('KIMI_BASE_URL','https://api.moonshot.cn/v1'); mname='kimi-k3.1-pro'
        env['PLANNER_API_KEY']=os.environ['KIMI_API_KEY']; env['PEOPLEJOIN_NO_EXTRA_BODY']='1'
        env['PEOPLEJOIN_DISABLE_THINKING']='1'; env['PEOPLEJOIN_FORCE_TEMPERATURE']='0.6'
        env['PEOPLEJOIN_FREE_MAXTOKENS']='64'
    elif mk=='glmH':
        base=os.environ['GLM_BASE_URL']; mname='glm-5.4'
        env['PLANNER_API_KEY']=os.environ['GLM_API_KEY']; env['PEOPLEJOIN_NO_EXTRA_BODY']='1'
        env['PEOPLEJOIN_REASONING_EFFORT']='high'; env['PEOPLEJOIN_FREE_MAXTOKENS']='400'
    else: raise SystemExit('bad mk '+mk)
    return env,base,mname

def run_job(j, simurl, portb, W=10):
    tag=j['tag']; kind=j['kind']
    env,base,mname=model_env(j['mk'],simurl)
    env['PEOPLEJOIN_FREE_NEUTRAL']='1'
    if kind in ('core','opt'): env['PEOPLEJOIN_FORCE_H1']='1'
    else: env.pop('PEOPLEJOIN_FORCE_H1', None)
    if kind=='opt': env['PEOPLEJOIN_OPTION_ID']='1'
    if kind=='core':
        probe=f"{ANN}/probe_expA_{j['cell']}.json"
        args=['--probe-file',probe,'--indices-file',f'{ANN}/probe_indices.json']
        if j['tier']=='int': args += ['--voi-deref']
        if j['tier']=='free': args += ['--free']
        args += ['--max-contacts','2']
    elif kind=='opt':
        probe=f"{ANN}/probe_expA_{j['cell']}.json"
        args=['--probe-file',probe,'--indices-file',f'{ANN}/probe_indices.json','--free','--max-contacts','2']
    elif kind=='G':
        probe=f"{ANN}/probe_{j['cell']}n.json"
        args=['--probe-file',probe,'--indices-file',f'{ANN}/probe_indices.json','--free']
    elif kind=='W2':
        probe=f'{ANN}/probe_W.json'
        args=['--probe-file',probe,'--indices-file',f'{ANN}/probe_indices.json','--free','--max-contacts','2']
    outdir=f'{R}/topk2_{tag}_outputs'; metfile=f'{R}/topk2_{tag}_metrics.json'
    print(f'START {tag} mode={j["tier"]} W={W}', flush=True)
    for attempt in range(1,4):
        bad=[i for i in probe_idx if not valid(f'{outdir}/{man[i]}.datum.json')]
        if not bad: break
        print(f'{tag} attempt{attempt} missing={len(bad)}', flush=True)
        tmp=f'/tmp/expA_miss_{tag}_{attempt}.json'; json.dump(bad,open(tmp,'w'))
        ww=min(W,max(1,len(bad)))
        kill_ports(portb, portb+ww+2)
        procs=[]; logs=[]
        for w in range(ww):
            logf=open(f'{R}/logs/expA_{tag}_w{w}.log','a'); logs.append(logf)
            cmd=[PY,'run_planner_tagged.py','--worker',str(w),'--workers',str(ww),'--mode','topk2',
                 '--tag','_'+tag,'--port-base',str(portb),'--base-url',base,'--model-name',mname,
                 '--sim-model','Qwen3.8-27B','--sim-base-url',simurl,'--attempt',str(10+attempt)] + args + ['--indices-file',tmp]
            # remove earlier --indices-file duplicate (args may have one)
            # build clean cmd without duplicate indices-file: put tmp as last only; strip pre-existing
            clean=[]
            i=0
            while i < len(cmd):
                if cmd[i]=='--indices-file': i+=2; continue
                clean.append(cmd[i]); i+=1
            clean += ['--indices-file',tmp]
            p=subprocess.Popen(clean,cwd=R,env=env,stdout=logf,stderr=subprocess.STDOUT)
            procs.append((p,logf))
        for p,lf in procs:
            p.wait(); lf.close()
    remaining=[i for i in probe_idx if not valid(f'{outdir}/{man[i]}.datum.json')]
    print(f'GEN_DONE {tag} remaining={len(remaining)}', flush=True)
    # scoring
    menv=os.environ.copy()
    menv.update({'PYTHONPATH':'.:src','PATH':'/root/work/ICML2027/hiddenbench_env/bin:'+menv.get('PATH',''),
                 'NLTK_DATA':'/root/work/ICML2027/nltk_data','NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'})
    ok=False
    for attempt in range(1,3):
        if os.path.exists(metfile):
            try:
                d=json.load(open(metfile)); cnt=d['reference_overlap_using_llm']['reference_overlap_using_llm_count']
                if cnt==len(probe_idx): ok=True; break
            except Exception: pass
        with open(f'{R}/logs/expA_score_{tag}.log','a') as lf:
            subprocess.run([PY,'score_parallel.py','--inputs',outdir,'--base-url',simurl,'--shards','8','--out',metfile,'--tag','expA_'+tag],cwd=R,env=menv,stdout=lf,stderr=subprocess.STDOUT)
    try:
        d=json.load(open(metfile)); cnt=d['reference_overlap_using_llm']['reference_overlap_using_llm_count']
        match=round(d['reference_overlap_using_llm']['reference_overlap_using_llm'],2)
        ok=cnt==len(probe_idx)
    except Exception: cnt=0; match=None
    print(f'SCORED {tag} ok={ok} n={cnt} Match={match}', flush=True)
    shutil.rmtree(f'{R}/logs/planner_topk2_{tag}', ignore_errors=True)

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--lane',type=int,required=True); ap.add_argument('--lanes',type=int,default=3)
    ap.add_argument('--portb',type=int,default=9500); ap.add_argument('--sim',required=True); ap.add_argument('--dry',action='store_true')
    a=ap.parse_args()
    js=jobs()
    mine=[j for i,j in enumerate(js) if i % a.lanes == a.lane]
    if a.dry:
        print(len(js),'jobs; lane',a.lane,'has',len(mine)); print([j['tag'] for j in mine]); return
    for idx,j in enumerate(mine):
        try: run_job(j,a.sim,a.portb+idx*10)
        except Exception as e:
            print('ERROR',j['tag'],repr(e),flush=True)
    print(f'LANE{a.lane}_DONE',flush=True)

if __name__=='__main__': main()
