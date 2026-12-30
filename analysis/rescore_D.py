#!/usr/bin/env python3
import json,os,subprocess,sys,time,glob
from pathlib import Path
R=Path('/root/work/ICML2027/peoplejoin/runs/reactive_official'); PY='/root/work/ICML2027/hiddenbench_env/bin/python'
import argparse
ap=argparse.ArgumentParser(); ap.add_argument('--sim',default='http://127.0.0.1:8002/v1'); ap.add_argument('--shards',default='4'); ap.add_argument('--judge-model',default='Qwen3.8-27B'); ap.add_argument('arms',nargs='+'); a=ap.parse_args(); arms=a.arms
env=os.environ.copy(); env.update({'PYTHONPATH':'.:src','PATH':'/root/work/ICML2027/hiddenbench_env/bin:'+env.get('PATH',''),'NLTK_DATA':'/root/work/ICML2027/nltk_data','NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'})
env['JUDGE_API_KEY']=os.environ.get('JUDGE_API_KEY','EMPTY'); env['PEOPLEJOIN_NO_EXTRA_BODY']='1'; env['PEOPLEJOIN_DISABLE_THINKING']='1'; env['PEOPLEJOIN_JUDGE_MAXTOKENS']='512'
for tag in arms:
    out=R/f'topk2_{tag}_outputs'; met=R/f'topk2_{tag}_metrics.json'
    if not (out.exists() and len(list(out.glob('*.datum.json')))==100): print('skip incomplete',tag); continue
    ok=False
    if met.exists():
        try:
            d=json.load(open(met)); ok=d['reference_overlap_using_llm']['reference_overlap_using_llm_count']==100
        except Exception: pass
    if ok: continue
    for attempt in range(1,3):
        r=subprocess.run([PY,'score_parallel.py','--inputs',str(out),'--base-url',a.sim,'--shards',a.shards,'--judge-model',a.judge_model,'--out',str(met),'--tag','rescore_'+tag],cwd=R,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        print(tag,'attempt',attempt,'rc',r.returncode, r.stdout[-200:],flush=True)
        if r.returncode==0: break
