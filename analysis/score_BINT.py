#!/usr/bin/env python3
import json,os,subprocess,sys,argparse,glob
from pathlib import Path
R=Path('/root/work/ICML2027/peoplejoin/runs/reactive_official'); PY='/root/work/ICML2027/hiddenbench_env/bin/python'
ap=argparse.ArgumentParser(); ap.add_argument('--base-url',required=True); ap.add_argument('--shards',default='4'); ap.add_argument('--group',type=int,required=True); ap.add_argument('--groups',type=int,default=3)
a=ap.parse_args()
arms=sorted(os.path.basename(p)[:-8] for p in glob.glob(str(R/'topk2_expBINT*_outputs'))) # removes _outputs
# tags are expBINT...
arms=sorted([os.path.basename(p).replace('topk2_','').replace('_outputs','') for p in glob.glob(str(R/'topk2_expBINT*_outputs'))])
mine=[x for i,x in enumerate(arms) if i%a.groups==a.group]
print('group',a.group,'arms',mine,flush=True)
env=os.environ.copy(); env.update({'PYTHONPATH':'.:src','PATH':'/root/work/ICML2027/hiddenbench_env/bin:'+env.get('PATH',''),'NLTK_DATA':'/root/work/ICML2027/nltk_data','NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'})
env['JUDGE_API_KEY']='EMPTY'; env['PEOPLEJOIN_NO_EXTRA_BODY']='1'; env['PEOPLEJOIN_DISABLE_THINKING']='1'; env['PEOPLEJOIN_JUDGE_MAXTOKENS']='1024'
for tag in mine:
 out=R/f'topk2_{tag}_outputs'; met=R/f'topk2_{tag}_metrics.json'
 if not out.exists() or len(list(out.glob('*.datum.json')))!=57:
  print('skip incomplete',tag,flush=True); continue
 ok=False
 if met.exists():
  try:
   d=json.load(open(met)); ok=d['reference_overlap_using_llm']['reference_overlap_using_llm_count']==57
  except Exception: pass
 if ok:
  print('already',tag,flush=True); continue
 for attempt in range(1,3):
  r=subprocess.run([PY,'score_parallel.py','--inputs',str(out),'--base-url',a.base_url,'--shards',a.shards,'--judge-model','Qwen3.8-27B','--out',str(met),'--tag','BINT_'+tag],cwd=R,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  print(tag,'attempt',attempt,'rc',r.returncode,r.stdout[-300:],flush=True)
  if r.returncode==0: break
print('GROUP_DONE',a.group,flush=True)
