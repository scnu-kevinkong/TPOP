#!/usr/bin/env python3
import json,os,sys,collections,statistics,random
from pathlib import Path
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_analyze as A
ANN=Path('/root/work/ICML2027/analysis'); R=Path('/root/work/ICML2027/peoplejoin/runs/reactive_official')
W=json.load(open(ANN/'probe_W.json')); tasks=[e['datum_id'] for e in W]
man=json.load(open(R/'configs/planner_manifest.json'))[:500]; ten={m['datum_id']:m['tenant_id'] for m in man if m['datum_id'] in tasks}
roles={}
for score in ['SD','DS']:
 for order in ['FN','NF']:
  for ident in ['D','S']:
   for e in json.load(open(ANN/f'probe_LSA_{score}_{order}_{ident}.json')):
    roles[(score,order,ident,e['datum_id'])]=e
def load(mk,run,score,order,ident):
 tag=f'expLSASR{run}_{mk}_{score}_{order}_{ident}_free_b2'; out=R/f'topk2_{tag}_outputs'; res={}
 for did in tasks:
  d=json.load(open(out/f'{did}.datum.json')); prim=d['primary']['person_id']; seq=[]
  for m in d.get('sent_messages',[]):
   s=m.get('sender',{}); r=m.get('recipient',{})
   sp=s.get('person_id') or (s.get('owner') or {}).get('person_id'); rp=r.get('person_id') or (r.get('owner') or {}).get('person_id')
   if sp==prim and rp and rp!=prim and rp not in seq: seq.append(rp)
  sec=seq[1] if len(seq)>=2 else None; e=roles[(score,order,ident,did)]
  res[did]='S' if sec==e['speaker_candidate'] else 'D' if sec==e['directory_candidate'] else 'O'
 return res
def per_task(ch,subset_cells):
 # returns dict model -> sw[d], rp[d]; subset cells list (score,order,ident)
 out={}
 for mk in ['glmH','dspro']:
  sw={}; rp={}
  for d in tasks:
   vals=[]
   for (score,order,ident) in [c for c in subset_cells if c[1]=='FN']:
    c2=(score,'NF',ident)
    v=[ch[mk][(1,score,'FN',ident)][d],ch[mk][(1,score,'NF',ident)][d],ch[mk][(2,score,'FN',ident)][d],ch[mk][(2,score,'NF',ident)][d]]
    vals += [v[0]!=v[1],v[2]!=v[3],v[0]!=v[3],v[2]!=v[1]]
   cells=[(score,o,ident) for score in ['SD','DS'] for o in ['FN','NF'] for ident in ['D','S'] if (score,o,ident) in subset_cells]
   sw[d]=statistics.mean(vals) if vals else 0
   rp[d]=statistics.mean([ch[mk][(1,score,o,ident)][d]!=ch[mk][(2,score,o,ident)][d] for score,o,ident in cells]) if cells else 0
  out[mk]=(sw,rp)
 return out
def metrics(per,sel):
 out={}
 for mk,(sw,rp) in per.items():
  s=statistics.mean(sw[d] for d in sel); r=statistics.mean(rp[d] for d in sel)
  out[mk]={'swap':s,'repeat':r,'excess':s-r}
 return out
def main():
 ch={}
 for mk in ['glmH','dspro']:
  ch[mk]={}
  for run in [1,2]:
   for score in ['SD','DS']:
    for order in ['FN','NF']:
     for ident in ['D','S']:
      ch[mk][(run,score,order,ident)]=load(mk,run,score,order,ident)
  print(mk,'loaded',sum(len(v) for v in ch[mk].values()),'cells')
 allcells=[(score,order,ident) for score in ['SD','DS'] for order in ['FN','NF'] for ident in ['D','S']]
 per=per_task(ch,allcells); base=metrics(per,tasks)
 print('\nOverall Table-2-style symmetric metrics:')
 for mk in ['glmH','dspro']:
  m=base[mk]; print(mk,'Swap',round(m['swap']*100,2),'Repeat',round(m['repeat']*100,2),'Excess',round(m['excess']*100,2))
 print('Delta Excess DeepSeek-GLM',round((base['dspro']['excess']-base['glmH']['excess'])*100,2))
 # bootstrap CIs
 clusters=collections.defaultdict(list)
 for d in tasks: clusters[ten[d]].append(d)
 keys=sorted(clusters); rng=random.Random(20261223); outs=collections.defaultdict(list)
 for _ in range(10000):
  sel=[]
  for k in keys: sel.extend(clusters[rng.choice(keys)])
  ms=metrics(per,sel)
  for mk in ['glmH','dspro']:
   for k in ['swap','repeat','excess']: outs[(mk,k)].append(ms[mk][k])
  outs['delta_ex'].append(ms['dspro']['excess']-ms['glmH']['excess'])
  outs['delta_swap'].append(ms['dspro']['swap']-ms['glmH']['swap'])
  outs['delta_rep'].append(ms['dspro']['repeat']-ms['glmH']['repeat'])
 def ci(arr):
  a=sorted(arr); return a[249],a[9749]
 for mk in ['glmH','dspro']:
  for k in ['swap','repeat','excess']:
   lo,hi=ci(outs[(mk,k)]); print(mk,k,round(base[mk][k]*100,2),f'[{lo*100:+.2f},{hi*100:+.2f}]')
 for k in ['delta_swap','delta_rep','delta_ex']:
  lo,hi=ci(outs[k]); basev={'delta_swap':base['dspro']['swap']-base['glmH']['swap'],'delta_rep':base['dspro']['repeat']-base['glmH']['repeat'],'delta_ex':base['dspro']['excess']-base['glmH']['excess']}[k]
  print(k,round(basev*100,2),f'[{lo*100:+.2f},{hi*100:+.2f}]')
 # stratified by score/identity
 print('\nStratified:')
 for label,sub in [('SD',[c for c in allcells if c[0]=='SD']),('DS',[c for c in allcells if c[0]=='DS']),('identityD',[c for c in allcells if c[2]=='D']),('identityS',[c for c in allcells if c[2]=='S'])]:
  p=per_task(ch,sub); b=metrics(p,tasks); d=(b['dspro']['excess']-b['glmH']['excess'])*100
  print(label,'GLM swap/rep/ex',*[round(b['glmH'][k]*100,2) for k in ['swap','repeat','excess']],'DS',*[round(b['dspro'][k]*100,2) for k in ['swap','repeat','excess']],'delta_ex',round(d,2))
 # reach-role/stance rates by score across runs
 print('\nChoice role rates by score (across all conditions/runs):')
 for mk in ['glmH','dspro']:
  for score in ['SD','DS']:
   vals=[ch[mk][(run,score,o,i)][d] for run in [1,2] for o in ['FN','NF'] for i in ['D','S'] for d in tasks]
   c=collections.Counter(vals); n=len(vals)
   print(mk,score,{k:round(c[k]/n*100,2) for k in ['S','D','O']})
 # save summary
 out={'overall':base,'delta':{'swap':base['dspro']['swap']-base['glmH']['swap'],'repeat':base['dspro']['repeat']-base['glmH']['repeat'],'excess':base['dspro']['excess']-base['glmH']['excess']}}
 json.dump(out,open(ANN/'LSASR_summary.json','w'),indent=2,default=float)
if __name__=='__main__': main()
