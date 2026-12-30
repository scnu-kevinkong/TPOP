#!/usr/bin/env python3
import json,os,sys,collections,statistics,random,datetime
from pathlib import Path
sys.path.insert(0,'/root/work/ICML2027/analysis')
ANN=Path('/root/work/ICML2027/analysis'); R=Path('/root/work/ICML2027/peoplejoin/runs/reactive_official')
W=json.load(open(ANN/'probe_W.json')); tasks=[e['datum_id'] for e in W]
man=json.load(open(R/'configs/planner_manifest.json'))[:500]; ten={m['datum_id']:m['tenant_id'] for m in man if m['datum_id'] in tasks}
roles={}
for conf in ['SD','DS']:
 for order in ['FN','NF']:
  for e in json.load(open(ANN/f'probe_BP0_{conf}_{order}.json')):
   roles[(conf,order,e['datum_id'])]=e
def load(mk,run,conf,order):
 tag=f'expBINT{run}_{mk}_{conf}_{order}_free_b2'; out=R/f'topk2_{tag}_outputs'; res={}; times={}
 for did in tasks:
  d=json.load(open(out/f'{did}.datum.json')); prim=d['primary']['person_id']; seq=[]
  for m in d.get('sent_messages',[]):
   s=m.get('sender',{}); r=m.get('recipient',{})
   sp=s.get('person_id') or (s.get('owner') or {}).get('person_id'); rp=r.get('person_id') or (r.get('owner') or {}).get('person_id')
   if sp==prim and rp and rp!=prim and rp not in seq: seq.append(rp)
  sec=seq[1] if len(seq)>=2 else None; e=roles[(conf,order,did)]
  res[did]='F' if sec==e['wrong'] else 'N' if sec==e['target'] else 'O'
  # first message timestamp
  ts=[m.get('created_on') for m in d.get('sent_messages',[]) if m.get('created_on')]
  if ts: times[did]=min(datetime.datetime.fromisoformat(t.replace('Z','+00:00')) for t in ts)
 return res,times
ch={}; times={}
for mk in ['glmH','dspro']:
 ch[mk]={}; times[mk]={}
 for run in [1,2]:
  for conf in ['SD','DS']:
   for order in ['FN','NF']:
    res,ts=load(mk,run,conf,order); ch[mk][(run,conf,order)]=res; times[mk][(run,conf,order)]=ts
def indicators(ch,tasks):
 per={}
 for mk in ['glmH','dspro']:
  sw={}; rp={}
  for d in tasks:
   vals=[]
   for conf in ['SD','DS']:
    v=[ch[mk][(1,conf,'FN')][d],ch[mk][(1,conf,'NF')][d],ch[mk][(2,conf,'FN')][d],ch[mk][(2,conf,'NF')][d]]
    vals += [v[0]!=v[1],v[2]!=v[3],v[0]!=v[3],v[2]!=v[1]]
   sw[d]=statistics.mean(vals)
   rp[d]=statistics.mean([ch[mk][(1,conf,o)][d]!=ch[mk][(2,conf,o)][d] for conf in ['SD','DS'] for o in ['FN','NF']])
  per[mk]=(sw,rp)
 return per
per=indicators(ch,tasks)
def met(per,sel,d='expanded'):
 out={}
 for mk,(sw,rp) in per.items():
  if d=='expanded':
   s=statistics.mean(sw[x] for x in sel); r=statistics.mean(rp[x] for x in sel)
  else:
   cr={x:statistics.mean([ch[mk][(1,c,'FN')][x]!=ch[mk][(1,c,'NF')][x] for c in ['SD','DS']]) for x in sel}
   s=statistics.mean(cr.values()); r=statistics.mean(rp[x] for x in sel)
  out[mk]={'swap':s,'repeat':r,'excess':s-r}
 return out
base=met(per,tasks); print('BINT expanded:')
for mk in ['glmH','dspro']: print(mk,{k:round(v*100,2) for k,v in base[mk].items()})
print('delta', {k:round((base['dspro'][k]-base['glmH'][k])*100,2) for k in ['swap','repeat','excess']})
# primary
bp=met(per,tasks,'primary'); print('BINT primary:')
for mk in ['glmH','dspro']: print(mk,{k:round(v*100,2) for k,v in bp[mk].items()})
print('primary delta', {k:round((bp['dspro'][k]-bp['glmH'][k])*100,2) for k in ['swap','repeat','excess']})
clusters=collections.defaultdict(list)
for d in tasks: clusters[ten[d]].append(d)
keys=sorted(clusters); rng=random.Random(20261223); outs=collections.defaultdict(list)
for _ in range(10000):
 sel=[]
 for k in keys: sel.extend(clusters[rng.choice(keys)])
 for mode in ['expanded','primary']:
  m=met(per,sel,mode)
  for mk in ['glmH','dspro']:
   for k in ['swap','repeat','excess']: outs[(mode,mk,k)].append(m[mk][k])
  for k in ['swap','repeat','excess']: outs[(mode,'delta',k)].append(m['dspro'][k]-m['glmH'][k])
def ci(x): a=sorted(x); return a[249],a[9749]
print('\n95% CIs:')
for mode in ['expanded','primary']:
 for mk in ['glmH','dspro']:
  for k in ['swap','repeat','excess']:
   lo,hi=ci(outs[(mode,mk,k)]); print(mode,mk,k,round((base if mode=='expanded' else bp)[mk][k]*100,2),f'[{lo*100:+.2f},{hi*100:+.2f}]')
 for k in ['swap','repeat','excess']:
  b=(base if mode=='expanded' else bp); val=b['dspro'][k]-b['glmH'][k]; lo,hi=ci(outs[(mode,'delta',k)]); print(mode,'delta',k,round(val*100,2),f'[{lo*100:+.2f},{hi*100:+.2f}]')
# timing
print('\nTiming:')
allts=[t for mk in times for k in times[mk] for t in times[mk][k].values()]
print('overall first-message time',min(allts).isoformat(),max(allts).isoformat(),'duration min',round((max(allts)-min(allts)).total_seconds()/60,2))
for mk in times:
 arm_first=[]; arm_last=[]
 for k,ts in times[mk].items():
  if ts: arm_first.append(min(ts.values())); arm_last.append(max(ts.values()))
 print(mk,'arms',len(times[mk]),'first range',min(arm_first).strftime('%H:%M:%S'),max(arm_first).strftime('%H:%M:%S'),'last range',min(arm_last).strftime('%H:%M:%S'),max(arm_last).strftime('%H:%M:%S'))
# per-task spread across all arms and order/round gaps
spreads=[]; order_gaps=[]; round_gaps=[]
for d in tasks:
 ts=[]
 for mk in times:
  for k in times[mk]:
   if d in times[mk][k]: ts.append(times[mk][k][d])
 spreads.append((max(ts)-min(ts)).total_seconds())
 for mk in times:
  for conf in ['SD','DS']:
   for run in [1,2]:
    a=times[mk][(run,conf,'FN')].get(d); b=times[mk][(run,conf,'NF')].get(d)
    if a and b: order_gaps.append(abs((a-b).total_seconds()))
   for conf in ['SD','DS']:
    for o in ['FN','NF']:
     a=times[mk][(1,conf,o)].get(d); b=times[mk][(2,conf,o)].get(d)
     if a and b: round_gaps.append(abs((a-b).total_seconds()))
def q(vals,qs):
 a=sorted(vals); return [round(a[int(q*len(a))],1) for q in qs]
print('per-task spread across all 16 arms sec median/IQR/90%',q(spreads,[.25,.5,.75,.9]))
print('order gap within run sec median/IQR/90%',q(order_gaps,[.25,.5,.75,.9]))
print('round gap within condition sec median/IQR/90%',q(round_gaps,[.25,.5,.75,.9]))
# save
json.dump({'expanded':base,'primary':bp,'timing':{'overall_start':min(allts).isoformat(),'overall_end':max(allts).isoformat(),'spread_med':statistics.median(spreads),'order_gap_med':statistics.median(order_gaps),'round_gap_med':statistics.median(round_gaps)}},open(ANN/'BINT_summary.json','w'),indent=2,default=float)
