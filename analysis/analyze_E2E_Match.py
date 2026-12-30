#!/usr/bin/env python3
import json,os,csv,collections,statistics,random
from pathlib import Path
ANN=Path('/root/work/ICML2027/analysis'); R=Path('/root/work/ICML2027/peoplejoin/runs/reactive_official')
W=json.load(open(ANN/'probe_W.json')); tasks=[e['datum_id'] for e in W]
man=json.load(open(R/'configs/planner_manifest.json'))[:500]; ten={m['datum_id']:m['tenant_id'] for m in man if m['datum_id'] in tasks}
# load choices O flags
rows=list(csv.DictReader(open('/root/work/ICML2027/TPOP/data/bint_choices_57.csv')))
Oflag={(r['model'],int(r['run']),r['condition'],r['order'],r['datum_id']):r['choice']=='O' for r in rows}
M={}
for mk in ['glmH','dspro']:
 M[mk]={}
 for run in [1,2]:
  for conf in ['SD','DS']:
   for order in ['FN','NF']:
    tag=f'expBINT{run}_{mk}_{conf}_{order}_free_b2'
    d=json.load(open(R/f'topk2_{tag}_metrics.json'))
    raw=d['reference_overlap_using_llm_raw']
    assert all(x in raw for x in tasks), tag
    M[mk][(run,conf,order)]={x:float(raw[x]) for x in tasks}
# helper stats for pair lists (a=before/order FN/run1, b=after)
def pair_stats(pairs):
 n=len(pairs); diffs=[b-a for a,b in pairs]; absd=[abs(x) for x in diffs]
 imp=sum(1 for x in diffs if x>0); deg=sum(1 for x in diffs if x<0); tie=sum(1 for x in diffs if x==0)
 exact_pairs=[(a,b) for a,b in pairs]
 trans=collections.Counter()
 for a,b in exact_pairs:
  ha=(a==100); hb=(b==100)
  if ha and not hb: trans['hit->miss']+=1
  elif (not ha) and hb: trans['miss->hit']+=1
  elif ha and hb: trans['hit->hit']+=1
  else: trans['miss->miss']+=1
 return {'n':n,'mean_a':statistics.mean(a for a,b in pairs),'mean_b':statistics.mean(b for a,b in pairs),
  'mean_diff':statistics.mean(diffs),'mean_abs':statistics.mean(absd),'improve':imp,'degrade':deg,'tie':tie,
  'improve_rate':imp/n,'degrade_rate':deg/n,'tie_rate':tie/n,'trans':dict(trans)}
def get_pairs(mk,tasks_sel,kind,score=None):
 pairs=[]; flaps=[]
 if kind=='swap':
  # 4 cross-pairs per task per score, plus labels
  scores=[score] if score else ['SD','DS']
  for d in tasks_sel:
   for sc in scores:
    for (ra,oa,rb,ob) in [(1,'FN',1,'NF'),(2,'FN',2,'NF'),(1,'FN',2,'NF'),(2,'FN',1,'NF')]:
     a=M[mk][(ra,sc,oa)][d]; b=M[mk][(rb,sc,ob)][d]
     pairs.append((a,b))
 else:
  scores=[score] if score else ['SD','DS']
  for d in tasks_sel:
   for sc in scores:
    for o in ['FN','NF']:
     a=M[mk][(1,sc,o)][d]; b=M[mk][(2,sc,o)][d]
     pairs.append((a,b))
 return pairs
# cluster bootstrap for metrics
def boot_multi(stats_fn,reps=10000,seed=20261223):
 cl=collections.defaultdict(list)
 for d in tasks: cl[ten[d]].append(d)
 keys=sorted(cl); rng=random.Random(seed); outs=collections.defaultdict(list)
 for _ in range(reps):
  sel=[]
  for k in keys: sel.extend(cl[rng.choice(keys)])
  st=stats_fn(sel)
  for k,v in st.items():
   if isinstance(v,(int,float)): outs[k].append(v)
 return {k:sorted(v) for k,v in outs.items()}
def ci(arr,lo=.025,hi=.975): return arr[int(lo*len(arr))],arr[int(hi*len(arr))]
# overall per model
print('=== End-to-end Match (0-100), BINT 57 tasks x GLM/DeepSeek ===')
result={}
for mk in ['glmH','dspro']:
 print('\nModel',mk)
 # mean match by conf/order/run
 for conf in ['SD','DS']:
  for order in ['FN','NF']:
   vals={run:statistics.mean(M[mk][(run,conf,order)].values()) for run in [1,2]}
   print(conf,order,'run1',round(vals[1],2),'run2',round(vals[2],2),'avg',round((vals[1]+vals[2])/2,2))
 print('overall mean',round(statistics.mean(statistics.mean(M[mk][(run,conf,order)].values()) for run in [1,2] for conf in ['SD','DS'] for order in ['FN','NF']),2))
 # per-task swap mean signed: Mean NF - Mean FN (avg over runs)
 def swap_signed(sel):
  vals=[]
  for d in sel:
   for sc in ['SD','DS']:
    fn=(M[mk][(1,sc,'FN')][d]+M[mk][(2,sc,'FN')][d])/2
    nf=(M[mk][(1,sc,'NF')][d]+M[mk][(2,sc,'NF')][d])/2
    vals.append(nf-fn)
  return statistics.mean(vals)
 def rep_summary(sel):
  ps=get_pairs(mk,sel,'repeat'); st=pair_stats(ps)
  # signed mean of (run2-run1)
  return st
 st_swap=pair_stats(get_pairs(mk,tasks,'swap')); st_rep=pair_stats(get_pairs(mk,tasks,'repeat'))
 print('SWAP pairs', {k:round(v,3) if isinstance(v,float) else v for k,v in st_swap.items() if k!='trans'}, 'trans',st_swap['trans'])
 print('REPEAT pairs', {k:round(v,3) if isinstance(v,float) else v for k,v in st_rep.items() if k!='trans'}, 'trans',st_rep['trans'])
 print('swap signed mean NF-FN avg-runs',round(swap_signed(tasks),2))
 # bootstrap CIs for model and diff
 def stats_sel(sel):
  s=pair_stats(get_pairs(mk,sel,'swap')); r=pair_stats(get_pairs(mk,sel,'repeat'))
  return {'swap_abs':s['mean_abs'],'swap_mean':s['mean_diff'],'swap_impr':s['improve_rate'],'swap_degr':s['degrade_rate'],
          'rep_abs':r['mean_abs'],'rep_mean':r['mean_diff'],'rep_impr':r['improve_rate'],'rep_degr':r['degrade_rate'],
          'abs_diff':s['mean_abs']-r['mean_abs'],'signed_swap_avg':swap_signed(sel)}
 outs=boot_multi(stats_sel)
 base=stats_sel(tasks)
 print('BOOT:')
 for k in ['swap_abs','swap_mean','swap_impr','swap_degr','rep_abs','rep_mean','rep_impr','rep_degr','abs_diff','signed_swap_avg']:
  lo,hi=ci(outs[k]); print(k,round(base[k],2) if k.endswith('abs') or k.endswith('mean') or k=='signed_swap_avg' else round(base[k]*100,2), f'[{lo:.2f},{hi:.2f}]' if k.endswith('abs') or k.endswith('mean') or k=='signed_swap_avg' else f'[{lo*100:.2f},{hi*100:.2f}]')
 result[mk]={'base':base,'swap_abs_ci':ci(outs['swap_abs']),'rep_abs_ci':ci(outs['rep_abs']),'abs_diff_ci':ci(outs['abs_diff']),'signed_ci':ci(outs['signed_swap_avg']),'swap_mean_ci':ci(outs['swap_mean']),'rep_mean_ci':ci(outs['rep_mean'])}
# by score SD/DS
print('\nBy score:')
for mk in ['glmH','dspro']:
 for sc in ['SD','DS']:
  sw=pair_stats(get_pairs(mk,tasks,'swap',sc)); rp=pair_stats(get_pairs(mk,tasks,'repeat',sc))
  print(mk,sc,'swap_abs',round(sw['mean_abs'],2),'swap_mean',round(sw['mean_diff'],2),'swap_impr/degr',round(sw['improve_rate']*100,1),round(sw['degrade_rate']*100,1),'rep_abs',round(rp['mean_abs'],2),'rep_mean',round(rp['mean_diff'],2))
# O subset match and counts
print('\nO subset:')
for mk in ['glmH','dspro']:
 for run in [1,2]:
  for conf in ['SD','DS']:
   for order in ['FN','NF']:
    od=[d for d in tasks if Oflag.get((mk,run,conf,order,d),False)]
    if od: print(mk,run,conf,order,'O',len(od),'O_match_mean',round(statistics.mean(M[mk][(run,conf,order)][d] for d in od),2),'O_ids',od[:3])
json.dump(result,open(ANN/'E2E_Match_summary.json','w'),indent=2,default=float)
