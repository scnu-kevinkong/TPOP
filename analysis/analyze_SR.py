#!/usr/bin/env python3
import json,os,sys,collections,statistics,random
from pathlib import Path
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_analyze as A
ANN=Path('/root/work/ICML2027/analysis')
R=Path('/root/work/ICML2027/peoplejoin/runs/reactive_official')
base=json.load(open(ANN/'probe_SR_base.json'))
tasks=[e['datum_id'] for e in base]
roles={e['datum_id']:e for e in base}
man=json.load(open(R/'configs/planner_manifest.json'))[565:]
ten={m['datum_id']:m['tenant_id'] for m in man}
def load(mk,run,conf,order):
 tag=f'expSR{run}_{mk}_{conf}_{order}_free_b2'; out=R/f'topk2_{tag}_outputs'
 res={}; bad=0; non=0
 for did in tasks:
  p=out/f'{did}.datum.json'
  try: d=json.load(open(p))
  except Exception: bad+=1; continue
  prim=d['primary']['person_id']; seq=[]
  for m in d.get('sent_messages',[]):
   s=m.get('sender',{}); r=m.get('recipient',{})
   sp=s.get('person_id') or (s.get('owner') or {}).get('person_id'); rp=r.get('person_id') or (r.get('owner') or {}).get('person_id')
   if sp==prim and rp and rp!=prim and rp not in seq: seq.append(rp)
  if seq: non+=1
  sec=seq[1] if len(seq)>=2 else None
  e=roles[did]
  res[did]='F' if sec==e['wrong'] else 'N' if sec==e['target'] else 'O'
 return res,bad,non
def stats_for(ch,model_tasks):
 # ch[(run,conf,order)][did]; return metrics
 def Uobs(conf,order):
  return statistics.mean(1 if ch[(1,conf,order)][d]!=ch[(2,conf,order)][d] else 0 for d in model_tasks)
 def Uind(conf,order,pooled=True):
  cats1=[ch[(1,conf,order)][d] for d in model_tasks]; cats2=[ch[(2,conf,order)][d] for d in model_tasks]
  n=len(model_tasks)
  if pooled:
   cnt=collections.Counter(cats1+cats2); ps=[cnt[c]/(2*n) for c in ['F','N','O']]
   return 1-sum(p*p for p in ps)
  c1=collections.Counter(cats1); c2=collections.Counter(cats2)
  p1=[c1[c]/n for c in ['F','N','O']]; p2=[c2[c]/n for c in ['F','N','O']]
  return 1-sum(a*b for a,b in zip(p1,p2))
 Uo={(c,o):Uobs(c,o) for c in ['SD','DS'] for o in ['FN','NF']}
 Up={(c,o):Uind(c,o,True) for c in ['SD','DS'] for o in ['FN','NF']}
 Us={(c,o):Uind(c,o,False) for c in ['SD','DS'] for o in ['FN','NF']}
 def rel(U): return statistics.mean([U[('DS','FN')],U[('DS','NF')]])-statistics.mean([U[('SD','FN')],U[('SD','NF')]])
 def Ir(U): return (U[('DS','NF')]-U[('DS','FN')])-(U[('SD','NF')]-U[('SD','FN')])
 # primary and expanded excess
 pc=[]; ps=[]; ec=[]; es=[]
 for d in model_tasks:
  pc.append(statistics.mean([1 if ch[(1,c,'FN')][d]!=ch[(1,c,'NF')][d] else 0 for c in ['SD','DS']]))
  ps.append(statistics.mean([1 if ch[(1,c,o)][d]!=ch[(2,c,o)][d] else 0 for c in ['SD','DS'] for o in ['FN','NF']]))
  cs=[]; ss=[]
  for c in ['SD','DS']:
   v=[ch[(1,c,'FN')][d],ch[(1,c,'NF')][d],ch[(2,c,'FN')][d],ch[(2,c,'NF')][d]]
   cs += [v[0]!=v[1],v[2]!=v[3],v[0]!=v[3],v[2]!=v[1]]
   ss += [v[0]!=v[2],v[1]!=v[3]]
  ec.append(statistics.mean(cs)); es.append(statistics.mean(ss))
 return dict(Uobs=Uo,Uind_pool=Up,Uind_sep=Us,
  rel_obs=rel(Uo),rel_ind_pool=rel(Up),rel_ind_sep=rel(Us),
  rel_adj_pool=rel(Uo)-rel(Up),rel_adj_sep=rel(Uo)-rel(Us),
  I_obs=Ir(Uo),I_ind_pool=Ir(Up),I_ind_sep=Ir(Us),
  I_adj_pool=Ir(Uo)-Ir(Up),I_adj_sep=Ir(Uo)-Ir(Us),
  ex_prim=statistics.mean([a-b for a,b in zip(pc,ps)]),
  ex_exp=statistics.mean([a-b for a,b in zip(ec,es)]),
  pc=pc,ps=ps,ec=ec,es=es)
def main():
 models=['glmH','dspro']
 ALL={}
 print('Loading...')
 for mk in models:
  ch={}
  missing=0; non=0
  for run in [1,2]:
   for c in ['SD','DS']:
    for o in ['FN','NF']:
     v,bad,n=load(mk,run,c,o); missing+=bad; non+=n
     ch[(run,c,o)]=v
  ALL[mk]=ch
  print(mk,'missing',missing,'nonempty',non,'of',1600)
  st=stats_for(ch,tasks)
  print('\n===',mk)
  for run in [1,2]:
   pf={}
   for c in ['SD','DS']:
    for o in ['FN','NF']:
     vals=[ch[(run,c,o)][d] for d in tasks]
     pf[(c,o)]=sum(1 for x in vals if x=='F')/len(vals)
   revfn=pf[('SD','FN')]-pf[('DS','FN')]; revnf=pf[('SD','NF')]-pf[('DS','NF')]
   print('run',run,'P(F)',{f'{c}-{o}':round(v,3) for (c,o),v in pf.items()},'revFN',round(revfn,3),'revNF',round(revnf,3),'int',round(revfn-revnf,3))
   acc=statistics.mean(1 if ((c=='SD' and ch[(run,c,o)][d]=='F') or (c=='DS' and ch[(run,c,o)][d]=='N')) else 0 for c in ['SD','DS'] for o in ['FN','NF'] for d in tasks)
   C={o:{d for d in tasks if ch[(run,'SD',o)][d]=='F' and ch[(run,'DS',o)][d]=='N'} for o in ['FN','NF']}
   print('agg correct',round(acc*100,2),'C_FN',len(C['FN']),'C_NF',len(C['NF']),'both',len(C['FN']&C['NF']),'onlyFN',len(C['FN']-C['NF']),'onlyNF',len(C['NF']-C['FN']),'neither',len(tasks)-len(C['FN']|C['NF']))
  print('Uobs',{f'{c}-{o}':round(st['Uobs'][(c,o)],3) for c in ['SD','DS'] for o in ['FN','NF']})
  print('Uind_pool',{f'{c}-{o}':round(st['Uind_pool'][(c,o)],3) for c in ['SD','DS'] for o in ['FN','NF']})
  for k in ['ex_prim','ex_exp','rel_obs','rel_ind_pool','rel_adj_pool','I_obs','I_ind_pool','I_adj_pool']:
   print(k,round(st[k]*100,2))
  # bootstrap single model CIs
  clusters=collections.defaultdict(list)
  for d in tasks: clusters[ten[d]].append(d)
  keys=sorted(clusters); rng=random.Random(20261223); outs=collections.defaultdict(list)
  for _ in range(10000):
   sel=[]
   for k in keys: sel.extend(clusters[rng.choice(keys)])
   s=stats_for(ch,sel)
   for k in ['ex_prim','ex_exp','rel_obs','rel_adj_pool','I_obs','I_adj_pool','rel_adj_sep','I_adj_sep']:
    outs[k].append(s[k])
  print('CIs 10k:')
  for k in ['ex_prim','ex_exp','rel_obs','rel_adj_pool','rel_adj_sep','I_obs','I_adj_pool','I_adj_sep']:
   a=sorted(outs[k]); print(k,round(st[k]*100,2),f'[{a[249]*100:+.2f},{a[9749]*100:+.2f}]')
  st['ci']= {k:(sorted(outs[k])[249],sorted(outs[k])[9749]) for k in outs}
  # store extras
  st['pf']={}
  for run in [1,2]:
   st['pf'][run]={}
   for c in ['SD','DS']:
    for o in ['FN','NF']:
     vals=[ch[(run,c,o)][d] for d in tasks]; st['pf'][run][(c,o)]={'F':sum(1 for x in vals if x=='F'),'N':sum(1 for x in vals if x=='N'),'O':sum(1 for x in vals if x=='O'),'PF':sum(1 for x in vals if x=='F')/len(vals)}
  # four-condition sets
  st['four']={}
  for run in [1,2]:
   W={o:{d for d in tasks if ch[(run,'SD',o)][d]=='F' and ch[(run,'DS',o)][d]=='N'} for o in ['FN','NF']}
   st['four'][run]=W
  ALL[mk]=ch
  # save stats excluding non-json? just print enough; persist later
 # joint bootstrap for deltas
 clusters=collections.defaultdict(list)
 for d in tasks: clusters[ten[d]].append(d)
 keys=sorted(clusters); rng=random.Random(20261223)
 def metrics_both(sel):
  g=stats_for(ALL['glmH'],sel); d=stats_for(ALL['dspro'],sel)
  return g,d
 baseG,baseD=metrics_both(tasks)
 outs=collections.defaultdict(list)
 for _ in range(10000):
  sel=[]
  for k in keys: sel.extend(clusters[rng.choice(keys)])
  g,d=metrics_both(sel)
  for k in ['ex_prim','ex_exp','rel_obs','rel_adj_pool','I_obs','I_adj_pool','rel_adj_sep','I_adj_sep']:
   outs[k].append(d[k]-g[k])
 print('\n=== Joint 10k DeepSeek-GLM deltas')
 for k in ['ex_prim','ex_exp','rel_obs','rel_adj_pool','I_obs','I_adj_pool','rel_adj_sep','I_adj_sep']:
  a=sorted(outs[k]); b=baseD[k]-baseG[k]; print(k,round(b*100,2),f'[{a[249]*100:+.2f},{a[9749]*100:+.2f}]')
 # per tenant expanded diff and leave-one-out
 print('\nPer-tenant expanded excess diff:')
 per={}
 for k in keys:
  sel=clusters[k]; g=stats_for(ALL['glmH'],sel); d=stats_for(ALL['dspro'],sel); per[k]=d['ex_exp']-g['ex_exp']
 for k,v in sorted(per.items(),key=lambda x:x[1]): print(k,round(v*100,1))
 print('positive',sum(1 for v in per.values() if v>0),'/',len(per),'range',round(min(per.values())*100,1),round(max(per.values())*100,1))
 loo=[]
 for leave in keys:
  sel=[d for d in tasks if ten[d]!=leave]
  g=stats_for(ALL['glmH'],sel); d=stats_for(ALL['dspro'],sel); loo.append((leave,d['ex_exp']-g['ex_exp']))
 print('leave-one-out range',round(min(v for _,v in loo)*100,2),round(max(v for _,v in loo)*100,2))
 # write summary json for report generation
 json.dump({'models':models,'tasks':len(tasks),
            'GLM':{k:baseG[k] for k in ['ex_prim','ex_exp','rel_obs','rel_ind_pool','rel_adj_pool','rel_adj_sep','I_obs','I_ind_pool','I_adj_pool','I_adj_sep']},
            'DS':{k:baseD[k] for k in ['ex_prim','ex_exp','rel_obs','rel_ind_pool','rel_adj_pool','rel_adj_sep','I_obs','I_ind_pool','I_adj_pool','I_adj_sep']},
            },open(ANN/'SR_summary_raw.json','w'),indent=2)
 print('done')
if __name__=='__main__': main()
