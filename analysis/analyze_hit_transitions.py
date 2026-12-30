#!/usr/bin/env python3
import csv,collections,statistics,random
from pathlib import Path
ANN=Path('/root/work/ICML2027/analysis'); D=Path('/root/work/ICML2027/TPOP/data')
rows=list(csv.DictReader(open(D/'lsasr_choices_57.csv')))
# choice -> hit/miss/O; holder = directory if identity D else speaker
def hit(choice,ident):
 if choice=='STOP': return 'O'
 if ident=='D': return 'H' if choice=='directory' else 'M'
 else: return 'H' if choice=='speaker' else 'M'
# index model -> run,score,order,ident,datum
C=collections.defaultdict(dict); ten={}
for r in rows:
 C[r['model']][(int(r['run']),r['score'],r['order'],r['identity'],r['datum_id'])]=hit(r['choice'],r['identity'])
 ten[r['datum_id']]=r['tenant_id']
tasks=sorted(ten)
def trans(C,model,score,ident,pairfunc):
 # pairfunc(task,run1order,run2order) or similar returns list of (a,b,key)
 pass
def collect(C,model,score,ident):
 # order pairs: within run1/2 FN vs NF; both non-O
 op=[]; rp=[]
 for did in tasks:
  for run in [1,2]:
   a=C[model][(run,score,'FN',ident,did)]; b=C[model][(run,score,'NF',ident,did)]
   if a!='O' and b!='O': op.append((a,b))
  for o in ['FN','NF']:
   a=C[model][(1,score,o,ident,did)]; b=C[model][(2,score,o,ident,did)]
   if a!='O' and b!='O': rp.append((a,b))
 # also O counts all observations per condition/run?
 ocount=sum(1 for run in [1,2] for o in ['FN','NF'] for did in tasks if C[model][(run,score,o,ident,did)]=='O')
 total=2*2*len(tasks)
 return op,rp,ocount,total
def stats(pairs):
 n=len(pairs); hm=sum(1 for a,b in pairs if a=='H' and b=='M'); mh=sum(1 for a,b in pairs if a=='M' and b=='H')
 hh=sum(1 for a,b in pairs if a=='H' and b=='H'); mm=sum(1 for a,b in pairs if a=='M' and b=='M')
 hit_rate=sum(1 for a,b in pairs if a=='H')/n if n else 0
 return {'n':n,'H->M':hm,'H->M%':hm/n if n else 0,'M->H':mh,'M->H%':mh/n if n else 0,'H->H':hh,'M->M':mm,
         'hit_rate':hit_rate,'net':(mh-hm)/n if n else 0}
def boot_trans(C,model,score,ident,reps=10000,seed=20261223):
 cl=collections.defaultdict(list)
 for d in tasks: cl[ten[d]].append(d)
 keys=sorted(cl); rng=random.Random(seed)
 def stat(sel):
  op=[]; rp=[]
  for did in sel:
   for run in [1,2]:
    a=C[model][(run,score,'FN',ident,did)]; b=C[model][(run,score,'NF',ident,did)]
    if a!='O' and b!='O': op.append((a,b))
   for o in ['FN','NF']:
    a=C[model][(1,score,o,ident,did)]; b=C[model][(2,score,o,ident,did)]
    if a!='O' and b!='O': rp.append((a,b))
  return stats(op),stats(rp)
 base=boot_trans_base=stat(tasks)
 outs=collections.defaultdict(list)
 for _ in range(reps):
  sel=[]
  for k in keys: sel.extend(cl[rng.choice(keys)])
  so,sr=stat(sel)
  for pref,s in [('order',so),('repeat',sr)]:
   for k in ['H->M%','M->H%','hit_rate','net']: outs[(pref,k)].append(s[k])
  # difference order-repeat for net and H->M/M->H
  for k in ['H->M%','M->H%','hit_rate','net']: outs[('diff',k)].append(so[k]-sr[k])
 return base,outs
print('LSA-SR holder-hit transitions (non-O pairs; H=hit, M=miss, O excluded)')
for model in ['glmH','dspro']:
 print('\nMODEL',model)
 for score in ['SD','DS']:
  for ident in ['D','S']:
   op,rp,oc,tot=collect(C,model,score,ident); so=stats(op); sr=stats(rp)
   print(f'{score} id={ident}: O={oc}/{tot}')
   print(f'  order (FN vs NF): n={so["n"]} H->M={so["H->M"]} ({so["H->M%"]*100:.2f}%) M->H={so["M->H"]} ({so["M->H%"]*100:.2f}%) hitFN={statistics.mean(1 if a=="H" else 0 for a,b in op)*100:.2f}% hitNF={statistics.mean(1 if b=="H" else 0 for a,b in op)*100:.2f}% net={so["net"]*100:+.2f}pp')
   print(f'  repeat (run1 vs run2): n={sr["n"]} H->M={sr["H->M"]} ({sr["H->M%"]*100:.2f}%) M->H={sr["M->H"]} ({sr["M->H%"]*100:.2f}%) hit1={statistics.mean(1 if a=="H" else 0 for a,b in rp)*100:.2f}% hit2={statistics.mean(1 if b=="H" else 0 for a,b in rp)*100:.2f}% net={sr["net"]*100:+.2f}pp')
# aggregate over score/identity by model, with order vs repeat net and CI
print('\nAggregate by model (non-O pairs pooled over score×identity):')
for model in ['glmH','dspro']:
 for pairtype in ['order','repeat']:
  pairs=[]
  for score in ['SD','DS']:
   for ident in ['D','S']:
    op,rp,oc,tot=collect(C,model,score,ident); pairs += op if pairtype=='order' else rp
  s=stats(pairs); print(model,pairtype,'n',s['n'],'H->M%',round(s['H->M%']*100,2),'M->H%',round(s['M->H%']*100,2),'hit%',round(s['hit_rate']*100,2),'net',round(s['net']*100,2))
# bootstrap aggregate order/repeat differences
print('\nBootstrap aggregate (10k, 19 tenant clusters):')
cl=collections.defaultdict(list)
for d in tasks: cl[ten[d]].append(d)
keys=sorted(cl); rng=random.Random(20261223)
def agg_stat(model,sel):
 out={}
 for pairtype in ['order','repeat']:
  pairs=[]
  for score in ['SD','DS']:
   for ident in ['D','S']:
    for did in sel:
     if pairtype=='order':
      for run in [1,2]:
       a=C[model][(run,score,'FN',ident,did)]; b=C[model][(run,score,'NF',ident,did)]
       if a!='O' and b!='O': pairs.append((a,b))
     else:
      for o in ['FN','NF']:
       a=C[model][(1,score,o,ident,did)]; b=C[model][(2,score,o,ident,did)]
       if a!='O' and b!='O': pairs.append((a,b))
  out[pairtype]=stats(pairs)
 return out
for model in ['glmH','dspro']:
 base=agg_stat(model,tasks); outs=collections.defaultdict(list)
 for _ in range(10000):
  sel=[]
  for k in keys: sel.extend(cl[rng.choice(keys)])
  s=agg_stat(model,sel)
  for pt in ['order','repeat']:
   for k in ['H->M%','M->H%','hit_rate','net']: outs[(pt,k)].append(s[pt][k])
  for k in ['H->M%','M->H%','hit_rate','net']: outs[('diff',k)].append(s['order'][k]-s['repeat'][k])
 print('\n',model)
 for k in ['H->M%','M->H%','hit_rate','net']:
  print(' order',k,round(base['order'][k]*100,2),'repeat',round(base['repeat'][k]*100,2),'diff',round((base['order'][k]-base['repeat'][k])*100,2))
 for k in ['H->M%','M->H%','hit_rate','net']:
  a=sorted(outs[('diff',k)]); print(' diff CI',k,f'[{a[249]*100:+.2f},{a[9749]*100:+.2f}]')
