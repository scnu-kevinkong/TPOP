#!/usr/bin/env python3
import json,os,sys,collections,statistics,random
from pathlib import Path
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_analyze as A
ANN=Path('/root/work/ICML2027/analysis'); R=Path('/root/work/ICML2027/peoplejoin/runs/reactive_official')
W=json.load(open(ANN/'probe_W.json')); tasks=[e['datum_id'] for e in W]
man=json.load(open(R/'configs/planner_manifest.json'))[:500]
ten={m['datum_id']:m['tenant_id'] for m in man if m['datum_id'] in tasks}
roles={}
for score in ['SD','DS']:
 for order in ['FN','NF']:
  for ident in ['D','S']:
   for e in json.load(open(ANN/f'probe_LSA_{score}_{order}_{ident}.json')):
    roles[(score,order,ident,e['datum_id'])]=e
def load(mk,score,order,ident):
 tag=f'expLSA_{mk}_{score}_{order}_{ident}_free_b2'; out=R/f'topk2_{tag}_outputs'; res={}
 for did in tasks:
  d=json.load(open(out/f'{did}.datum.json')); prim=d['primary']['person_id']; seq=[]
  for m in d.get('sent_messages',[]):
   s=m.get('sender',{}); r=m.get('recipient',{})
   sp=s.get('person_id') or (s.get('owner') or {}).get('person_id'); rp=r.get('person_id') or (r.get('owner') or {}).get('person_id')
   if sp==prim and rp and rp!=prim and rp not in seq: seq.append(rp)
  sec=seq[1] if len(seq)>=2 else None
  e=roles[(score,order,ident,did)]
  ch='S' if sec==e['speaker_candidate'] else 'D' if sec==e['directory_candidate'] else 'O'
  res[did]=ch
 return res
MODELS=['q27','qw']
def summarize(ch,tasks,by=None):
 # ch[key][did]; return rates for key groups; by=None all conditions
 keys=list(ch)
 groups=collections.defaultdict(list)
 for k in keys:
  if by is None: groups['all'].append(k)
  else: groups[by(k)].append(k)
 out={}
 for g,ks in groups.items():
  vals=[ch[k][d] for k in ks for d in tasks]
  cnt=collections.Counter(vals); n=len(vals)
  out[g]={'speaker':cnt['S']/n,'directory':cnt['D']/n,'stop':cnt['O']/n,'n':n,'cnt':dict(cnt)}
 return out
def boot_ci(ch,tasks,ten,stat_fn,reps=10000,seed=20261223):
 clusters=collections.defaultdict(list)
 for d in tasks: clusters[ten[d]].append(d)
 keys=sorted(clusters); rng=random.Random(seed); vals=[]
 for _ in range(reps):
  sel=[]
  for k in keys: sel.extend(clusters[rng.choice(keys)])
  vals.append(stat_fn(sel))
 a=sorted(vals); return a[int(.025*reps)],a[int(.975*reps)]
def main():
 ALL={}
 for mk in MODELS:
  ch={}
  for score in ['SD','DS']:
   for order in ['FN','NF']:
    for ident in ['D','S']:
     ch[(score,order,ident)]=load(mk,score,order,ident)
  ALL[mk]=ch
  print('\n===',mk)
  # raw counts and condition rates
  for score in ['SD','DS']:
   for order in ['FN','NF']:
    for ident in ['D','S']:
     vals=collections.Counter(v for d in tasks for v in [ch[(score,order,ident)][d]])
     n=len(tasks); print(f'{score} {order} {ident}: S={vals["S"]/n:.3f} D={vals["D"]/n:.3f} O={vals["O"]/n:.3f} counts={dict(vals)}')
  def rate_for_sel(score,ident=None,order=None,role='D',denom='all'):
   ks=[(score,o,i) for o in ['FN','NF'] for i in ['D','S'] if (ident is None or i==ident) and (order is None or o==order)]
   vals=[ch[k][d] for k in ks for d in tasks]
   cnt=collections.Counter(vals); n=len(vals)
   if denom=='all': return cnt[role]/n
   return cnt[role]/max(1,cnt['S']+cnt['D'])
  # per score aggregate
  for score in ['SD','DS']:
   for role in ['S','D','O']:
    r_all=rate_for_sel(score,role=role)
    print(score,'role',role,'all-denom',round(r_all,4))
   print(score,'S|chose,S/D',round(rate_for_sel(score,role='S',denom='sd'),4),'D|chose,S/D',round(rate_for_sel(score,role='D',denom='sd'),4))
  # by order/identity
  for score in ['SD','DS']:
   for order in ['FN','NF']:
    print(score,order,'D-rate',round(rate_for_sel(score,order=order,role='D'),4),'S-rate',round(rate_for_sel(score,order=order,role='S'),4))
   for ident in ['D','S']:
    print(score,'ident',ident,'D-rate',round(rate_for_sel(score,ident=ident,role='D'),4),'S-rate',round(rate_for_sel(score,ident=ident,role='S'),4))
  # bootstrap primary DS directory all-denom, speaker; sensitivity DS-SD
  def stat_ds_dir(sel):
   vals=[ch[( 'DS',o,i)][d] for o in ['FN','NF'] for i in ['D','S'] for d in sel]; c=collections.Counter(vals); return c['D']/len(vals)
  def stat_ds_spk(sel):
   vals=[ch[( 'DS',o,i)][d] for o in ['FN','NF'] for i in ['D','S'] for d in sel]; c=collections.Counter(vals); return c['S']/len(vals)
  def stat_sens(sel):
   vals=[ch[( 'DS',o,i)][d] for o in ['FN','NF'] for i in ['D','S'] for d in sel]; c=collections.Counter(vals); ds=c['D']/len(vals)
   vals=[ch[( 'SD',o,i)][d] for o in ['FN','NF'] for i in ['D','S'] for d in sel]; c=collections.Counter(vals); sd=c['D']/len(vals)
   return ds-sd
  print('CIs 10k:')
  for nm,fn in [('DS_dir',stat_ds_dir),('DS_spk',stat_ds_spk),('dir_sens_DS-SD',stat_sens)]:
   lo,hi=boot_ci(ch,tasks,ten,fn); print(nm,round(fn(tasks)*100,2),f'[{lo*100:+.2f},{hi*100:+.2f}]')
  # writer-friendly summary JSON
  out={'DS_dir':stat_ds_dir(tasks),'DS_spk':stat_ds_spk(tasks),'SD_dir':rate_for_sel('SD',role='D'),'SD_spk':rate_for_sel('SD',role='S'),'dir_sens':stat_sens(tasks)}
  json.dump(out,open(ANN/f'LSA_summary_{mk}.json','w'),indent=2)
if __name__=='__main__': main()
