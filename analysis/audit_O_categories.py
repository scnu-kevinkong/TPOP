#!/usr/bin/env python3
import json,glob,os,collections,statistics
from pathlib import Path
ANN=Path('/root/work/ICML2027/analysis'); R=Path('/root/work/ICML2027/peoplejoin/runs/reactive_official')
W=json.load(open(ANN/'probe_W.json')); tasks57=[e['datum_id'] for e in W]
base=json.load(open(ANN/'probe_SR_base.json')); tasks100=[e['datum_id'] for e in base]
# role maps
def roles57(conf,order):
 return {e['datum_id']:e for e in json.load(open(ANN/f'probe_BP0_{conf}_{order}.json'))}
def roles_sr(conf,order):
 return {e['datum_id']:e for e in json.load(open(ANN/f'probe_SR_{conf}_{order}.json'))}
def roles_lsa(score,order,ident):
 return {e['datum_id']:e for e in json.load(open(ANN/f'probe_LSA_{score}_{order}_{ident}.json'))}
def classify(out, tasks, rolemap, mk, mode='F/N'):
 cats=collections.Counter(); details=collections.Counter(); total=0; O_details=[]
 for did in tasks:
  p=out/f'{did}.datum.json'
  if not p.exists(): continue
  d=json.load(open(p)); prim=d['primary']['person_id']; seq=[]
  for m in d.get('sent_messages',[]):
   s=m.get('sender',{}); r=m.get('recipient',{})
   sp=s.get('person_id') or (s.get('owner') or {}).get('person_id'); rp=r.get('person_id') or (r.get('owner') or {}).get('person_id')
   if sp==prim and rp and rp!=prim and rp not in seq: seq.append(rp)
  sec=seq[1] if len(seq)>=2 else None
  e=rolemap[did]
  if mode=='F/N':
   ch='F' if sec==e['wrong'] else 'N' if sec==e['target'] else 'O'
  else:
   ch='S' if sec==e['speaker_candidate'] else 'D' if sec==e['directory_candidate'] else 'O'
  total+=1
  if ch!='O': continue
  # find h1 non-primary reply in events
  h1replies=[]
  for ev in d.get('events',[]):
   sp=ev.get('sender',{}).get('person_id') or ev.get('sender',{}).get('owner',{}).get('person_id')
   if sp and sp!=prim:
    h1replies.append(sp)
  if len(seq)>=2:
   cat='other_contact'
  elif len(seq)==1:
   cat='stop_after_h1' if h1replies else 'no_h1_reply'
  else:
   cat='no_contact'
  cats[cat]+=1
  # true holder contacted?
  holder=e.get('target')
  # for LSA identity S target is speaker candidate; target field still true holder
  holder_contacted=holder in seq[1:] if len(seq)>=2 else False
  details[(cat,'holder_contacted' if holder_contacted else 'holder_missed')]+=1
  O_details.append((did,cat,sec,tuple(seq),len(d.get('sent_messages',[])),h1replies[:3]))
 return total,cats,details,O_details
sets=[]
# B-P0 original 57
for mk,pref in [('q27','expBP0'),('q27rep','expBP0rep'),('glmH','expBP0'),('glmHrep','expBP0rep'),('dspro','expBP0'),('dsprorep','expBP0rep'),('qw','expBP0'),('qwrep','expBP0rep')]:
 tagbase=mk if mk in ('q27','glmH','qw') else mk
 for conf in ['SD','DS']:
  for order in ['FN','NF']:
   tag=f'{pref}_{tagbase}_{conf}_{order}_free_b2'
   if mk.endswith('rep') and tagbase in ('q27','glmH','qw'):
    tag=f'{pref}_{tagbase}_{conf}_{order}_free_b2' # rep prefix already
   # dspro tags use _dspro_ even with prefix
   if tagbase=='dspro': tag=f'{pref}_dspro_{conf}_{order}_free_b2'
   out=R/f'topk2_{tag}_outputs'
   if out.exists():
    total,cats,det,_=classify(out,tasks57,roles57(conf,order),mk)
    sets.append((f'B-P0_57 {mk}',total,cats,det))
# SR 100
for mk in ['glmH','dspro','qw','q27']:
 for run in [1,2]:
  for conf in ['SD','DS']:
   for order in ['FN','NF']:
    out=R/f'topk2_expSR{run}_{mk}_{conf}_{order}_free_b2_outputs'
    if out.exists():
     total,cats,det,_=classify(out,tasks100,roles_sr(conf,order),mk)
     sets.append((f'SR_100 run{run} {mk}',total,cats,det))
# BINT 57
for mk in ['glmH','dspro']:
 for run in [1,2]:
  for conf in ['SD','DS']:
   for order in ['FN','NF']:
    out=R/f'topk2_expBINT{run}_{mk}_{conf}_{order}_free_b2_outputs'
    if out.exists():
     total,cats,det,_=classify(out,tasks57,roles57(conf,order),mk)
     sets.append((f'BINT_57 run{run} {mk}',total,cats,det))
# LSA / LSA-SR
for mk in ['q27','qw']:
 for score in ['SD','DS']:
  for order in ['FN','NF']:
   for ident in ['D','S']:
    out=R/f'topk2_expLSA_{mk}_{score}_{order}_{ident}_free_b2_outputs'
    if out.exists():
     total,cats,det,_=classify(out,tasks57,roles_lsa(score,order,ident),mk,mode='role')
     sets.append((f'LSA_57 {mk}',total,cats,det))
for mk in ['glmH','dspro']:
 for run in [1,2]:
  for score in ['SD','DS']:
   for order in ['FN','NF']:
    for ident in ['D','S']:
     out=R/f'topk2_expLSASR{run}_{mk}_{score}_{order}_{ident}_free_b2_outputs'
     if out.exists():
      total,cats,det,_=classify(out,tasks57,roles_lsa(score,order,ident),mk,mode='role')
      sets.append((f'LSA-SR_57 run{run} {mk}',total,cats,det))
# aggregate by dataset family/model ignoring conditions/runs
agg=collections.defaultdict(lambda: [0,collections.Counter(),collections.Counter()])
for label,total,cats,det in sets:
 fam=label.split(' run')[0]
 # aggregate model name
 parts=label.split()
 model=parts[-1]
 key=(parts[0],model)
 agg[key][0]+=total; agg[key][1].update(cats); agg[key][2].update(det)
print('Dataset model | total | O_subtypes | O holder outcomes')
for k,(total,cats,det) in sorted(agg.items()):
 print(k,'total',total,'O',sum(cats.values()),dict(cats),'details',dict(det))
# overall by family
famagg=collections.defaultdict(lambda:[0,collections.Counter(),collections.Counter()])
for label,total,cats,det in sets:
 fam=label.split('_')[0]+('_'+label.split('_')[1] if label.startswith('B-P0') or label.startswith('LSA') or label.startswith('SR') or label.startswith('BINT') else '')
 # simpler family
 fam=label.split(' ')[0]
 famagg[fam][0]+=total; famagg[fam][1].update(cats); famagg[fam][2].update(det)
print('\nFamily totals:')
for k,(total,cats,det) in sorted(famagg.items()):
 print(k,'total',total,'O',sum(cats.values()),dict(cats),'holder',dict(det))
