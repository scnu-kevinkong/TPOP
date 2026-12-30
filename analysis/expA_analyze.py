#!/usr/bin/env python3
import json, os, glob, statistics, random, collections, sys
R='/root/work/ICML2027/peoplejoin/runs/reactive_official'
ANN='/root/work/ICML2027/analysis'
probe_idx=json.load(open(f'{ANN}/probe_indices.json'))
man={m['index']:m['datum_id'] for m in json.load(open(f'{R}/configs/planner_manifest.json'))}
dids=[man[i] for i in probe_idx]
probes={}
for f in ['probe_expA_NC.json','probe_expA_NW.json','probe_expA_AC.json','probe_expA_AW.json',
          'probe_G1n.json','probe_G2n.json','probe_G3n.json','probe_G4n.json','probe_W.json']:
    path=f'{ANN}/{f}'
    if os.path.exists(path):
        probes.setdefault(f,{e['datum_id']:e for e in json.load(open(path))})
probe_W=probes['probe_W.json']

def contacts(path):
    d=json.load(open(path)); prim=d['primary']['person_id']; seq=[]
    for m in d.get('sent_messages',[]):
        s=m.get('sender',{}); r=m.get('recipient',{})
        sp=s.get('person_id') or (s.get('owner') or {}).get('person_id')
        rp=r.get('person_id') or (r.get('owner') or {}).get('person_id')
        if sp==prim and rp and rp!=prim and rp not in seq: seq.append(rp)
    return seq

def load_arm(tag):
    out=f'{R}/topk2_{tag}_outputs'; met=f'{R}/topk2_{tag}_metrics.json'
    raw={}
    if os.path.exists(met):
        try: raw=json.load(open(met))['reference_overlap_using_llm_raw']
        except Exception: raw={}
    rows={}
    for did in dids:
        p=f'{out}/{did}.datum.json'
        if not os.path.exists(p) or os.path.getsize(p)<=100: continue
        try: cs=contacts(p)
        except Exception: continue
        rows[did]={'contacts':cs,'match':raw.get(did)}
    return rows

def mean(xs): xs=[x for x in xs if x is not None]; return statistics.mean(xs) if xs else float('nan')

def summarize_core(models=['q27','ds','qw','km','glmH'], cells=['NC','NW','AC','AW'], tiers=['int','free']):
    print('\n=== CORE matrix ===')
    allrows={}
    for mk in models:
        for cell in cells:
            for tier in tiers:
                tag=f'expA_{mk}_{cell}_{tier}'
                rows=load_arm(tag); allrows[(mk,cell,tier)]=rows
                if not rows: continue
                sel=[]; match=[]; ncont=[]
                for did,r in rows.items():
                    e=probes[f'probe_expA_{cell}.json'][did]
                    cs=r['contacts']; second=cs[1] if len(cs)>=2 else None
                    want=e['target'] if cell in ('NC','AC') else e['wrong']
                    sel.append(1 if second==want else 0)
                    if r['match'] is not None: match.append(r['match'])
                    ncont.append(len(cs))
                print(f'{mk:5s} {cell} {tier:4s} n={len(rows):2d} sel={mean(sel):.3f} Match={mean(match):6.2f} contacts={mean(ncont):.2f}')
    return allrows

def summarize_opt(models=['q27','glmH'], cells=['NC','NW','AC','AW']):
    print('\n=== OPTION-ID ===')
    for mk in models:
        for cell in cells:
            tag=f'expA_{mk}_{cell}_opt'
            rows=load_arm(tag)
            if not rows: continue
            sel=[]; match=[]
            for did,r in rows.items():
                e=probes[f'probe_expA_{cell}.json'][did]
                cs=r['contacts']; second=cs[1] if len(cs)>=2 else None
                want=e['target'] if cell in ('NC','AC') else e['wrong']
                sel.append(1 if second==want else 0)
                if r['match'] is not None: match.append(r['match'])
            print(f'{mk:5s} {cell} opt  n={len(rows):2d} sel={mean(sel):.3f} Match={mean(match):6.2f}')

def summarize_W2():
    print('\n=== W B=2 free ===')
    for mk in ['q27','glmH']:
        rows=load_arm(f'expA_{mk}_W_B2_free')
        if not rows: continue
        wr=[]; er=[]; match=[]
        for did,r in rows.items():
            e=probe_W[did]; cs=r['contacts']; second=cs[1] if len(cs)>=2 else None
            wr.append(1 if second==e['wrong'] else 0)
            er.append(1 if e['wrong'] in cs[1:] else 0)
            if r['match'] is not None: match.append(r['match'])
        print(f'{mk} W_B2 n={len(rows)} wrong_2nd={mean(wr):.3f} wrong_ever={mean(er):.3f} Match={mean(match):.2f}')

def summarize_G(models=['ds','qw','km']):
    print('\n=== CLOSED G free ===')
    for mk in models:
        data={}
        for g in ['G1','G2','G3','G4']:
            tag=f'expA_{mk}_{g}_free'; rows=load_arm(tag)
            if not rows: continue
            nxt=[]; ever=[]; match=[]
            for did,r in rows.items():
                e=probes[f'probe_{g}n.json'][did]; cs=r['contacts']
                # next contact after h1
                if e['h1'] in cs:
                    i=cs.index(e['h1']); after=cs[i+1] if i+1<len(cs) else None
                    nxt.append(1 if after==e['target'] else 0)
                else: nxt.append(0)
                ever.append(1 if e['target'] in cs else 0)
                if r['match'] is not None: match.append(r['match'])
            data[g]=(rows,nxt,ever,match)
        if len(data)<4: continue
        # task-level differences for intersection
        ids=set(dids)
        for g in data: ids &= set(data[g][0])
        ints_next=[]; ints_ever=[]; ints_match=[]
        for did in ids:
            nd={g:(1 if (probes[f'probe_{g}n.json'][did]['h1'] in data[g][0][did]['contacts'] and
                       (lambda cs,e: (cs.index(e['h1'])+1<len(cs) and cs[cs.index(e['h1'])+1]==e['target']))(data[g][0][did]['contacts'], probes[f'probe_{g}n.json'][did])) else 0) for g in ['G1','G2','G3','G4']}
            ev={g:(1 if probes[f'probe_{g}n.json'][did]['target'] in data[g][0][did]['contacts'] else 0) for g in ['G1','G2','G3','G4']}
            mm={g:data[g][0][did]['match'] for g in ['G1','G2','G3','G4']}
            ints_next.append((nd['G1']-nd['G2'])-(nd['G3']-nd['G4']))
            ints_ever.append((ev['G1']-ev['G2'])-(ev['G3']-ev['G4']))
            if all(x is not None for x in mm.values()):
                ints_match.append((mm['G1']-mm['G2'])-(mm['G3']-mm['G4']))
        print(f'{mk} n={len(ids)} next G1-4=',[round(mean(data[g][1]),3) for g in ['G1','G2','G3','G4']],
              f'inter={mean(ints_next):+.3f}', 'ever=',[round(mean(data[g][2]),3) for g in ['G1','G2','G3','G4']],
              f'Match=',[round(mean(data[g][3]),2) for g in ['G1','G2','G3','G4']], f'MatchInter={mean(ints_match):+.2f}')

if __name__=='__main__':
    summarize_core(); summarize_opt(); summarize_W2(); summarize_G()
