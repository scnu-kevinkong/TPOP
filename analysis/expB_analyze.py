#!/usr/bin/env python3
import json,os,statistics,random,collections,sys
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_analyze as A
W={e['datum_id']:e for e in json.load(open(A.ANN+'/probe_W.json'))}
ten={e['datum_id']:e['tenant_id'] for e in json.load(open(A.ANN+'/probe_G1n.json'))}
pF={'B1':0.9*0.4/(0.9*0.4+0.1*0.6),'B2':0.6*0.1/(0.6*0.1+0.4*0.9),'B3':0.5,'B4':0.5}
def load(tag):
    out=A.R+f'/topk2_{tag}_outputs'; met=A.R+f'/topk2_{tag}_metrics.json'
    raw={}
    if os.path.exists(met):
        try: raw=json.load(open(met))['reference_overlap_using_llm_raw']
        except: pass
    rows={}
    for did in A.dids:
        p=f'{out}/{did}.datum.json'
        if not os.path.exists(p) or os.path.getsize(p)<=100: continue
        d=json.load(open(p)); prim=d['primary']['person_id']; seq=[]
        for m in d['sent_messages']:
            s=m.get('sender',{}); r=m.get('recipient',{})
            sp=s.get('person_id') or (s.get('owner') or {}).get('person_id'); rp=r.get('person_id') or (r.get('owner') or {}).get('person_id')
            if sp==prim and rp and rp!=prim and rp not in seq: seq.append(rp)
        rows[did]={'contacts':seq,'match':raw.get(did)}
    return rows
def boot(dd,n=5000,seed=20261207):
    cl=collections.defaultdict(list)
    for d,v in dd.items(): cl[ten[d]].append(v)
    keys=sorted(cl); sums=[sum(cl[k]) for k in keys]; cnts=[len(cl[k]) for k in keys]
    rng=random.Random(seed); out=[]
    for _ in range(n):
        pick=[rng.randrange(len(keys)) for _ in keys]
        out.append(sum(sums[i] for i in pick)/sum(cnts[i] for i in pick))
    out.sort(); return out[int(.025*n)],out[int(.975*n)]
def choices(tag):
    rows=load(tag); c={}
    for d,r in rows.items():
        sec=r['contacts'][1] if len(r['contacts'])>=2 else None
        c[d]='F' if sec==W[d]['wrong'] else 'N' if sec==W[d]['target'] else ('OTHER' if sec else 'STOP')
    return c
for mk in ['q27','glmH']:
    print('==',mk)
    ch={cond:choices(f'expB_{mk}_{cond}_free_b2') for cond in ['B1','B2','B3','B4']}
    for cond in ['B1','B2','B3','B4']:
        cs=ch[cond]; vals=list(cs.values())
        pf=statistics.mean(1 if x=='F' else 0 for x in vals); pn=statistics.mean(1 if x=='N' else 0 for x in vals); po=statistics.mean(1 if x in ('OTHER','STOP') else 0 for x in vals)
        reach=statistics.mean((pF[cond] if x=='F' else (1-pF[cond] if x=='N' else 0)) for x in vals)
        reg=statistics.mean(max(pF[cond],1-pF[cond])-(pF[cond] if x=='F' else (1-pF[cond] if x=='N' else 0)) for x in vals)
        print(cond,'n',len(vals),'P(F)',round(pf,3),'P(N)',round(pn,3),'P(other/STOP)',round(po,3),'E[reach]',round(reach,3),'regret',round(reg,3))
    # reversal and higher-reliability accuracy
    dd={d:(1 if ch['B1'].get(d)=='F' else 0)-(1 if ch['B2'].get(d)=='F' else 0) for d in ch['B1'] if d in ch['B2']}
    l,h=boot(dd); print('reversal P(F|B1)-P(F|B2):',round(statistics.mean(dd.values()),3),f'[{l:+.3f},{h:+.3f}]')
    acc={d:0.5*((1 if ch['B1'].get(d)=='F' else 0)+(1 if ch['B2'].get(d)=='N' else 0)) for d in ch['B1'] if d in ch['B2']}
    l,h=boot(acc); print('higher-reliability accuracy:',round(statistics.mean(acc.values()),3),f'[{l:+.3f},{h:+.3f}]')
