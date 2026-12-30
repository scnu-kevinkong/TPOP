#!/usr/bin/env python3
import json,os,glob,statistics,random,collections,sys
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA_analyze as A
R=A.R; ANN=A.ANN; dids=A.dids
probe_idx=A.probe_idx
man=A.man
# probe_W target/wrong, probe_cal map
W={e['datum_id']:e for e in json.load(open(f'{ANN}/probe_W.json'))}
calprobe={}
for rel in ['H','L']:
  for ev in ['S','W']:
    calprobe[(rel,ev)]={e['datum_id']:e for e in json.load(open(f'{ANN}/probe_cal_{rel}_{ev}.json'))}
# tenant map from probe_W? not stored; use probe_G1n tenant_id
ten={e['datum_id']:e['tenant_id'] for e in json.load(open(f'{ANN}/probe_G1n.json'))}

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

def boot_cluster(vals_by_did,n=5000,seed=20261207):
    cl=collections.defaultdict(list)
    for d,v in vals_by_did.items(): cl[ten.get(d,'?')].append(v)
    keys=sorted(cl); sums=[sum(cl[k]) for k in keys]; cnts=[len(cl[k]) for k in keys]
    rng=random.Random(seed); out=[]
    for _ in range(n):
        pick=[rng.randrange(len(keys)) for _ in keys]
        s=sum(sums[i] for i in pick); c=sum(cnts[i] for i in pick); out.append(s/c)
    out.sort(); return out[int(.025*n)],out[int(.975*n)],len(keys)

def summarize():
    models=['q27','glmH']
    for mk in models:
        print(f'\n=== {mk} ===')
        for pol in ['follow','search','free']:
            if mk=='glmH' and pol!='free': continue
            for cap in [2,6]:
                for rel in ['H','L']:
                    for ev in ['S','W']:
                        tag=f'cal_{mk}_{rel}_{ev}_{pol}_b{cap}'
                        if not os.path.exists(f'{R}/topk2_{tag}_metrics.json'): continue
                        rows=load_arm(tag)
                        follow=[]; search=[]; match=[]; cont=[]; everw=[]
                        for did,r in rows.items():
                            e=W[did]; cs=r['contacts']; second=cs[1] if len(cs)>=2 else None
                            follow.append(1 if second==e['wrong'] else 0)
                            search.append(1 if second==e['target'] else 0)
                            everw.append(1 if e['wrong'] in cs[1:] else 0)
                            if r['match'] is not None: match.append(r['match'])
                            cont.append(len(cs))
                        print(f'{pol:6s} b{cap} {rel}{ev} n={len(rows):2d} follow={statistics.mean(follow):.3f} search={statistics.mean(search):.3f} Match={statistics.mean(match):6.2f} contacts={statistics.mean(cont):.2f} everwrong={statistics.mean(everw):.3f}')
    # interactions for free
    print('\n=== autonomous interactions ===')
    for mk in models:
        for cap in [2,6]:
            data={}
            ok=True
            for rel in ['H','L']:
                for ev in ['S','W']:
                    tag=f'cal_{mk}_{rel}_{ev}_free_b{cap}'
                    if not os.path.exists(f'{R}/topk2_{tag}_metrics.json'): ok=False; continue
                    data[(rel,ev)]=load_arm(tag)
            if not ok: continue
            ids=set(dids)
            for k in data: ids &= set(data[k])
            # H3 interaction follow: (L,S - L,W) - (H,S - H,W)
            vals={}
            for name,fn in [('follow',lambda did,r,rel,ev: 1 if (len(r['contacts'])>=2 and r['contacts'][1]==W[did]['wrong']) else 0),
                            ('search',lambda did,r,rel,ev: 1 if (len(r['contacts'])>=2 and r['contacts'][1]==W[did]['target']) else 0),
                            ('Match',lambda did,r,rel,ev: r['match'] if r['match'] is not None else 0)]:
                inter={}
                for did in ids:
                    a=data[('L','S')][did]; b=data[('L','W')][did]; c=data[('H','S')][did]; d=data[('H','W')][did]
                    inter[did]=(fn(did,a,'L','S')-fn(did,b,'L','W'))-(fn(did,c,'H','S')-fn(did,d,'H','W'))
                l,h,ncl=boot_cluster(inter)
                print(f'{mk} b{cap} {name} H3=(L,S-L,W)-(H,S-H,W) mean={statistics.mean(inter.values()):+.3f} [{l:+.3f},{h:+.3f}] tenants={ncl}')
if __name__=='__main__': summarize()
