#!/usr/bin/env python3
"""Recompute Table 15 (LSA-SR symmetric-template) stratified Excess and DS-SD interaction."""
import csv, collections, statistics, random
from pathlib import Path

def main():
    d=Path(__file__).resolve().parents[1]/'data'
    rows=list(csv.DictReader(open(d/'lsasr_choices_57.csv')))
    ten={r['datum_id']:r['tenant_id'] for r in rows}
    D=collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in rows:
        ch={'speaker':'F','directory':'N','STOP':'O'}.get(r['choice'],'O')
        D[r['model']][(int(r['run']),r['score'],r['order'],r['identity'],r['datum_id'])]=ch
    tasks=sorted(ten)
    def ps(score):
        out={}
        for mk in ['glmH','dspro']:
            sw={}; rp={}
            for x in tasks:
                vals=[]; reps=[]
                for ident in ['D','S']:
                    v=[D[mk][(1,score,'FN',ident,x)],D[mk][(1,score,'NF',ident,x)],D[mk][(2,score,'FN',ident,x)],D[mk][(2,score,'NF',ident,x)]]
                    vals += [v[0]!=v[1],v[2]!=v[3],v[0]!=v[3],v[2]!=v[1]]
                    reps += [D[mk][(1,score,o,ident,x)]!=D[mk][(2,score,o,ident,x)] for o in ['FN','NF']]
                sw[x]=statistics.mean(vals); rp[x]=statistics.mean(reps)
            out[mk]=(sw,rp)
        return out
    P={s:ps(s) for s in ['SD','DS']}
    def metrics(sel):
        r={}
        for s in ['SD','DS']:
            for mk in ['glmH','dspro']:
                sw,rp=P[s][mk]; r[(s,mk)]=statistics.mean(sw[x]-rp[x] for x in sel)
        for s in ['SD','DS']: r[(s,'delta')]=r[(s,'dspro')]-r[(s,'glmH')]
        r[('interaction','delta')]=r[('DS','delta')]-r[('SD','delta')]
        return r
    base=metrics(tasks)
    print('### Table 15 recomputation (LSA-SR, 57 tasks, 19 tenants)')
    print('| Score | GLM Excess | DeepSeek Excess | Delta (DS-GLM) | 95% CI |')
    print('|---|---:|---:|---:|---:|')
    clusters=collections.defaultdict(list)
    for x in tasks: clusters[ten[x]].append(x)
    keys=sorted(clusters); rng=random.Random(20261223); outs=collections.defaultdict(list)
    for _ in range(10000):
        sel=[]
        for k in keys: sel.extend(clusters[rng.choice(keys)])
        m=metrics(sel)
        for k,v in m.items(): outs[k].append(v)
    for s in ['SD','DS']:
        a=sorted(outs[(s,'delta')]);
        print(f"| {s} | {base[(s,'glmH')]*100:.2f} | {base[(s,'dspro')]*100:.2f} | {base[(s,'delta')]*100:+.2f} | [{a[249]*100:+.2f},{a[9749]*100:+.2f}] |")
    a=sorted(outs[('interaction','delta')])
    print(f"| DS-SD interaction | | | {base[('interaction','delta')]*100:+.2f} | [{a[249]*100:+.2f},{a[9749]*100:+.2f}] |")
if __name__=='__main__': main()
