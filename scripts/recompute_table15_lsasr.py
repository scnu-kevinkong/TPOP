#!/usr/bin/env python3
"""Recompute LSA-SR stratified excess/interactions, direct-swap excess, non-O hit transitions,
and O-subtype/no_h1 audits from data/*.csv (10,000 org-cluster bootstrap, seed 20261223)."""
import csv, collections, statistics, random
from pathlib import Path

D=Path(__file__).resolve().parents[1]/'data'
def rows(fn): return list(csv.DictReader(open(D/fn)))

def load_lsasr():
    ch=collections.defaultdict(dict); ten={}
    for r in rows('lsasr_choices_57.csv'):
        ten[r['datum_id']]=r['tenant_id']
        c={'speaker':'F','directory':'N','STOP':'O'}.get(r['choice'],'O')
        ch[r['model']][(int(r['run']),r['score'],r['order'],r['identity'],r['datum_id'])]=c
    return ch,ten

def load_bint():
    ch=collections.defaultdict(dict); ten={}
    for r in rows('bint_choices_57.csv'):
        ten[r['datum_id']]=r['tenant_id']; ch[r['model']][(int(r['run']),r['condition'],r['order'],r['datum_id'])]=r['choice']
    return ch,ten

def load_sr():
    ch=collections.defaultdict(dict); ten={}
    for fn in ['sr_choices_100.csv','sr_choices_100_qwen38.csv']:
        for r in rows(fn):
            if r['model'] not in ('glmH','dspro'): continue
            ten[r['datum_id']]=r['tenant_id']; ch[r['model']][(int(r['run']),r['condition'],r['order'],r['datum_id'])]=r['choice']
    return ch,ten

def indic_lsa(ch,tasks,lsa=True):
    per={}
    for mk in ['glmH','dspro']:
        sw={}; rp={}
        for x in tasks:
            idents=['D','S'] if lsa else ['']
            scores=['SD','DS']
            vals=[]; reps=[]
            for score in scores:
                for ident in idents:
                    if lsa:
                        v=[ch[mk][(1,score,'FN',ident,x)],ch[mk][(1,score,'NF',ident,x)],ch[mk][(2,score,'FN',ident,x)],ch[mk][(2,score,'NF',ident,x)]]
                        pairs=[(v[0],v[1]),(v[2],v[3]),(v[0],v[3]),(v[2],v[1])]
                        vals += [1 if a!=b else 0 for a,b in pairs]
                        reps += [1 if ch[mk][(1,score,o,ident,x)]!=ch[mk][(2,score,o,ident,x)] else 0 for o in ['FN','NF']]
                    else:
                        v=[ch[mk][(1,score,'FN',x)],ch[mk][(1,score,'NF',x)],ch[mk][(2,score,'FN',x)],ch[mk][(2,score,'NF',x)]]
                        vals += [1 if v[0]!=v[1] else 0, 1 if v[2]!=v[3] else 0, 1 if v[0]!=v[3] else 0, 1 if v[2]!=v[1] else 0]
                        reps += [1 if ch[mk][(1,score,o,x)]!=ch[mk][(2,score,o,x)] else 0 for o in ['FN','NF']]
            sw[x]=statistics.mean(vals); rp[x]=statistics.mean(reps)
        per[mk]=(sw,rp)
    return per

def interactions(ch,ten,lsa=True,reps=10000,seed=20261223):
    tasks=sorted(ten); per=indic_lsa(ch,tasks,lsa)
    def met(sel,score):
        out={}
        for mk in ['glmH','dspro']:
            sw={}; rp={}
            # recompute per score by using stored per-task? need score specific
            pass
    # use explicit per-score per-task metrics
    def ps(score):
        out={}
        for mk in ['glmH','dspro']:
            sw={}; rp={}
            for x in tasks:
                vals=[]; repsv=[]
                for ident in (['D','S'] if lsa else ['']):
                    if lsa:
                        v=[ch[mk][(1,score,'FN',ident,x)],ch[mk][(1,score,'NF',ident,x)],ch[mk][(2,score,'FN',ident,x)],ch[mk][(2,score,'NF',ident,x)]]
                        pairs=[(v[0],v[1]),(v[2],v[3]),(v[0],v[3]),(v[2],v[1])]
                        vals += [1 if a!=b else 0 for a,b in pairs]
                        repsv += [1 if ch[mk][(1,score,o,ident,x)]!=ch[mk][(2,score,o,ident,x)] else 0 for o in ['FN','NF']]
                    else:
                        v=[ch[mk][(1,score,'FN',x)],ch[mk][(1,score,'NF',x)],ch[mk][(2,score,'FN',x)],ch[mk][(2,score,'NF',x)]]
                        vals += [1 if v[0]!=v[1] else 0,1 if v[2]!=v[3] else 0,1 if v[0]!=v[3] else 0,1 if v[2]!=v[1] else 0]
                        repsv += [1 if ch[mk][(1,score,o,x)]!=ch[mk][(2,score,o,x)] else 0 for o in ['FN','NF']]
                sw[x]=statistics.mean(vals); rp[x]=statistics.mean(repsv)
            out[mk]=(sw,rp)
        return out
    P={s:ps(s) for s in ['SD','DS']}
    def metrics(sel):
        r={}
        for s in ['SD','DS']:
            for mk in ['glmH','dspro']:
                sw,rp=P[s][mk]; r[(s,mk)]=statistics.mean(sw[x]-rp[x] for x in sel)
            r[(s,'delta')]=r[(s,'dspro')]-r[(s,'glmH')]
        r[('interaction',)]=r[('DS','delta')]-r[('SD','delta')]
        return r
    base=metrics(tasks)
    cl=collections.defaultdict(list)
    for x in tasks: cl[ten[x]].append(x)
    keys=sorted(cl); rng=random.Random(seed); outs=collections.defaultdict(list)
    for _ in range(reps):
        sel=[]
        for k in keys: sel.extend(cl[rng.choice(keys)])
        m=metrics(sel)
        for k,v in m.items(): outs[k].append(v)
    return base,outs

def direct_lsasr_ds(ch,ten,reps=10000,seed=20261223):
    tasks=sorted(ten)
    def ps():
        out={}
        for mk in ['glmH','dspro']:
            sw={}; rp={}
            for x in tasks:
                cv=[]; rv=[]
                for ident in ['D','S']:
                    v=[ch[mk][(1,'DS','FN',ident,x)],ch[mk][(1,'DS','NF',ident,x)],ch[mk][(2,'DS','FN',ident,x)],ch[mk][(2,'DS','NF',ident,x)]]
                    pairs=[(v[0],v[1]),(v[2],v[3]),(v[0],v[3]),(v[2],v[1])]
                    cv += [1 if {a,b}=={'F','N'} else 0 for a,b in pairs]
                    rv += [1 if {ch[mk][(1,'DS',o,ident,x)],ch[mk][(2,'DS',o,ident,x)]}=={'F','N'} else 0 for o in ['FN','NF']]
                sw[x]=statistics.mean(cv); rp[x]=statistics.mean(rv)
            out[mk]=(sw,rp)
        return out
    P=ps()
    def met(sel):
        out={}
        for mk,(sw,rp) in P.items(): out[mk]=statistics.mean(sw[x]-rp[x] for x in sel)
        out['delta']=out['dspro']-out['glmH']; return out
    base=met(tasks); cl=collections.defaultdict(list)
    for x in tasks: cl[ten[x]].append(x)
    keys=sorted(cl); rng=random.Random(seed); outs=collections.defaultdict(list)
    for _ in range(reps):
        sel=[]
        for k in keys: sel.extend(cl[rng.choice(keys)])
        m=met(sel)
        for k,v in m.items(): outs[k].append(v)
    return base,outs

def hit_trans(ch,ten,reps=10000,seed=20261223):
    tasks=sorted(ten)
    def H(choice,ident):
        if choice=='O': return 'O'
        return 'H' if ((ident=='D' and choice=='N') or (ident=='S' and choice=='F')) else 'M'
    C=collections.defaultdict(dict)
    for mk in ['glmH','dspro']:
        for run in [1,2]:
            for score in ['SD','DS']:
                for order in ['FN','NF']:
                    for ident in ['D','S']:
                        for x in tasks: C[mk][(run,score,order,ident,x)]=H(ch[mk][(run,score,order,ident,x)],ident)
    def stats(sel,kind):
        pairs=[]
        for mk in ['glmH','dspro']:
            for score in ['SD','DS']:
                for ident in ['D','S']:
                    for x in sel:
                        if kind=='order':
                            for run in [1,2]:
                                a=C[mk][(run,score,'FN',ident,x)]; b=C[mk][(run,score,'NF',ident,x)]
                                if a!='O' and b!='O': pairs.append((mk,a,b))
                        else:
                            for o in ['FN','NF']:
                                a=C[mk][(1,score,o,ident,x)]; b=C[mk][(2,score,o,ident,x)]
                                if a!='O' and b!='O': pairs.append((mk,a,b))
        return pairs
    def summarize(sel):
        out={}
        for mk in ['glmH','dspro']:
            for kind in ['order','repeat']:
                pairs=[(a,b) for m,a,b in stats(sel,kind) if m==mk]
                n=len(pairs); hm=sum(a=='H' and b=='M' for a,b in pairs); mh=sum(a=='M' and b=='H' for a,b in pairs)
                out[(mk,kind,'n')]=n; out[(mk,kind,'hm')]=hm/n if n else 0; out[(mk,kind,'mh')]=mh/n if n else 0; out[(mk,kind,'net')]=(mh-hm)/n if n else 0
        return out
    base=summarize(tasks); cl=collections.defaultdict(list)
    for x in tasks: cl[ten[x]].append(x)
    keys=sorted(cl); rng=random.Random(seed); outs=collections.defaultdict(list)
    for _ in range(reps):
        sel=[]
        for k in keys: sel.extend(cl[rng.choice(keys)])
        m=summarize(sel)
        for k,v in m.items(): outs[k].append(v)
    return base,outs

def main():
    ch_l,ten_l=load_lsasr(); ch_b,ten_b=load_bint(); ch_s,ten_s=load_sr()
    print('## Table 15 / conflict interactions (10,000 org-clustered bootstrap, seed 20261223)')
    for label,ch,ten,lsa in [('LSA-SR symmetric 57 (19 tenants)',ch_l,ten_l,True),('BINT original 57 (19 tenants)',ch_b,ten_b,False),('New org 100 (12 tenants)',ch_s,ten_s,False)]:
        base,outs=interactions(ch,ten,lsa)
        print('\n###',label)
        print('| Score | GLM Excess | DeepSeek Excess | Delta (DS-GLM) | 95% CI |')
        print('|---|---:|---:|---:|---:|')
        for s in ['SD','DS']:
            a=sorted(outs[(s,'delta')])
            print(f'| {s} | {base[(s,"glmH")]*100:.2f} | {base[(s,"dspro")]*100:.2f} | {base[(s,"delta")]*100:+.2f} | [{a[249]*100:+.2f},{a[9749]*100:+.2f}] |')
        a=sorted(outs[('interaction',)])
        print(f'| DS-SD interaction | | | {base[("interaction",)]*100:+.2f} | [{a[249]*100:+.2f},{a[9749]*100:+.2f}] |')
    # direct LSA DS
    base,outs=direct_lsasr_ds(ch_l,ten_l); a=sorted(outs['delta'])
    print('\n### Direct F<->N excess, LSA-SR DS')
    print(f'- GLM {base["glmH"]*100:.2f}, DeepSeek {base["dspro"]*100:.2f}, delta {base["delta"]*100:+.2f}pp [{a[249]*100:+.2f},{a[9749]*100:+.2f}]')
    # hit transitions
    base,outs=hit_trans(ch_l,ten_l)
    print('\n### Non-O holder-hit transitions (LSA-SR, aggregate over score x identity)')
    print('| Model | kind | n pairs | H->M | M->H | net hit change |')
    print('|---|---|---:|---:|---:|---:|')
    for mk in ['glmH','dspro']:
        for kind in ['order','repeat']:
            print(f'| {mk} | {kind} | {int(base[(mk,kind,"n")])} | {base[(mk,kind,"hm")]*100:.2f}% | {base[(mk,kind,"mh")]*100:.2f}% | {base[(mk,kind,"net")]*100:+.2f}pp |')
    for mk in ['glmH','dspro']:
        for k in ['hm','mh','net']:
            a=sorted(outs[(mk,'order',k)]); b=sorted(outs[(mk,'repeat',k)]) if (mk,'repeat',k) in outs else None
            # order-repeat difference distribution not stored; recompute via bootstrap would need joint; report order CI and repeat CI separately + point diff below
            print(f'  {mk} {k}: order {base[(mk,"order",k)]*100:.2f} [{a[249]*100:+.2f},{a[9749]*100:+.2f}]', end='')
            if b: print(f'; repeat {base[(mk,"repeat",k)]*100:.2f} [{b[249]*100:+.2f},{b[9749]*100:+.2f}]')
            else: print()
    # O audit
    orows=rows('o_action_rows.csv')
    print('\n### O-subtype audit from data/o_action_rows.csv')
    agg=collections.defaultdict(lambda:[0,collections.Counter()])
    for r in orows:
        key=(r['dataset'],r['model']); agg[key][0]+=1; agg[key][1][r['o_subtype']]+=1
    print('| Dataset | Model | O rows | subtypes |')
    print('|---|---|---:|---|')
    for (ds,mk),(n,c) in sorted(agg.items()): print(f'| {ds} | {mk} | {n} | '+', '.join(f'{k}={v}' for k,v in c.items())+' |')
    noh=rows('no_h1_tasks.csv')
    print(f'\n13-task no_h1 audit: {len(noh)} unique tasks; ' + ', '.join(r['datum_id'] for r in noh))
    print('No_h1 tasks unanswerable flags: '+'; '.join(f"{r['datum_id']}={r['unanswerable']}" for r in noh))

if __name__=='__main__': main()
