#!/usr/bin/env python3
"""Recompute Table 2/order metrics, raw/repeat diffs, drift lower bounds, direct F<->N excess,
and the valid-87-task subset from the released CSVs.

Outputs (all from data/*.csv; 10,000 organization-cluster bootstrap draws, seed 20261223):
  - original 57 tasks (b_p0_choices_57.csv)
  - new 100 organizations tasks (sr_choices_100.csv + sr_choices_100_qwen38.csv)
  - interleaved original-template BINT 57 tasks (bint_choices_57.csv)
  - symmetric-template LSA-SR 57 tasks (lsasr_choices_57.csv)
  - raw-swap difference, same-order repeat difference, and drift lower bound L = DeltaExcess - R_GLM/2
  - direct F<->N (speaker<->directory) excess and model difference
  - valid-87-task new-organization subset (excluding no_h1_tasks.csv)
"""
import argparse, csv, collections, statistics, random
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]/'data'
MODEL_ORDER=['Qwen3.8-27B','GLM-5.4 high','DeepSeek v4-pro','Qwen4-max']

def read_csv(path):
    return list(csv.DictReader(open(path)))

def read_orig(d):
    rows=read_csv(d/'b_p0_choices_57.csv')
    mp={'q27':('Qwen3.8-27B','1'),'q27rep':('Qwen3.8-27B','2'),'glmH':('GLM-5.4 high','1'),'glmHrep':('GLM-5.4 high','2'),
        'dspro':('DeepSeek v4-pro','1'),'dsprorep':('DeepSeek v4-pro','2'),'qw':('Qwen4-max','1'),'qwrep':('Qwen4-max','2')}
    ch=collections.defaultdict(lambda: collections.defaultdict(dict)); ten={}
    for r in rows:
        m,run=mp[r['model_run']]; did=r['datum_id']; ten[did]=r['tenant_id']
        ch[m][(run,r['condition'],r['order'],'',did)]=r['choice']
    return ch,ten,['SD','DS'],['']

def read_sr(d, suffix=None):
    ch=collections.defaultdict(lambda: collections.defaultdict(dict)); ten={}
    files=[d/'sr_choices_100.csv', d/'sr_choices_100_qwen38.csv']
    mp={'glmH':'GLM-5.4 high','dspro':'DeepSeek v4-pro','qw':'Qwen4-max','q27':'Qwen3.8-27B'}
    for f in files:
        for r in read_csv(f):
            m=mp[r['model']]; did=r['datum_id']; ten[did]=r['tenant_id']
            ch[m][(str(r['run']),r['condition'],r['order'],'',did)]=r['choice']
    return ch,ten,['SD','DS'],['']

def read_bint(d):
    ch=collections.defaultdict(lambda: collections.defaultdict(dict)); ten={}
    mp={'glmH':'GLM-5.4 high','dspro':'DeepSeek v4-pro'}
    for r in read_csv(d/'bint_choices_57.csv'):
        m=mp[r['model']]; did=r['datum_id']; ten[did]=r['tenant_id']
        ch[m][(str(r['run']),r['condition'],r['order'],'',did)]=r['choice']
    return ch,ten,['SD','DS'],['']

def read_lsasr(d):
    ch=collections.defaultdict(lambda: collections.defaultdict(dict)); ten={}
    mp={'glmH':'GLM-5.4 high','dspro':'DeepSeek v4-pro'}
    for r in read_csv(d/'lsasr_choices_57.csv'):
        m=mp[r['model']]; did=r['datum_id']; ten[did]=r['tenant_id']
        c={'speaker':'F','directory':'N','STOP':'O'}.get(r['choice'],'O')
        ch[m][(str(r['run']),r['score'],r['order'],r['identity'],did)]=c
    return ch,ten,['SD','DS'],['D','S']

def per_task(ch,ten,scores,idents,direct=False):
    tasks=sorted(ten); out={}
    # identities default ['']
    idents=[x for x in idents if x is not None] or ['']
    for m in ch:
        sw={}; rp={}
        for d in tasks:
            cvals=[]; rvals=[]
            for sc in scores:
                for ident in idents:
                    v=[ch[m][('1',sc,'FN',ident,d)],ch[m][('1',sc,'NF',ident,d)],ch[m][('2',sc,'FN',ident,d)],ch[m][('2',sc,'NF',ident,d)]]
                    pairs=[(v[0],v[1]),(v[2],v[3]),(v[0],v[3]),(v[2],v[1])]
                    if direct:
                        cvals += [1 if {a,b}=={'F','N'} else 0 for a,b in pairs]
                        rvals += [1 if {ch[m][('1',sc,o,ident,d)],ch[m][('2',sc,o,ident,d)]}=={'F','N'} else 0 for o in ['FN','NF']]
                    else:
                        cvals += [1 if a!=b else 0 for a,b in pairs]
                        rvals += [1 if ch[m][('1',sc,o,ident,d)]!=ch[m][('2',sc,o,ident,d)] else 0 for o in ['FN','NF']]
            sw[d]=statistics.mean(cvals); rp[d]=statistics.mean(rvals)
        out[m]=(sw,rp)
    return tasks,out

def boot_sample(ch,ten,scores,idents,reps=10000,seed=20261223,joint=True,direct=False):
    tasks,per=per_task(ch,ten,scores,idents,direct=direct)
    cl=collections.defaultdict(list)
    for d in tasks: cl[ten[d]].append(d)
    keys=sorted(cl); rng=random.Random(seed)
    outs=collections.defaultdict(list)
    for _ in range(reps):
        sel=[]
        for k in keys: sel.extend(cl[rng.choice(keys)])
        for m,(sw,rp) in per.items():
            s=statistics.mean(sw[d] for d in sel); r=statistics.mean(rp[d] for d in sel)
            outs[(m,'swap')].append(s); outs[(m,'repeat')].append(r); outs[(m,'excess')].append(s-r)
        if 'GLM-5.4 high' in per and 'DeepSeek v4-pro' in per:
            g=per['GLM-5.4 high']; s=per['DeepSeek v4-pro']
            outs[('delta','swap')].append(statistics.mean(s[0][d] for d in sel)-statistics.mean(g[0][d] for d in sel))
            outs[('delta','repeat')].append(statistics.mean(s[1][d]-g[1][d] for d in sel))
            outs[('delta','excess')].append((statistics.mean(s[0][d]-s[1][d] for d in sel))-(statistics.mean(g[0][d]-g[1][d] for d in sel)))
            outs[('delta','L')].append(outs[('delta','excess')][-1]-statistics.mean(g[1][d] for d in sel)/2)
    base={}
    for m,(sw,rp) in per.items():
        base[(m,'swap')]=statistics.mean(sw.values()); base[(m,'repeat')]=statistics.mean(rp.values()); base[(m,'excess')]=base[(m,'swap')]-base[(m,'repeat')]
    if 'GLM-5.4 high' in per:
        g=per['GLM-5.4 high']; s=per['DeepSeek v4-pro']
        base[('delta','swap')]=base[('DeepSeek v4-pro','swap')]-base[('GLM-5.4 high','swap')]
        base[('delta','repeat')]=base[('DeepSeek v4-pro','repeat')]-base[('GLM-5.4 high','repeat')]
        base[('delta','excess')]=base[('DeepSeek v4-pro','excess')]-base[('GLM-5.4 high','excess')]
        base[('delta','L')]=base[('delta','excess')]-base[('GLM-5.4 high','repeat')]/2
    def ci(vals,lo=.025,hi=.975):
        a=sorted(vals); return a[int(lo*len(a))],a[int(hi*len(a))]
    return base,outs,ci,tasks,per

def emit_table(base,outs,ci,title,models=MODEL_ORDER):
    print('\n### '+title)
    print('| Model | Swap | Repeat | Excess | 95% CI Excess |')
    print('|---|---:|---:|---:|---:|')
    for m in models:
        if (m,'swap') not in base: continue
        lo,hi=ci(outs[(m,'excess')])
        print(f'| {m} | {base[(m,"swap")]*100:.2f} | {base[(m,"repeat")]*100:.2f} | {base[(m,"excess")]*100:.2f} | [{lo*100:.2f},{hi*100:.2f}] |')
    if ('delta','excess') in base:
        for k in ['swap','repeat','excess','L']:
            lo,hi=ci(outs[('delta',k)])
            print(f'- DeepSeek-GLM {k}: **{base[("delta",k)]*100:+.2f} pp** [{lo*100:+.2f},{hi*100:+.2f}]')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-dir',default=str(SRC)); ap.add_argument('--reps',type=int,default=10000); ap.add_argument('--seed',type=int,default=20261223)
    a=ap.parse_args(); d=Path(a.data_dir); R=a.reps; S=a.seed
    print('## Recomputed Table 2 / order / drift / direct-swap / valid-87 metrics (10,000 org-cluster bootstrap, seed 20261223)')
    # 1 original + new
    for label,loader in [('Original 57 tasks / 19 tenants',read_orig),('New organizations 100 tasks / 12 tenants',read_sr)]:
        ch,ten,scores,idents=loader(d)
        base,outs,ci,tasks,per=boot_sample(ch,ten,scores,idents,R,S)
        emit_table(base,outs,ci,label)
        if ('delta','L') in base:
            lo5,hi95=ci(outs[('delta','L')],.05,.95); lo,hi=ci(outs[('delta','L')])
            print(f'  - Drift lower bound L=DeltaExcess-R_GLM/2 point {base[("delta","L")]*100:.2f}pp; one-sided 95% lower {lo5*100:.2f}pp; two-sided 95% [{lo*100:.2f},{hi*100:.2f}]')
    # 2 BINT + LSA-SR
    for label,loader in [('BINT interleaved original-template 57 tasks',read_bint),('LSA-SR symmetric template 57 tasks',read_lsasr)]:
        ch,ten,scores,idents=loader(d)
        base,outs,ci,tasks,per=boot_sample(ch,ten,scores,idents,R,S)
        emit_table(base,outs,ci,label,models=['GLM-5.4 high','DeepSeek v4-pro'])
    # 3 direct swap
    print('\n### Direct F<->N (speaker<->directory) excess')
    for label,loader,scores,idents in [('LSA-SR symmetric (DS only)',read_lsasr,['DS'],['D','S']),('New organizations 100 tasks (all)',read_sr,['SD','DS'],['']),('New organizations 100 tasks (DS only)',read_sr,['DS'],[''])]:
        ch,ten,_,_=loader(d)
        base,outs,ci,tasks,per=boot_sample(ch,ten,scores,idents,R,S,direct=True)
        if ('delta','excess') in base:
            lo,hi=ci(outs[('delta','excess')])
            print(f'- {label}: GLM directExcess {base[("GLM-5.4 high","excess")]*100:.2f}; DeepSeek {base[("DeepSeek v4-pro","excess")]*100:.2f}; delta **{base[("delta","excess")]*100:+.2f}pp** [{lo*100:+.2f},{hi*100:+.2f}]')
    # 4 valid 87 subset
    ch,ten,scores,idents=read_sr(d)
    noh1={r['datum_id'] for r in read_csv(d/'no_h1_tasks.csv')}
    ten={k:v for k,v in ten.items() if k not in noh1}
    ch={m:{k:v for k,v in kv.items() if k[4] not in noh1} for m,kv in ch.items()}
    base,outs,ci,tasks,per=boot_sample(ch,ten,scores,idents,R,S)
    emit_table(base,outs,ci,f'New organizations valid subset (87 tasks; excluded {len(noh1)} no_h1_reply tasks)')
    print('\nNotes: Swap=expanded cross-order disagreement; Repeat=same-order repeat disagreement; Excess=Swap-Repeat. O is retained in primary denominators; valid-87 excludes the 13 no_h1_reply tasks.')

if __name__=='__main__': main()
