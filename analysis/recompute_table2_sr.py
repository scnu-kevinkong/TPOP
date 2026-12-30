#!/usr/bin/env python3
"""Recompute Table 2 (Swap-and-Repeat) and C003 raw-swap-difference CIs from CSV files.

Inputs (relative to repository root or --data-dir):
  data/b_p0_choices_57.csv            1,824 rows = 8 model-run groups x 228 (original 57 tasks, 19 tenants)
  data/sr_choices_100.csv             2,400 rows = 3 hosted API models x 2 runs x 4 conditions x 100 (new 100 tasks, 12 tenants)
  data/sr_choices_100_qwen38.csv        800 rows = local Qwen3.8-27B x 2 runs x 4 conditions x 100 (new 100 tasks, 12 tenants)

Paper conventions: Swap = expanded cross-order disagreement averaged over all 4 cross-run/order pairs and the two reliability
conditions; Repeat = same-order repeat disagreement averaged over both orders and conditions; Excess = Swap - Repeat (pp).
Bootstrap: 10,000 tenant-cluster resamples, seed 20261223, joint resampling of all models in each sample.
"""
import argparse, csv, collections, statistics, random
from pathlib import Path

MODEL_MAP_ORIG = {
    'q27':'Qwen3.8-27B','q27rep':'Qwen3.8-27B',
    'glmH':'GLM-5.4 high','glmHrep':'GLM-5.4 high',
    'dspro':'DeepSeek v4-pro','dsprorep':'DeepSeek v4-pro',
    'qw':'Qwen4-max','qwrep':'Qwen4-max',
}
MODEL_MAP_SR = {'glmH':'GLM-5.4 high','dspro':'DeepSeek v4-pro','qw':'Qwen4-max','q27':'Qwen3.8-27B'}
MODEL_ORDER = ['Qwen3.8-27B','GLM-5.4 high','DeepSeek v4-pro','Qwen4-max']

def read_orig(path):
    rows=list(csv.DictReader(open(path)))
    D=collections.defaultdict(lambda: collections.defaultdict(dict)); ten={}
    for r in rows:
        m=MODEL_MAP_ORIG[r['model_run']]; run='1' if not r['model_run'].endswith('rep') else '2'
        did=r['datum_id']; ten[did]=r['tenant_id']
        D[m][run][(r['condition'],r['order'],did)]=r['choice']
    return D,ten

def read_sr(paths):
    D=collections.defaultdict(lambda: collections.defaultdict(dict)); ten={}
    for path in paths:
        for r in csv.DictReader(open(path)):
            m=MODEL_MAP_SR[r['model']]; run=str(r['run']); did=r['datum_id']; ten[did]=r['tenant_id']
            D[m][run][(r['condition'],r['order'],did)]=r['choice']
    return D,ten

def indicators(D,ten):
    tasks=sorted(ten); per={}
    for m in D:
        sw={}; rp={}
        for d in tasks:
            vals=[]
            for c in ['SD','DS']:
                v=[D[m]['1'][(c,'FN',d)],D[m]['1'][(c,'NF',d)],D[m]['2'][(c,'FN',d)],D[m]['2'][(c,'NF',d)]]
                vals += [v[0]!=v[1],v[2]!=v[3],v[0]!=v[3],v[2]!=v[1]]
            sw[d]=statistics.mean(vals)
            rp[d]=statistics.mean([D[m]['1'][(c,o,d)]!=D[m]['2'][(c,o,d)] for c in ['SD','DS'] for o in ['FN','NF']])
        per[m]=(sw,rp)
    return tasks,per

def summarize(D,ten,reps=10000,seed=20261223):
    tasks,per=indicators(D,ten)
    clusters=collections.defaultdict(list)
    for d in tasks: clusters[ten[d]].append(d)
    keys=sorted(clusters); rng=random.Random(seed)
    outs=collections.defaultdict(list)
    for _ in range(reps):
        sel=[]
        for k in keys: sel.extend(clusters[rng.choice(keys)])
        for m,(sw,rp) in per.items():
            s=statistics.mean(sw[d] for d in sel); r=statistics.mean(rp[d] for d in sel)
            outs[(m,'swap')].append(s); outs[(m,'rep')].append(r); outs[(m,'ex')].append(s-r)
        if 'DeepSeek v4-pro' in per and 'GLM-5.4 high' in per:
            outs['rawdiff'].append(statistics.mean(per['DeepSeek v4-pro'][0][d] for d in sel)-statistics.mean(per['GLM-5.4 high'][0][d] for d in sel))
    rows=[]
    for m in MODEL_ORDER:
        if m not in per: continue
        sw,rp=per[m]
        ex={d:sw[d]-rp[d] for d in tasks}
        a=sorted(outs[(m,'ex')]); ci=(a[int(.025*reps)],a[int(.975*reps)])
        ci_sw=sorted(outs[(m,'swap')]); ci_rp=sorted(outs[(m,'rep')])
        rows.append({'model':m,'n_tasks':len(tasks),'n_tenants':len(keys),
                     'swap':statistics.mean(sw.values())*100,'repeat':statistics.mean(rp.values())*100,
                     'excess':statistics.mean(ex.values())*100,
                     'ci_low':ci[0]*100,'ci_high':ci[1]*100})
    rawdiff=None
    if 'rawdiff' in outs:
        a=sorted(outs['rawdiff'])
        base=(statistics.mean(per['DeepSeek v4-pro'][0].values())-statistics.mean(per['GLM-5.4 high'][0].values()))*100
        rawdiff={'diff_pp':base,'ci_low':a[int(.025*reps)]*100,'ci_high':a[int(.975*reps)]*100}
    return rows,rawdiff

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',default=str(Path(__file__).resolve().parents[1]/'data'))
    ap.add_argument('--reps',type=int,default=10000); ap.add_argument('--seed',type=int,default=20261223)
    args=ap.parse_args(); d=Path(args.data_dir)
    origD,origT=read_orig(d/'b_p0_choices_57.csv')
    srD,srT=read_sr([d/'sr_choices_100.csv',d/'sr_choices_100_qwen38.csv'])
    print('## Table 2 recomputation (Swap, Repeat, Excess; %)')
    for label,(D,T) in [('Original sample (57 tasks, 19 tenants)',(origD,origT)),('New organizations (100 tasks, 12 tenants)',(srD,srT))]:
        rows,raw=summarize(D,T,args.reps,args.seed)
        print('\n###',label)
        print('| Agent | Swap | Repeat | Excess | 95% CI Excess |')
        print('|---|---:|---:|---:|---:|')
        for r in rows:
            print(f"| {r['model']} | {r['swap']:.2f} | {r['repeat']:.2f} | {r['excess']:.2f} | [{r['ci_low']:.2f},{r['ci_high']:.2f}] |")
        if raw:
            print(f"\nRaw Swap difference (DeepSeek - GLM): **{raw['diff_pp']:.2f} pp** [{raw['ci_low']:.2f},{raw['ci_high']:.2f}] (95% cluster-bootstrap CI)")
    print('\nNotes: Swap is expanded cross-order disagreement over all 4 cross-run/order pairs; Repeat is same-order repeat disagreement; Excess=Swap-Repeat. Qwen3.8-27B is in data/sr_choices_100_qwen38.csv; the 3 hosted API models are in data/sr_choices_100.csv.')

if __name__=='__main__': main()
