#!/usr/bin/env python3
import sys
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expP0e_run as P, expC_B6_run as C
sim='http://127.0.0.1:8003/v1'
pjobs=[j for j in P.jobs() if j['mk']=='glmH' and j['pt']=='p050']
for i,j in enumerate(pjobs):
    print('P0E REPAIR',j['tag'],flush=True)
    P.run_job(j,sim,63000+i*10,W=4)
    print('DONE',j['tag'],flush=True)
cjobs=[j for j in C.jobs() if j['mk']=='glmH' and j['world']=='C2' and j['pol']=='follow']
for j in cjobs:
    print('CB6 REPAIR',j['tag'],flush=True)
    C.run_job(j,sim,64000,W=6)
    print('DONE',j['tag'],flush=True)
print('REPAIR_ALL_DONE',flush=True)
