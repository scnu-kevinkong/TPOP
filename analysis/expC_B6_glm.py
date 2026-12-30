#!/usr/bin/env python3
import sys,argparse
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expC_B6_run as E
ap=argparse.ArgumentParser(); ap.add_argument('--lane',type=int,required=True); ap.add_argument('--lanes',type=int,default=2); ap.add_argument('--portb',type=int,default=60000); ap.add_argument('--sim',required=True); a=ap.parse_args()
js=[j for j in E.jobs() if j['mk']=='glmH']; mine=[j for i,j in enumerate(js) if i%a.lanes==a.lane]
print('jobs',[j['tag'] for j in mine],flush=True)
for idx,j in enumerate(mine):
    try: E.run_job(j,a.sim,a.portb+idx*10,W=8)
    except Exception as e: print('ERROR',j['tag'],repr(e),flush=True)
print('EXPCB6_GLM_DONE',flush=True)
