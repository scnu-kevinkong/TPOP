#!/usr/bin/env python3
import sys,argparse
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expD_run as D
ap=argparse.ArgumentParser(); ap.add_argument('--sim',required=True); ap.add_argument('--portb',type=int,default=58000); a=ap.parse_args()
want=['expD_q27_none_b6','expD_q27_wrong_b2','expD_glmH_none_b6','expD_glmH_wrong_b2']
js=[j for j in D.jobs() if j['tag'] in want]
print('rerun jobs',[j['tag'] for j in js],flush=True)
for idx,j in enumerate(js):
    try: D.run_job(j,a.sim,a.portb+idx*10)
    except Exception as e: print('ERROR',j['tag'],repr(e),flush=True)
print('EXPD_RERUN_DONE',flush=True)
