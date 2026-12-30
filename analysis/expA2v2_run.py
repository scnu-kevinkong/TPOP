import sys,argparse
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expA2_run as E
def jobs():
    return [dict(tag=f'expA2_{mk}_{rel}_A4v2_free_b2',mk=mk,rel=rel,cond='A4v2') for mk in ['q27','glmH'] for rel in ['H','L']]
ap=argparse.ArgumentParser(); ap.add_argument('--lane',type=int,required=True); ap.add_argument('--lanes',type=int,default=2)
ap.add_argument('--portb',type=int,default=25000); ap.add_argument('--sim',required=True); a=ap.parse_args()
mine=[j for i,j in enumerate(jobs()) if i%a.lanes==a.lane]
print('lane jobs',[j['tag'] for j in mine],flush=True)
for idx,j in enumerate(mine):
    try: E.run_job(j,a.sim,a.portb+idx*10)
    except Exception as e: print('ERROR',j['tag'],repr(e),flush=True)
print('DONE',flush=True)
