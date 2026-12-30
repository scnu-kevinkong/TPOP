#!/usr/bin/env python3
import sys
sys.path.insert(0,'/root/work/ICML2027/analysis')
import expD_qw_run as D
want=['expD_qw_correct_b2','expD_qw_wrong_b6']
js=[j for j in D.jobs() if j['tag'] in want]
for i,j in enumerate(js):
    print('run',j['tag'],flush=True)
    D.run_job(j,'http://127.0.0.1:8003/v1',60000+i*10,W=8)
print('QW_MISSING_DONE',flush=True)
