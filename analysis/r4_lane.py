import json, subprocess, sys, time
lane=int(sys.argv[1]); simurl=sys.argv[2]; portb=sys.argv[3]
PY='/root/work/ICML2027/hiddenbench_env/bin/python'
lanes=json.load(open('/tmp/r4_lanes.json'))
for mk,task,tag,miss in lanes[lane]:
    t0=time.time()
    print(f'LANE{lane+1} START {tag} {mk} {task} miss={miss}', flush=True)
    subprocess.run([PY,'/root/work/ICML2027/analysis/r4_arm.py',mk,task,tag,simurl,portb,'10'], check=False)
    print(f'LANE{lane+1} FINISH {tag} elapsed={round(time.time()-t0)}s', flush=True)
print(f'LANE{lane+1}_ALL_DONE', flush=True)
