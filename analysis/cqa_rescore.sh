#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for k in k2v k2m k5v k5m; do
  $PY "$R/score_parallel.py" --inputs "$R/topk2_cqa_${k}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk2_cqa_${k}_metrics32.json" --tag "cqa32_${k}" >> "$R/logs/score_cqa32_${k}.log" 2>&1
  echo "scored $k $(date +%H:%M)"
done
$PY - <<'PY'
import json, statistics, random
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
d={k:json.load(open(R+f'topk2_cqa_{k}_metrics32.json'))['reference_overlap_using_llm_raw'] for k in ['k2v','k2m','k5v','k5m']}
ids=sorted(set.intersection(*[set(v) for v in d.values()]))
print('n',len(ids))
for k in d: print(k, round(statistics.mean(d[k][i] for i in ids),2))
e2=statistics.mean(d['k2v'][i]-d['k2m'][i] for i in ids); e5=statistics.mean(d['k5v'][i]-d['k5m'][i] for i in ids)
print('k2',round(e2,2),'k5',round(e5,2),'interaction',round(e2-e5,2))
rng=random.Random(20261213); vals=[]
for _ in range(3000):
    sel=[ids[rng.randrange(len(ids))] for _ in ids]
    vals.append(statistics.mean((d['k2v'][i]-d['k2m'][i])-(d['k5v'][i]-d['k5m'][i]) for i in sel))
vals.sort(); print('CI',round(vals[75],2),round(vals[2925],2))
PY
echo CQA32_SCORED
