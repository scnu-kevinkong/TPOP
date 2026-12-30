#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 60); do grep -q CQA_SIX_DONE "$R/logs/cqa_six.log" 2>/dev/null && break; sleep 60; done
echo "six arms done $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for k in k5in_v k5in_m; do
  $PY "$R/score_parallel.py" --inputs "$R/topk2_cqa_${k}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk2_cqa_${k}_metrics.json" --tag "cqa6_${k}" >> "$R/logs/score_cqa6_${k}.log" 2>&1
  echo "scored $k $(date +%H:%M)"
done
$PY - <<'PY'
import json, statistics, random
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
files={'A':'topk2_cqa_k2v_metrics32.json','B':'topk2_cqa_k2m_metrics32.json',
       'C':'topk2_cqa_k5v_metrics32.json','D':'topk2_cqa_k5m_metrics32.json',
       'E':'topk2_cqa_k5in_v_metrics.json','F':'topk2_cqa_k5in_m_metrics.json'}
d={k:json.load(open(R+f))['reference_overlap_using_llm_raw'] for k,f in files.items()}
ids=sorted(set.intersection(*[set(v) for v in d.values()]))
print('n',len(ids))
for k in 'ABCDEF': print(k, round(statistics.mean(d[k][i] for i in ids),2))
D2=statistics.mean(d['A'][i]-d['B'][i] for i in ids)
D5o=statistics.mean(d['C'][i]-d['D'][i] for i in ids)
D5i=statistics.mean(d['E'][i]-d['F'][i] for i in ids)
print('D2 %.2f  D5out %.2f  D5in %.2f  J %.2f' % (D2,D5o,D5i,D5o-D5i))
rng=random.Random(20261213); vals=[]
for _ in range(3000):
    sel=[ids[rng.randrange(len(ids))] for _ in ids]
    vals.append(statistics.mean((d['C'][i]-d['D'][i])-(d['E'][i]-d['F'][i]) for i in sel))
vals.sort(); print('J 95% CI', round(vals[75],2), round(vals[2925],2))
PY
echo CQA6_SCORED
