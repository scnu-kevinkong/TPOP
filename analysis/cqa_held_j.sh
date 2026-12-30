#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 90); do grep -q CQA_HELDOUT_DONE "$R/logs/cqa_held_out.log" 2>/dev/null && break; sleep 60; done
echo "heldout arms done $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for k in h5in_v h5in_m h5out_v h5out_m; do
  [ -s "$R/topk2_cqa_${k}_metrics.json" ] && continue
  $PY "$R/score_parallel.py" --inputs "$R/topk2_cqa_${k}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk2_cqa_${k}_metrics.json" --tag "hj_${k}" >> "$R/logs/score_hj_${k}.log" 2>&1
  echo "scored $k $(date +%H:%M)"
done
$PY - <<'PY'
import json, statistics, random
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
f={'A':'topk2_cqa_hv_metrics.json','B':'topk2_cqa_hm_metrics.json',
   'E':'topk2_cqa_h5in_v_metrics.json','F':'topk2_cqa_h5in_m_metrics.json',
   'C':'topk2_cqa_h5out_v_metrics.json','D':'topk2_cqa_h5out_m_metrics.json'}
d={k:json.load(open(R+v))['reference_overlap_using_llm_raw'] for k,v in f.items()}
ids=sorted(set.intersection(*[set(x) for x in d.values()]))
for k in 'ABCDEF': print(k, round(statistics.mean(d[k][i] for i in ids),2))
D2=statistics.mean(d['A'][i]-d['B'][i] for i in ids)
D5o=statistics.mean(d['C'][i]-d['D'][i] for i in ids)
D5i=statistics.mean(d['E'][i]-d['F'][i] for i in ids)
print('n',len(ids),'D2 %.2f D5out %.2f D5in %.2f J %.2f'%(D2,D5o,D5i,D5o-D5i))
rng=random.Random(20261214); vals=[]
for _ in range(3000):
    sel=[ids[rng.randrange(len(ids))] for _ in ids]
    vals.append(statistics.mean((d['C'][i]-d['D'][i])-(d['E'][i]-d['F'][i]) for i in sel))
vals.sort(); print('J 95% CI', round(vals[75],2), round(vals[2925],2))
PY
echo HELD_J_SCORED
