#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 60); do grep -q CQA_HELD_DONE "$R/logs/cqa_held.log" 2>/dev/null && break; sleep 60; done
echo "held arms done $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for k in hv hm; do
  $PY "$R/score_parallel.py" --inputs "$R/topk2_cqa_${k}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk2_cqa_${k}_metrics.json" --tag "held_${k}" >> "$R/logs/score_held_${k}.log" 2>&1
  echo "scored $k $(date +%H:%M)"
done
$PY - <<'PY'
import json, statistics, random
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
v=json.load(open(R+'topk2_cqa_hv_metrics.json'))['reference_overlap_using_llm_raw']
m=json.load(open(R+'topk2_cqa_hm_metrics.json'))['reference_overlap_using_llm_raw']
ids=sorted(set(v)&set(m))
e=statistics.mean(v[i]-m[i] for i in ids)
rng=random.Random(20261213); vals=[]
for _ in range(3000):
    sel=[ids[rng.randrange(len(ids))] for _ in ids]
    vals.append(statistics.mean(v[i]-m[i] for i in sel))
vals.sort()
print('n',len(ids),'visible %.2f masked %.2f effect %.2f [%.2f, %.2f]' % (
    statistics.mean(v[i] for i in ids), statistics.mean(m[i] for i in ids), e, vals[75], vals[2925]))
PY
echo CQA_HELD_SCORED
