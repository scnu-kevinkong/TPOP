#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 60); do grep -q CQA_ARMS_DONE "$R/logs/cqa_arms.log" 2>/dev/null && break; sleep 60; done
echo "arms done $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for k in k2v k2m k5v k5m; do
  [ -s "$R/topk2_cqa_${k}_metrics.json" ] && continue
  $PY "$R/score_parallel.py" --inputs "$R/topk2_cqa_${k}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk2_cqa_${k}_metrics.json" --tag "cqa_${k}" >> "$R/logs/score_cqa_${k}.log" 2>&1
  echo "scored $k $(date +%H:%M)"
done
$PY - <<'PY'
import json, statistics
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
m={}
for k in ['k2v','k2m','k5v','k5m']:
    d=json.load(open(R+f'topk2_cqa_{k}_metrics.json'))['reference_overlap_using_llm_raw']
    m[k]=statistics.mean(d.values()); print(k, len(d), round(m[k],2))
print('k2 effect', round(m['k2v']-m['k2m'],2), 'k5 effect', round(m['k5v']-m['k5m'],2),
      'interaction', round((m['k2v']-m['k2m'])-(m['k5v']-m['k5m']),2))
PY
echo CQA_SCORED
