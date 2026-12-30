#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:8140/v1/models | grep -q '"id"' && break; sleep 20; done
echo "70B ready $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for arm in full mask; do
  $PY "$R/score_parallel.py" --inputs "$R/topk2_${arm}_outputs" --base-url http://127.0.0.1:8140/v1 \
    --shards 8 --out "$R/topk2_${arm}_70b_metrics.json" --tag "j70_${arm}" \
    --judge-model Llama-3.3-70B-Instruct >> "logs/judge70_${arm}.log" 2>&1
  echo "judged $arm $(date +%H:%M)"
done
$PY - <<'PY'
import json
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
def raw(f): return json.load(open(R+f))['reference_overlap_using_llm_raw']
v=raw('topk2_full_70b_metrics.json'); m=raw('topk2_mask_70b_metrics.json')
ids=sorted(set(v)&set(m))
e=sum(v[i]-m[i] for i in ids)/len(ids)
print('70B full-sample: visible-masked = %+.2f n=%d' % (e, len(ids)))
PY
