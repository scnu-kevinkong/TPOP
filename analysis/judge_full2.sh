#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ready() { for i in $(seq 1 90); do
  out=$(curl -s -m 5 http://127.0.0.1:8140/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"Llama-3.3-70B-Instruct","messages":[{"role":"user","content":"Say OK"}],"max_tokens":3}' 2>/dev/null)
  echo "$out" | grep -q '"content"' && return 0; sleep 20; done; return 1; }
ready || { echo "70B NOT READY"; exit 1; }
echo "70B ready $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for arm in full mask; do
  $PY "$R/score_parallel.py" --inputs "$R/topk2_${arm}_outputs" --base-url http://127.0.0.1:8140/v1 \
    --shards 8 --out "$R/topk2_${arm}_70b_metrics.json" --tag "k70_${arm}" \
    --judge-model Llama-3.3-70B-Instruct >> "logs/judge70b_${arm}.log" 2>&1
  echo "judged $arm $(date +%H:%M)"
done
$PY - <<'PY'
import json
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
def raw(f): return json.load(open(R+f))['reference_overlap_using_llm_raw']
v=raw('topk2_full_70b_metrics.json'); m=raw('topk2_mask_70b_metrics.json')
ids=sorted(set(v)&set(m))
e=sum(v[i]-m[i] for i in ids)/len(ids)
print('70B full-sample contrast: %+.2f n=%d' % (e, len(ids)))
print('70B means: visible %.1f masked %.1f' % (sum(v[i] for i in ids)/len(ids), sum(m[i] for i in ids)/len(ids)))
PY
