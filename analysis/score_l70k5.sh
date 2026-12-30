#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ok() { local out; out=$(curl -s -m 5 http://127.0.0.1:8002/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Say OK"}],"max_tokens":3}' 2>/dev/null)
  echo "$out" | grep -q '"content"'; }
for i in $(seq 1 60); do ok && break; sleep 20; done
ok || { echo "JUDGE NOT READY"; exit 1; }
echo "judge ready $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for t in l70k5v l70k5m; do
  [ -s "$R/topk_${t}_metrics.json" ] && continue
  $PY "$R/score_parallel.py" --inputs "$R/topk_${t}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk_${t}_metrics.json" --tag "s_${t}" >> "$R/logs/score_${t}.log" 2>&1
  echo "scored $t $(date +%H:%M)"
done
$PY - <<'PY'
import json
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
def raw(f): return json.load(open(R+f))['reference_overlap_using_llm_raw']
try:
    a=json.load(open(R+'topk_l70k5v_metrics.json'))['reference_overlap_using_llm']
    b=json.load(open(R+'topk_l70k5m_metrics.json'))['reference_overlap_using_llm']
    print('70B k5: visible %.2f masked %.2f effect %+.2f' % (a['reference_overlap_using_llm'], b['reference_overlap_using_llm'], a['reference_overlap_using_llm']-b['reference_overlap_using_llm']))
except Exception as e:
    print('metrics missing', e)
PY
