#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 180); do
  grep -q CASCADE_DONE "$R/logs/cascade_launch.log" 2>/dev/null && break
  sleep 60
done
echo "cascade generation done"
cd "$R"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
$PY score_parallel.py --inputs "$R/topk2_casc_outputs" --base-url http://127.0.0.1:8002/v1 \
  --shards 4 --out "$R/topk2_casc_metrics.json" --tag casc > logs/score_casc.log 2>&1
$PY - <<'PY'
import json
d=json.load(open('/root/work/ICML2027/peoplejoin/runs/reactive_official/topk2_casc_metrics.json'))
m=d['reference_overlap_using_llm']; te=d['task_efficiency']
print('cascade match', round(m['reference_overlap_using_llm'],2), 'n', m['reference_overlap_using_llm_count'],
      'msgs', round(te['task_efficiency_messages_all'],2), 'contacts', round(te['task_efficiency_people_contacted'],2))
PY
