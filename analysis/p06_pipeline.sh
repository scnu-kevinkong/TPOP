#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ready() { local p=$1; for i in $(seq 1 60); do curl -s -m 2 "http://127.0.0.1:$p/v1/models" | grep -q '"id"' && return 0; sleep 20; done; return 1; }
echo "waiting services $(date +%H:%M)"
ready 8002 && ready 8102 && ready 8101 || { echo "SERVICE FAIL"; exit 1; }
echo "services ready $(date +%H:%M)"
cd "$R" && ./run_sim2.sh
echo "generation done $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for t in q32s_k2v q32s_k2m q8s_k2v q8s_k2m; do
  [ -s "topk2_${t}_metrics.json" ] && continue
  $PY score_parallel.py --inputs "$R/topk2_${t}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk2_${t}_metrics.json" --tag "sc_${t}" >> "logs/score_${t}.log" 2>&1
  echo "scored $t $(date +%H:%M)"
done
echo SIM2_SCORED
