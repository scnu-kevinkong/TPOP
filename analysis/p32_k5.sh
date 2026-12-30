#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
cd "$R"
ready() { for i in $(seq 1 90); do curl -s -m 3 "http://127.0.0.1:$1/v1/models" | grep -q '"id"' && return 0; sleep 20; done; return 1; }
ready 8002 && ready 8102 || { echo "SERVICE FAIL"; exit 1; }
echo "services ready $(date +%H:%M)"
run_arm() { local tag=$1; shift; local W=8
  : > "logs/${tag}_done.jsonl"
  for w in $(seq 0 $((W-1))); do
    nohup /root/work/ICML2027/hiddenbench_env/bin/python run_planner_tagged.py --worker "$w" --workers "$W" \
      --start 0 --end 500 --mode topk --tag "_${tag}" --port-base 9880 --base-url http://127.0.0.1:8102/v1 \
      --model-name Qwen3-32B --sim-model Qwen3.8-27B --sim-base-url http://127.0.0.1:8002/v1 "$@" \
      >> "logs/${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "${tag} DONE $(date +%H:%M)"
}
run_arm q32s_k5v
run_arm q32s_k5m --mask
echo "Q32_K5_GEN_DONE $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for t in q32s_k5v q32s_k5m; do
  [ -s "topk_${t}_metrics.json" ] && continue
  $PY score_parallel.py --inputs "$R/topk_${t}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk_${t}_metrics.json" --tag "s2_${t}" >> "logs/score_${t}.log" 2>&1
  echo "scored $t $(date +%H:%M)"
done
echo Q32_K5_SCORED
