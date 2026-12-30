#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
cd "$R"
ready() { for i in $(seq 1 90); do curl -s -m 3 "http://127.0.0.1:$1/v1/models" | grep -q '"id"' && return 0; sleep 20; done; return 1; }
ready 8002 || { echo "SIM NOT READY"; exit 1; }
echo "sim ready $(date +%H:%M)"
run_arm() { local model=$1 url=$2 tag=$3; shift 3; local W=8
  : > "logs/${tag}_done.jsonl"
  for w in $(seq 0 $((W-1))); do
    nohup /root/work/ICML2027/hiddenbench_env/bin/python run_planner_tagged.py --worker "$w" --workers "$W" \
      --start 0 --end 500 --mode topk --tag "_${tag}" --port-base 9870 --base-url "$url" \
      --model-name "$model" --sim-model Qwen3.8-27B --sim-base-url http://127.0.0.1:8002/v1 "$@" \
      >> "logs/${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "${tag} DONE $(date +%H:%M)"
}
run_arm Qwen3-32B http://127.0.0.1:8102/v1 q32s_k5v
run_arm Qwen3-32B http://127.0.0.1:8102/v1 q32s_k5m --mask
echo "32B_K5_DONE $(date +%H:%M)"
# try to bring the 8B back on device 0
nohup ./launch_vllm_qwen38b_d0.sh > logs/vllm/serve_8b_r.log 2>&1 &
if ready 8101; then
  echo "8B ready $(date +%H:%M)"
  run_arm Qwen3-8B http://127.0.0.1:8101/v1 q8s_k5v
  run_arm Qwen3-8B http://127.0.0.1:8101/v1 q8s_k5m --mask
else
  echo "8B FAILED TO START"
fi
echo "GEN_DONE $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for t in l70k5v l70k5m q32s_k5v q32s_k5m q8s_k5v q8s_k5m; do
  out="topk_${t}_metrics.json"
  [ -s "$out" ] && continue
  [ -d "topk_${t}_outputs" ] || continue
  $PY score_parallel.py --inputs "$R/topk_${t}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/$out" --tag "sd_${t}" >> "logs/score_${t}.log" 2>&1
  echo "scored $t $(date +%H:%M)"
done
echo "K5_ALL_SCORED $(date +%H:%M)"
