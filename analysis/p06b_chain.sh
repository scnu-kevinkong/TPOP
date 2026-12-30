#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
cd "$R"
# ---- stage 1: wait for 70B k5 driver ----
for i in $(seq 1 300); do grep -q L70K5_DONE logs/l70k5_driver.log 2>/dev/null && break; sleep 60; done
echo "70B k5 done $(date +%H:%M)"
# stop 70B
for p in $(pgrep -f "Llama-3.3-70[B]"); do pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null; done
sleep 10
for p in $(pgrep -f "Llama-3.3-70[B]"); do kill -KILL "$p" 2>/dev/null; done
echo "70B stopped $(date +%H:%M)"
# ---- stage 2: services ----
nohup ./launch_vllm_8002_tp2.sh > logs/vllm/serve_8002_q.log 2>&1 &
nohup ./launch_vllm_qwen332b.sh > logs/vllm/serve_32b_q.log 2>&1 &
nohup ./launch_vllm_qwen38b_d0.sh > logs/vllm/serve_8b_q.log 2>&1 &
ready() { for i in $(seq 1 90); do curl -s -m 3 "http://127.0.0.1:$1/v1/models" | grep -q '"id"' && return 0; sleep 20; done; return 1; }
ready 8002 && ready 8102 && ready 8101 || { echo "SERVICE FAIL"; exit 1; }
echo "services ready $(date +%H:%M)"
# ---- stage 3: 32B/8B k5 with fixed 27B simulator ----
run_arm() { local model=$1 url=$2 tag=$3; shift 3; local W=8
  : > "logs/${tag}_done.jsonl"
  for w in $(seq 0 $((W-1))); do
    nohup /root/work/ICML2027/hiddenbench_env/bin/python run_planner_tagged.py --worker "$w" --workers "$W" \
      --start 0 --end 500 --mode topk --tag "_${tag}" --port-base 9850 --base-url "$url" \
      --model-name "$model" --sim-model Qwen3.8-27B --sim-base-url http://127.0.0.1:8002/v1 "$@" \
      >> "logs/${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "${tag} DONE $(date +%H:%M)"
}
run_arm Qwen3-32B http://127.0.0.1:8102/v1 q32s_k5v
run_arm Qwen3-32B http://127.0.0.1:8102/v1 q32s_k5m --mask
run_arm Qwen3-8B  http://127.0.0.1:8101/v1 q8s_k5v
run_arm Qwen3-8B  http://127.0.0.1:8101/v1 q8s_k5m --mask
echo "GEN2_DONE $(date +%H:%M)"
# ---- stage 4: score 4 arms + 70B k5 (judge on 8002) ----
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for t in l70k5v l70k5m q32s_k5v q32s_k5m q8s_k5v q8s_k5m; do
  mode=topk; [ "${t:0:3}" = "l70" ] && mode=topk
  out="${mode}_${t}_metrics.json"
  [ -s "$out" ] && continue
  $PY score_parallel.py --inputs "$R/${mode}_${t}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/$out" --tag "sc_${t}" >> "logs/score_${t}.log" 2>&1
  echo "scored $t $(date +%H:%M)"
done
echo "ALL_K5_SCORED $(date +%H:%M)"
