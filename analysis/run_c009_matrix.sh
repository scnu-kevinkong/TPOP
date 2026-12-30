#!/usr/bin/env bash
set -uo pipefail
source /root/work/ICML2027/analysis/api_keys.env
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
W=6
run_arm() { # mk cond tag simurl portb
  local mk="$1" cond="$2" tag="$3" simurl="$4" portb="$5"
  local base mname
  case "$mk" in
    q27) base="http://127.0.0.1:8002/v1"; mname="Qwen3.8-27B"
         unset PLANNER_API_KEY PEOPLEJOIN_NO_EXTRA_BODY PEOPLEJOIN_DISABLE_THINKING PEOPLEJOIN_FORCE_TEMPERATURE PEOPLEJOIN_REASONING_EFFORT;;
    ds)  base="$DEEPSEEK_BASE_URL"; mname="deepseek-flash"; export PLANNER_API_KEY="$DEEPSEEK_API_KEY"
         export PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1; unset PEOPLEJOIN_FORCE_TEMPERATURE PEOPLEJOIN_REASONING_EFFORT;;
    qw)  base="$QWEN_BASE_URL"; mname="qwen4-max"; export PLANNER_API_KEY="$QWEN_API_KEY"
         export PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1; unset PEOPLEJOIN_FORCE_TEMPERATURE PEOPLEJOIN_REASONING_EFFORT;;
    km)  base="https://api.moonshot.cn/v1"; mname="kimi-k3.1-pro"; export PLANNER_API_KEY="$KIMI_API_KEY"
         export PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1 PEOPLEJOIN_FORCE_TEMPERATURE=0.6; unset PEOPLEJOIN_REASONING_EFFORT;;
    glmH) base="$GLM_BASE_URL"; mname="glm-5.4"; export PLANNER_API_KEY="$GLM_API_KEY"
         export PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_REASONING_EFFORT=high; unset PEOPLEJOIN_DISABLE_THINKING PEOPLEJOIN_FORCE_TEMPERATURE;;
  esac
  export PEOPLEJOIN_FREE_NEUTRAL=1
  if [ "$mk" = "glmH" ]; then export PEOPLEJOIN_FREE_MAXTOKENS=400; else export PEOPLEJOIN_FREE_MAXTOKENS=64; fi
  : > "logs/topk2_${tag}_done.jsonl"
  for w in $(seq 0 $((W-1))); do
    $PY run_planner_tagged.py --worker $w --workers $W --mode topk2 --tag "_${tag}" \
      --port-base $portb --base-url "$base" --model-name "$mname" \
      --sim-model Qwen3.8-27B --sim-base-url "$simurl" \
      --probe-file "$ANN/probe_${cond}.json" --indices-file "$ANN/probe_indices.json" --free \
      >> "logs/c009_${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "GEN ${tag} done $(date +%H:%M)"
  $PY score_parallel.py --inputs "$R/topk2_${tag}_outputs" --base-url "$simurl" \
    --shards 8 --out "$R/topk2_${tag}_metrics.json" --tag "c009_${tag}" >> "logs/c009_score_${tag}.log" 2>&1
  echo "SCORED ${tag} done $(date +%H:%M)"
}
case "$1" in
  laneA) run_arm q27 W c009_27W http://127.0.0.1:8002/v1 9960
         run_arm ds  W c009_dsW http://127.0.0.1:8002/v1 9960;;
  laneB) run_arm qw  W c009_qwW http://127.0.0.1:8003/v1 9970
         run_arm km  W c009_kmW http://127.0.0.1:8003/v1 9970;;
  laneC) run_arm glmH G2 c009_glmG2 http://127.0.0.1:8004/v1 9980
         run_arm glmH G3 c009_glmG3 http://127.0.0.1:8004/v1 9980
         run_arm glmH G4 c009_glmG4 http://127.0.0.1:8004/v1 9980;;
esac
echo "LANE_$1_DONE $(date +%H:%M)"
