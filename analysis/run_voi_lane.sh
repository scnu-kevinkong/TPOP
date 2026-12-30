#!/usr/bin/env bash
set -uo pipefail
source /root/work/ICML2027/analysis/api_keys.env
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
MODEL_KEY="$1"   # ds|qw|km|glm
case "$MODEL_KEY" in
  ds)  export PLANNER_API_KEY="$DEEPSEEK_API_KEY"; BASE="$DEEPSEEK_BASE_URL"; MNAME="deepseek-flash"; SIMURL="http://127.0.0.1:8002/v1"; PORTB=9900; PFX="dsp"
        export PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1; unset PEOPLEJOIN_FORCE_TEMPERATURE PEOPLEJOIN_REASONING_EFFORT;;
  qw)  export PLANNER_API_KEY="$QWEN_API_KEY"; BASE="$QWEN_BASE_URL"; MNAME="qwen4-max"; SIMURL="http://127.0.0.1:8003/v1"; PORTB=9910; PFX="qwp"
        export PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1; unset PEOPLEJOIN_FORCE_TEMPERATURE PEOPLEJOIN_REASONING_EFFORT;;
  km)  export PLANNER_API_KEY="$KIMI_API_KEY"; BASE="https://api.moonshot.cn/v1"; MNAME="kimi-k3.1-pro"; SIMURL="http://127.0.0.1:8004/v1"; PORTB=9920; PFX="kmp"
        export PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1 PEOPLEJOIN_FORCE_TEMPERATURE=0.6; unset PEOPLEJOIN_REASONING_EFFORT;;
  glm) export PLANNER_API_KEY="$GLM_API_KEY"; BASE="$GLM_BASE_URL"; MNAME="glm-5.4"; SIMURL="http://127.0.0.1:8002/v1"; PORTB=9930; PFX="glmp"
        export PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_REASONING_EFFORT=low; unset PEOPLEJOIN_DISABLE_THINKING PEOPLEJOIN_FORCE_TEMPERATURE;;
esac
for cond in G1 G2 G3 G4; do
  tag="${PFX}${cond}v"
  : > "logs/topk2_${tag}_done.jsonl"
  for w in $(seq 0 7); do
    $PY run_planner_tagged.py --worker $w --workers 8 --mode topk2 --tag "_${tag}" \
      --port-base $PORTB --base-url "$BASE" --model-name "$MNAME" \
      --sim-model Qwen3.8-27B --sim-base-url "$SIMURL" \
      --probe-file "$ANN/probe_${cond}.json" --indices-file "$ANN/probe_indices.json" --voi-deref \
      >> "logs/voi_${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "${tag} done $(date +%H:%M)"
  $PY score_parallel.py --inputs "$R/topk2_${tag}_outputs" --base-url "$SIMURL" \
    --shards 8 --out "$R/topk2_${tag}_metrics.json" --tag "voi_${tag}" >> "logs/score_voi_${tag}.log" 2>&1
  echo "scored ${tag} $(date +%H:%M)"
done
echo "VOI_${MODEL_KEY}_DONE $(date +%H:%M)"
