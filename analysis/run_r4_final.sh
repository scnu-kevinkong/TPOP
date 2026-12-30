#!/usr/bin/env bash
set -uo pipefail
source /root/work/ICML2027/analysis/api_keys.env
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
LANE="$1"; SIMURL="$2"; PORTB="$3"
cd "$R"
W=10
setup_model() {
  local mk=$1
  unset PLANNER_API_KEY PEOPLEJOIN_NO_EXTRA_BODY PEOPLEJOIN_DISABLE_THINKING PEOPLEJOIN_FORCE_TEMPERATURE PEOPLEJOIN_REASONING_EFFORT
  case "$mk" in
    27B) BASE="$SIMURL"; MNAME="Qwen3.8-27B";;
    glmH) BASE="$GLM_BASE_URL"; MNAME="glm-5.4"
          export PLANNER_API_KEY="$GLM_API_KEY"; export PEOPLEJOIN_NO_EXTRA_BODY=1; export PEOPLEJOIN_REASONING_EFFORT=high;;
  esac
  export PEOPLEJOIN_FREE_NEUTRAL=1
  if [ "$mk" = "glmH" ]; then export PEOPLEJOIN_FREE_MAXTOKENS=400; else export PEOPLEJOIN_FREE_MAXTOKENS=64; fi
}
score_out() { local mode=$1 tag=$2 outfile="$R/${mode}${tag}_metrics.json"
  $PY score_parallel.py --inputs "$R/${mode}${tag}_outputs" --base-url "$SIMURL" \
    --shards 8 --out "$outfile" --tag "r4_${tag}" >> "logs/r4_score_${tag}.log" 2>&1
  echo "SCORED ${tag} $(date +%H:%M)"
}
run_G() { # mk cond tag
  local mk=$1 cond=$2 tag=$3
  setup_model "$mk"; unset PEOPLEJOIN_FREE_KEEP_QUEUE
  : > "logs/topk2_${tag}_done.jsonl"
  for w in $(seq 0 $((W-1))); do
    $PY run_planner_tagged.py --worker $w --workers $W --mode topk2 --tag "_${tag}" \
      --port-base $PORTB --base-url "$BASE" --model-name "$MNAME" \
      --sim-model Qwen3.8-27B --sim-base-url "$SIMURL" \
      --probe-file "$ANN/probe_${cond}.json" --indices-file "$ANN/probe_indices.json" --free \
      >> "logs/r4_${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "GEN ${tag} $(date +%H:%M)"
  score_out topk2 "$tag"
}
run_R() { # mk arm tag
  local mk=$1 arm=$2 tag=$3
  setup_model "$mk"; export PEOPLEJOIN_FREE_KEEP_QUEUE=1
  local mode extra=()
  case "$arm" in
    vk2) mode=topk2;;
    mk2) mode=topk2; extra+=(--mask);;
    vk5) mode=topk; extra+=(--topk-k 5);;
    mk5) mode=topk; extra+=(--topk-k 5 --mask);;
  esac
  : > "logs/${mode}_${tag}_done.jsonl"
  for w in $(seq 0 $((W-1))); do
    $PY run_planner_tagged.py --worker $w --workers $W --mode "$mode" --tag "_${tag}" \
      --port-base $PORTB --base-url "$BASE" --model-name "$MNAME" \
      --sim-model Qwen3.8-27B --sim-base-url "$SIMURL" \
      --indices-file "$ANN/redirection_100_indices.json" --free "${extra[@]}" \
      >> "logs/r4_${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "GEN ${tag} $(date +%H:%M)"
  score_out "$mode" "$tag"
}
case "$LANE" in
  L1) run_G 27B G1 r4_27G1n
      run_G 27B G2 r4_27G2n
      run_G 27B G3 r4_27G3n
      run_G 27B G4 r4_27G4n
      run_R 27B vk2 r4_27_vk2
      run_R 27B mk2 r4_27_mk2;;
  L2) run_G glmH G1 r4_glmG1n
      run_G glmH G2 r4_glmG2n
      run_G glmH G3 r4_glmG3n
      run_G glmH G4 r4_glmG4n
      run_R glmH vk2 r4_glm_vk2
      run_R glmH mk2 r4_glm_mk2;;
  L3) run_R 27B vk5 r4_27_vk5
      run_R 27B mk5 r4_27_mk5
      run_R glmH vk5 r4_glm_vk5
      run_R glmH mk5 r4_glm_mk5;;
esac
echo "R4_${LANE}_DONE $(date +%H:%M)"
