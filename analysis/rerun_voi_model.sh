#!/usr/bin/env bash
set -uo pipefail
source /root/work/ICML2027/analysis/api_keys.env
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
mk="$1"; SIMURL="$2"
case "$mk" in
  ds)  PFX="dsp"; PORTB=9900; BASE="$DEEPSEEK_BASE_URL"; MNAME="deepseek-flash"
       export PLANNER_API_KEY="$DEEPSEEK_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1; unset PEOPLEJOIN_FORCE_TEMPERATURE PEOPLEJOIN_REASONING_EFFORT;;
  qw)  PFX="qwp"; PORTB=9910; BASE="$QWEN_BASE_URL"; MNAME="qwen4-max"
       export PLANNER_API_KEY="$QWEN_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1; unset PEOPLEJOIN_FORCE_TEMPERATURE PEOPLEJOIN_REASONING_EFFORT;;
  km)  PFX="kmp"; PORTB=9920; BASE="https://api.moonshot.cn/v1"; MNAME="kimi-k3.1-pro"
       export PLANNER_API_KEY="$KIMI_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1 PEOPLEJOIN_FORCE_TEMPERATURE=0.6; unset PEOPLEJOIN_REASONING_EFFORT;;
  glm) PFX="glmp"; PORTB=9930; BASE="$GLM_BASE_URL"; MNAME="glm-5.4"
       export PLANNER_API_KEY="$GLM_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_REASONING_EFFORT=low; unset PEOPLEJOIN_DISABLE_THINKING PEOPLEJOIN_FORCE_TEMPERATURE;;
esac
W=6
for cond in G1 G2 G3 G4; do
  tag="${PFX}${cond}v"
  idxf="/tmp/miss_${mk}_${cond}.json"
  for try in 1 2 3; do
    $PY - <<PY
import json,os
man={m['index']:m['datum_id'] for m in json.load(open('$R/configs/planner_manifest.json'))}
idx=json.load(open('$ANN/probe_indices.json'))
d='$R/topk2_${tag}_outputs'
miss=[i for i in idx if not os.path.exists(f'{d}/{man[i]}.datum.json')]
json.dump(miss, open('$idxf','w'))
print('$tag try$try missing',len(miss))
PY
    n=$($PY -c "import json;print(len(json.load(open('$idxf'))))")
    [ "$n" = "0" ] && break
    for w in $(seq 0 $((W-1))); do
      $PY run_planner_tagged.py --worker $w --workers $W --mode topk2 --tag "_${tag}" \
        --port-base $PORTB --base-url "$BASE" --model-name "$MNAME" \
        --sim-model Qwen3.8-27B --sim-base-url "$SIMURL" \
        --probe-file "$ANN/probe_${cond}.json" --indices-file "$idxf" --voi-deref --attempt $((try+1)) \
        >> "logs/voi_${tag}_w${w}.log" 2>&1 &
    done
    wait
  done
  $PY score_parallel.py --inputs "$R/topk2_${tag}_outputs" --base-url "$SIMURL" \
    --shards 8 --out "$R/topk2_${tag}_metrics.json" --tag "voi_${tag}" >> "logs/score_voi_${tag}.log" 2>&1
  echo "RESCORED ${tag} $(date +%H:%M)"
  rm -rf "$R/logs/planner_topk2_${tag}"
done
echo "VOI_${mk}_BACKFILL_DONE $(date +%H:%M)"
