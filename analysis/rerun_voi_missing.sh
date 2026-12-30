#!/usr/bin/env bash
set -uo pipefail
source /root/work/ICML2027/analysis/api_keys.env
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
run_model() {
  local mk="$1" PFX="$2" BASE="$3" MNAME="$4" SIMURL="$5" PORTB="$6"; shift 6
  local W=8
  for cond in G1 G2 G3 G4; do
    local tag="${PFX}${cond}v"
    local idxf="/tmp/miss_${tag}.json"
    $PY - <<PY
import json,os
man={m['index']:m['datum_id'] for m in json.load(open('$R/configs/planner_manifest.json'))}
idx=json.load(open('$ANN/probe_indices.json'))
d='$R/topk2_${tag}_outputs'
miss=[i for i in idx if not os.path.exists(f'{d}/{man[i]}.datum.json')]
json.dump(miss, open('$idxf','w'))
print('$tag missing',len(miss))
PY
    local attempt=2
    for try in 1 2 3; do
      local n=$($PY -c "import json;print(len(json.load(open('$idxf'))))")
      [ "$n" = "0" ] && break
      for w in $(seq 0 $((W-1))); do
        env "$@" $PY run_planner_tagged.py --worker $w --workers $W --mode topk2 --tag "_${tag}" \
          --port-base $PORTB --base-url "$BASE" --model-name "$MNAME" \
          --sim-model Qwen3.8-27B --sim-base-url "$SIMURL" \
          --probe-file "$ANN/probe_${cond}.json" --indices-file "$idxf" --voi-deref --attempt $((attempt+try)) \
          >> "logs/voi_${tag}_w${w}.log" 2>&1 &
      done
      wait
      $PY - <<PY
import json,os
man={m['index']:m['datum_id'] for m in json.load(open('$R/configs/planner_manifest.json'))}
idx=json.load(open('$ANN/probe_indices.json'))
d='$R/topk2_${tag}_outputs'
miss=[i for i in idx if not os.path.exists(f'{d}/{man[i]}.datum.json')]
json.dump(miss, open('$idxf','w'))
print('$tag retry$try missing',len(miss))
PY
    done
    $PY score_parallel.py --inputs "$R/topk2_${tag}_outputs" --base-url "$SIMURL" \
      --shards 8 --out "$R/topk2_${tag}_metrics.json" --tag "voi_${tag}" >> "logs/score_voi_${tag}.log" 2>&1
    echo "RESCORED ${tag} $(date +%H:%M)"
    # clean intermediate task logs to save disk
    rm -rf "$R/logs/planner_topk2_${tag}"
  done
  echo "MODEL_${mk}_DONE $(date +%H:%M)"
}
run_model ds dsp "$DEEPSEEK_BASE_URL" deepseek-flash http://127.0.0.1:8002/v1 9900 \
  PLANNER_API_KEY="$DEEPSEEK_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1
run_model qw qwp "$QWEN_BASE_URL" qwen4-max http://127.0.0.1:8002/v1 9910 \
  PLANNER_API_KEY="$QWEN_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1
run_model km kmp "https://api.moonshot.cn/v1" kimi-k3.1-pro http://127.0.0.1:8002/v1 9920 \
  PLANNER_API_KEY="$KIMI_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1 PEOPLEJOIN_FORCE_TEMPERATURE=0.6
run_model glm glmp "$GLM_BASE_URL" glm-5.4 http://127.0.0.1:8002/v1 9930 \
  PLANNER_API_KEY="$GLM_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_REASONING_EFFORT=low
echo "ALL_VOI_BACKFILL_DONE $(date +%H:%M)"
