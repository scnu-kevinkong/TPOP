#!/usr/bin/env bash
set -uo pipefail
source /root/work/ICML2027/analysis/api_keys.env
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
PY=/root/work/ICML2027/hiddenbench_env/bin/python
ANN=/root/work/ICML2027/analysis
W=6
fix_voi() { # mk pfx base mname simurl portb env...
  local mk=$1 pfx=$2 base=$3 mname=$4 simurl=$5 portb=$6; shift 6
  cd "$R"
  for cond in G1 G2 G3 G4; do
    local tag="${pfx}${cond}v"; local idxf="/tmp/fixg_${tag}.json"
    for try in 1 2 3; do
      $PY - <<PY
import json,os
man={m['index']:m['datum_id'] for m in json.load(open('$R/configs/planner_manifest.json'))}
idx=json.load(open('$ANN/probe_indices.json'))
d='$R/topk2_${tag}_outputs'; bad=[]
for i in idx:
    p=f'{d}/{man[i]}.datum.json'; ok=False
    try:
        if os.path.getsize(p)>100: json.load(open(p)); ok=True
    except Exception: ok=False
    if not ok: bad.append(i)
json.dump(bad, open('$idxf','w')); print('$tag bad',len(bad))
PY
      n=$($PY -c "import json;print(len(json.load(open('$idxf'))))")
      [ "$n" = "0" ] && break
      for w in $(seq 0 $((W-1))); do
        env "$@" $PY run_planner_tagged.py --worker $w --workers $W --mode topk2 --tag "_${tag}" \
          --port-base $portb --base-url "$base" --model-name "$mname" \
          --sim-model Qwen3.8-27B --sim-base-url "$simurl" \
          --probe-file "$ANN/probe_${cond}.json" --indices-file "$idxf" --voi-deref --attempt $((20+try)) \
          >> "logs/finalg_${tag}_w${w}.log" 2>&1 &
      done
      wait
    done
    local need=1
    if [ -s "$R/topk2_${tag}_metrics.json" ]; then
      need=$($PY - <<PY
import json
try:
    d=json.load(open('$R/topk2_${tag}_metrics.json'))
    c=d['reference_overlap_using_llm']['reference_overlap_using_llm_count']
    print(0 if c==57 else 1)
except Exception: print(1)
PY
)
    fi
    if [ "$need" = "1" ]; then
      rm -f "$R/topk2_${tag}_metrics.json"
      $PY score_parallel.py --inputs "$R/topk2_${tag}_outputs" --base-url "$simurl" \
        --shards 8 --out "$R/topk2_${tag}_metrics.json" --tag "voi_${tag}" >> "logs/score_final_${tag}.log" 2>&1
      echo "FINAL_G_SCORED ${tag} $(date +%H:%M)"
    else
      echo "FINAL_G_OK ${tag}"
    fi
    rm -rf "$R/logs/planner_topk2_${tag}"
  done
  echo "FINALG_${mk}_DONE $(date +%H:%M)"
}
( fix_voi ds dsp "$DEEPSEEK_BASE_URL" deepseek-flash http://127.0.0.1:8002/v1 9900 \
    PLANNER_API_KEY="$DEEPSEEK_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1
  fix_voi km kmp "https://api.moonshot.cn/v1" kimi-k3.1-pro http://127.0.0.1:8002/v1 9920 \
    PLANNER_API_KEY="$KIMI_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1 PEOPLEJOIN_FORCE_TEMPERATURE=0.6
) > "$R/logs/finalg_lane1.log" 2>&1 &
( fix_voi qw qwp "$QWEN_BASE_URL" qwen4-max http://127.0.0.1:8004/v1 9910 \
    PLANNER_API_KEY="$QWEN_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1
  fix_voi glm glmp "$GLM_BASE_URL" glm-5.4 http://127.0.0.1:8004/v1 9930 \
    PLANNER_API_KEY="$GLM_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_REASONING_EFFORT=low
) > "$R/logs/finalg_lane2.log" 2>&1 &
echo g_fix_launched
