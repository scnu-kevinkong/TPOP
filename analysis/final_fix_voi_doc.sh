#!/usr/bin/env bash
set -uo pipefail
source /root/work/ICML2027/analysis/api_keys.env
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
D=/root/work/ICML2027/peoplejoin/runs/doc_creation
REPO=/root/work/ICML2027/peoplejoin/peoplejoin
PY=/root/work/ICML2027/hiddenbench_env/bin/python
ANN=/root/work/ICML2027/analysis
W=6

fix_voi() { # mk pfx base mname simurl portb env...
  local mk=$1 pfx=$2 base=$3 mname=$4 simurl=$5 portb=$6; shift 6
  cd "$R"
  for cond in G1 G2 G3 G4; do
    local tag="${pfx}${cond}v"; local idxf="/tmp/fix_${tag}.json"
    for try in 1 2 3; do
      $PY - <<PY
import json,os
man={m['index']:m['datum_id'] for m in json.load(open('$R/configs/planner_manifest.json'))}
idx=json.load(open('$ANN/probe_indices.json'))
d='$R/topk2_${tag}_outputs'
bad=[]
for i in idx:
    p=f'{d}/{man[i]}.datum.json'
    ok=False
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
          --probe-file "$ANN/probe_${cond}.json" --indices-file "$idxf" --voi-deref --attempt $((10+try)) \
          >> "logs/final_voi_${tag}_w${w}.log" 2>&1 &
      done
      wait
    done
    rm -f "$R/topk2_${tag}_metrics.json"
    $PY score_parallel.py --inputs "$R/topk2_${tag}_outputs" --base-url "$simurl" \
      --shards 8 --out "$R/topk2_${tag}_metrics.json" --tag "voi_${tag}" >> "logs/score_final_${tag}.log" 2>&1
    echo "FINAL_SCORED ${tag} $(date +%H:%M)"
    rm -rf "$R/logs/planner_topk2_${tag}"
  done
  echo "FINAL_${mk}_DONE $(date +%H:%M)"
}
# two lanes
(
 fix_voi ds dsp "$DEEPSEEK_BASE_URL" deepseek-flash http://127.0.0.1:8002/v1 9900 \
   PLANNER_API_KEY="$DEEPSEEK_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1
 fix_voi km kmp "https://api.moonshot.cn/v1" kimi-k3.1-pro http://127.0.0.1:8002/v1 9920 \
   PLANNER_API_KEY="$KIMI_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1 PEOPLEJOIN_FORCE_TEMPERATURE=0.6
) > "$R/logs/final_voi_lane1.log" 2>&1 &
(
 fix_voi qw qwp "$QWEN_BASE_URL" qwen4-max http://127.0.0.1:8004/v1 9910 \
   PLANNER_API_KEY="$QWEN_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_DISABLE_THINKING=1
 fix_voi glm glmp "$GLM_BASE_URL" glm-5.4 http://127.0.0.1:8004/v1 9930 \
   PLANNER_API_KEY="$GLM_API_KEY" PEOPLEJOIN_NO_EXTRA_BODY=1 PEOPLEJOIN_REASONING_EFFORT=low
) > "$R/logs/final_voi_lane2.log" 2>&1 &
# doc lane: repair + rescore all 4 arms
(
 cd "$D"; BASE=http://127.0.0.1:8003/v1
 for spec in "topk2 _doc_vis2 0" "topk _doc_vis5 0 --topk-k 5" "topk2 _doc_opq2 1" "topk _doc_opq5 1 --topk-k 5"; do
   set -- $spec; mode=$1; tag=$2; opaque=$3; shift 3
   envdesc=""; [ "$opaque" = "1" ] && envdesc="PEOPLEJOIN_DESC_UNKNOWN=1"
   idxf="/tmp/fix_doc${tag}.json"
   for try in 1 2 3; do
     $PY - <<PY
import json,os
man={m['index']:m['datum_id'] for m in json.load(open('$D/configs/planner_manifest.json'))}
d='$D/${mode}${tag}_outputs'
bad=[]
for i,m in enumerate(man):
    p=f"{d}/{m['datum_id']}.datum.json"
    ok=False
    try:
        if os.path.getsize(p)>100: json.load(open(p)); ok=True
    except Exception: ok=False
    if not ok: bad.append(i)
json.dump(bad, open('$idxf','w')); print('$tag bad',len(bad))
PY
     n=$($PY -c "import json;print(len(json.load(open('$idxf'))))")
     [ "$n" = "0" ] && break
     for w in $(seq 0 $((W-1))); do
       env PEOPLEJOIN_DOC_MODE=1 $envdesc $PY run_planner_tagged.py --worker $w --workers $W --mode "$mode" --tag "$tag" \
         --port-base 9700 --base-url "$BASE" --model-name Qwen3.8-27B --sim-model Qwen3.8-27B --sim-base-url "$BASE" \
         --indices-file "$idxf" --attempt $((10+try)) "$@" >> "logs/final_doc_${tag}_w${w}.log" 2>&1 &
     done
     wait
   done
   rm -rf "$D/logs/planner_${mode}${tag}" 2>/dev/null
   cache="$D/logs/doc_cache_final_${tag}.txt"; rm -f "$cache"
   env PEOPLEJOIN_BASE_URL="$BASE" PEOPLEJOIN_API_KEY=EMPTY PEOPLEJOIN_MODEL=Qwen3.8-27B \
     PYTHONPATH=.:src PATH=/root/work/ICML2027/hiddenbench_env/bin:$PATH NLTK_DATA=/root/work/ICML2027/nltk_data \
     $PY "$REPO/src/experimentation/run_evals.py" --saved_outputs_folder "$D/${mode}${tag}_outputs" \
       --metrics_file "$D/${mode}${tag}_metrics.json" --metric_names task_efficiency summary_quality_using_llm \
       --cache_file_name "$cache" >> "logs/doc_score_final_${tag}.log" 2>&1
   echo "FINAL_DOC_SCORED ${tag} $(date +%H:%M)"
 done
 echo "FINAL_DOC_DONE $(date +%H:%M)"
) > "$D/logs/final_doc_lane.log" 2>&1 &
echo "final_fix_launched"
