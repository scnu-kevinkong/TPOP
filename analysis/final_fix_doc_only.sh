#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
D=/root/work/ICML2027/peoplejoin/runs/doc_creation
REPO=/root/work/ICML2027/peoplejoin/peoplejoin
PY=/root/work/ICML2027/hiddenbench_env/bin/python
W=6
for i in $(seq 1 400); do grep -q DOC_RERUN_DONE "$R/logs/doc_rerun_driver.log" 2>/dev/null && break; sleep 30; done
echo "doc rerun done detected $(date +%H:%M)"
cd "$D"; BASE=http://127.0.0.1:8003/v1
for spec in "topk2 _doc_vis2 0" "topk _doc_vis5 0 --topk-k 5" "topk2 _doc_opq2 1" "topk _doc_opq5 1 --topk-k 5"; do
  set -- $spec; mode=$1; tag=$2; opaque=$3; shift 3
  envdesc=""; [ "$opaque" = "1" ] && envdesc="PEOPLEJOIN_DESC_UNKNOWN=1"
  idxf="/tmp/fixdoc${tag}.json"
  for try in 1 2 3; do
    $PY - <<PY
import json,os
man=json.load(open('$D/configs/planner_manifest.json'))
d='$D/${mode}${tag}_outputs'; bad=[]
for i,m in enumerate(man):
    p=f"{d}/{m['datum_id']}.datum.json"; ok=False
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
        --indices-file "$idxf" --attempt $((20+try)) "$@" >> "logs/finaldoc_${tag}_w${w}.log" 2>&1 &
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
