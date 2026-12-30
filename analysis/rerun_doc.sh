#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/doc_creation
REPO=/root/work/ICML2027/peoplejoin/peoplejoin
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
BASE=http://127.0.0.1:8003/v1
W=6
run_arm() { # mode tag opaque(0/1) idxfile extra...
  local mode=$1 tag=$2 opaque=$3 idxf=$4; shift 4
  local envdesc=""; [ "$opaque" = "1" ] && envdesc="PEOPLEJOIN_DESC_UNKNOWN=1"
  for try in 1 2 3; do
    $PY - <<PY
import json,os
man={m['index']:m['datum_id'] for m in json.load(open('$R/configs/planner_manifest.json'))}
d='$R/${mode}${tag}_outputs'
miss=[i for i in range(len(man)) if not os.path.exists(f'{d}/{man[i]}.datum.json')]
json.dump(miss, open('$idxf','w'))
print('$tag missing',len(miss))
PY
    local n=$($PY -c "import json;print(len(json.load(open('$idxf'))))")
    [ "$n" = "0" ] && break
    for w in $(seq 0 $((W-1))); do
      env PEOPLEJOIN_DOC_MODE=1 $envdesc $PY run_planner_tagged.py --worker $w --workers $W --mode "$mode" --tag "$tag" \
        --port-base 9700 --base-url "$BASE" --model-name Qwen3.8-27B \
        --sim-model Qwen3.8-27B --sim-base-url "$BASE" --indices-file "$idxf" --attempt $((try+1)) "$@" \
        >> "logs/doc_${tag}_w${w}.log" 2>&1 &
    done
    wait
  done
  echo "${tag} gen done $(date +%H:%M)"
  rm -rf "$R/logs/planner_${mode}${tag}"
}
run_arm topk2 _doc_vis2 0 /tmp/miss_doc_vis2.json
run_arm topk  _doc_vis5 0 /tmp/miss_doc_vis5.json --topk-k 5
run_arm topk2 _doc_opq2 1 /tmp/miss_doc_opq2.json
run_arm topk  _doc_opq5 1 /tmp/miss_doc_opq5.json --topk-k 5

score_arm() { local mode=$1 tag=$2
  local out="$R/${mode}${tag}_metrics.json"
  local cache="$R/logs/doc_cache_${tag}.txt"; rm -f "$cache"
  env PEOPLEJOIN_BASE_URL="$BASE" PEOPLEJOIN_API_KEY=EMPTY PEOPLEJOIN_MODEL=Qwen3.8-27B \
    PYTHONPATH=.:src PATH=/root/work/ICML2027/hiddenbench_env/bin:$PATH NLTK_DATA=/root/work/ICML2027/nltk_data \
    $PY "$REPO/src/experimentation/run_evals.py" --saved_outputs_folder "$R/${mode}${tag}_outputs" \
      --metrics_file "$out" --metric_names task_efficiency summary_quality_using_llm \
      --cache_file_name "$cache" >> "logs/doc_score_${tag}.log" 2>&1
  echo "scored ${tag} $(date +%H:%M)"
}
score_arm topk2 _doc_vis2
score_arm topk  _doc_vis5
score_arm topk2 _doc_opq2
score_arm topk  _doc_opq5
echo "DOC_RERUN_DONE $(date +%H:%M)"
