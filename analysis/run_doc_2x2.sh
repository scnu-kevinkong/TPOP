#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/doc_creation
REPO=/root/work/ICML2027/peoplejoin/peoplejoin
PY=/root/work/ICML2027/hiddenbench_env/bin/python
VOI=/root/work/ICML2027/peoplejoin/runs/reactive_official/logs/voi_qw.log
cd "$R"
for i in $(seq 1 240); do grep -q VOI_qw_DONE "$VOI" 2>/dev/null && break; sleep 30; done
echo "8003 free (qw lane done) $(date +%H:%M)"
BASE=http://127.0.0.1:8003/v1
PORTB=9700

run_arm() { # mode tag opaque(0/1) extra...
  local mode=$1 tag=$2 opaque=$3; shift 3
  : > "logs/${mode}${tag}_done.jsonl"
  local envdesc=""
  if [ "$opaque" = "1" ]; then envdesc="PEOPLEJOIN_DESC_UNKNOWN=1"; fi
  for w in $(seq 0 7); do
    env PEOPLEJOIN_DOC_MODE=1 $envdesc $PY run_planner_tagged.py --worker $w --workers 8 --mode "$mode" --tag "$tag" \
      --port-base $PORTB --base-url "$BASE" --model-name Qwen3.8-27B \
      --sim-model Qwen3.8-27B --sim-base-url "$BASE" "$@" \
      >> "logs/doc_${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "${tag} done $(date +%H:%M)"
}

run_arm topk2 _doc_vis2 0
run_arm topk  _doc_vis5 0 --topk-k 5
run_arm topk2 _doc_opq2 1
run_arm topk  _doc_opq5 1 --topk-k 5

score_arm() { # mode tag
  local mode=$1 tag=$2
  local out="$R/${mode}${tag}_metrics.json"
  local cache="$R/logs/doc_cache_${tag}.txt"
  rm -f "$cache"
  env PEOPLEJOIN_BASE_URL="$BASE" PEOPLEJOIN_API_KEY=EMPTY PEOPLEJOIN_MODEL=Qwen3.8-27B \
    PYTHONPATH=.:src PATH=/root/work/ICML2027/hiddenbench_env/bin:$PATH NLTK_DATA=/root/work/ICML2027/nltk_data \
    $PY "$REPO/src/experimentation/run_evals.py" \
      --saved_outputs_folder "$R/${mode}${tag}_outputs" \
      --metrics_file "$out" \
      --metric_names task_efficiency summary_quality_using_llm \
      --cache_file_name "$cache" >> "logs/doc_score_${tag}.log" 2>&1
  echo "scored ${tag} $(date +%H:%M)"
}
score_arm topk2 _doc_vis2
score_arm topk  _doc_vis5
score_arm topk2 _doc_opq2
score_arm topk  _doc_opq5
echo "DOC_2X2_DONE $(date +%H:%M)"
