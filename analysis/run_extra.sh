#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
run_arm() { # budget_tag c tag
  local kind=$1 c=$2 tag=$3
  : > "logs/topk2_${tag}_done.jsonl"
  for w in 0 1 2 3; do
    if [ "$kind" = "hard" ]; then
      $PY run_planner_tagged.py --worker $w --workers 4 --mode topk2 --tag "_${tag}" \
        --port-base 9990 --base-url http://127.0.0.1:8002/v1 --model-name Qwen3.8-27B --inject-only \
        --probe-file "$ANN/probe_extra_c${c}.json" --indices-file "$ANN/extra_indices.json" \
        --max-contacts 2 >> "logs/${tag}_w${w}.log" 2>&1 &
    else
      $PY run_planner_tagged.py --worker $w --workers 4 --mode topk2 --tag "_${tag}" \
        --port-base 9990 --base-url http://127.0.0.1:8002/v1 --model-name Qwen3.8-27B --inject-only \
        --probe-file "$ANN/probe_extra_c${c}.json" --indices-file "$ANN/extra_indices.json" \
        >> "logs/${tag}_w${w}.log" 2>&1 &
    fi
  done
  wait
  echo "$tag DONE $(date +%H:%M)"
}
run_arm hard 0.0 xb2c0.0
run_arm hard 0.5 xb2c0.5
run_arm soft 0.0 xendo0.0
run_arm soft 0.5 xendo0.5
for tag in xb2c0.0 xb2c0.5 xendo0.0 xendo0.5; do
  n=$(ls topk2_${tag}_outputs/*.datum.json 2>/dev/null | wc -l)
  echo "tag $tag traces=$n"
  [ "$n" -lt 42 ] && continue
  $PY score_parallel.py --inputs "$R/topk2_${tag}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk2_${tag}_metrics.json" --tag "$tag" >> "logs/score_${tag}.log" 2>&1
  echo "scored $tag $(date +%H:%M)"
done
echo EXTRA_ALL_DONE $(date +%H:%M)
