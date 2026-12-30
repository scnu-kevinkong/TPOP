#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
ready() { for i in $(seq 1 90); do
  curl -s -m 5 http://127.0.0.1:8002/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Say OK"}],"max_tokens":3}' 2>/dev/null | grep -q '"content"' && return 0; sleep 10; done; return 1; }
ready || { echo JUDGE_NOT_READY; exit 1; }
echo "judge ready $(date +%H:%M)"

run_probe() { # tag probe
  local tag=$1 pf=$2
  : > "logs/topk2_${tag}_done.jsonl"
  for w in $(seq 0 7); do
    $PY run_planner_tagged.py --worker $w --workers 8 --mode topk2 --tag "_${tag}" \
      --port-base 9930 --base-url http://127.0.0.1:8002/v1 --model-name Qwen3.8-27B \
      --probe-file "$ANN/$pf" --indices-file "$ANN/probe_indices.json" --max-contacts 2 \
      >> "logs/${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "probe ${tag} done $(date +%H:%M)"
  $PY score_parallel.py --inputs "$R/topk2_${tag}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 8 --out "$R/topk2_${tag}_metrics.json" --tag "c001_${tag}" >> "logs/score_${tag}.log" 2>&1
  echo "scored ${tag} $(date +%H:%M)"
}
run_probe b2pC probe_C.json
run_probe b2pD probe_D.json

run_rexp() { # k frac tag
  local k=$1 frac=$2 tag=$3
  : > "logs/topk_${tag}_done.jsonl"
  for w in $(seq 0 7); do
    $PY run_planner_tagged.py --worker $w --workers 8 --start 0 --end 500 --mode topk --topk-k $k \
      --mask --tag "_${tag}" --port-base $((9950 + k*10)) --base-url http://127.0.0.1:8002/v1 \
      --model-name Qwen3.8-27B --random-expand-frac $frac >> "logs/${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "rexp ${tag} done $(date +%H:%M)"
  $PY score_parallel.py --inputs "$R/topk_${tag}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 8 --out "$R/topk_${tag}_metrics.json" --tag "c001_${tag}" >> "logs/score_${tag}.log" 2>&1
  echo "scored ${tag} $(date +%H:%M)"
}
run_rexp 3 0.29 k3rexp
run_rexp 4 0.19 k4rexp
run_rexp 5 0.12 k5rexp
echo C001_ALL_DONE $(date +%H:%M)
