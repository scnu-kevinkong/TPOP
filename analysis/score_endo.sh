#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
cd "$R"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
mkdir -p logs/vllm
if ! curl -s -m 5 http://127.0.0.1:8002/v1/models | grep -q '"id"'; then
  echo "starting judge server $(date +%H:%M:%S)"
  nohup ./launch_vllm_8002_dev13.sh > "logs/vllm/serve_endo_$(date +%H%M%S).log" 2>&1 &
fi
ok() { curl -s -m 6 http://127.0.0.1:8002/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Say OK"}],"max_tokens":3}' 2>/dev/null | grep -q '"content"'; }
for i in $(seq 1 100); do ok && break; sleep 10; done
if ! ok; then echo "JUDGE_NOT_READY"; exit 1; fi
echo "judge ready $(date +%H:%M:%S)"
for c in 0.0 0.5 0.6 0.8 1.0; do
  tag="endo${c/./}"
  out="topk2_endo${c}_metrics.json"
  if [ -s "$out" ]; then echo "skip $c"; continue; fi
  echo "scoring c=$c $(date +%H:%M:%S)"
  $PY score_parallel.py --inputs "$R/topk2_endo${c}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/$out" --tag "$tag" >> "logs/score_endo_${c}.log" 2>&1
  [ -s "$out" ] && echo "ok c=$c $(date +%H:%M:%S)" || echo "FAIL c=$c $(date +%H:%M:%S)"
done
echo "ENDO_SCORED $(date +%H:%M:%S)"
