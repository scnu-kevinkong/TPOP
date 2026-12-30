#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 120); do grep -q H70_DONE "$R/logs/cqa_70b.log" 2>/dev/null && break; sleep 60; done
echo "h70 arms done $(date +%H:%M)"
for p in $(pgrep -f "Llama-3.3-70[B]"); do pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null; done
sleep 10
for p in $(pgrep -f "Llama-3.3-70[B]"); do kill -KILL "$p" 2>/dev/null; done
echo "70B stopped $(date +%H:%M)"
cd "$R"; nohup ./launch_vllm_8002_dev01.sh > logs/vllm/serve_8002_z.log 2>&1 &
ok() { curl -s -m 5 http://127.0.0.1:8002/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Say OK"}],"max_tokens":3}' 2>/dev/null | grep -q '"content"'; }
for i in $(seq 1 60); do ok && break; sleep 20; done
ok || { echo "JUDGE NOT READY"; exit 1; }
echo "judge ready $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for k in hv hm h5out_v h5out_m h5in_v h5in_m; do
  [ -s "$R/topk2_h70_${k}_metrics.json" ] && continue
  $PY "$R/score_parallel.py" --inputs "$R/topk2_h70_${k}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk2_h70_${k}_metrics.json" --tag "h70s_${k}" >> "$R/logs/score_h70_${k}.log" 2>&1
  echo "scored $k $(date +%H:%M)"
done
echo H70_SCORED
