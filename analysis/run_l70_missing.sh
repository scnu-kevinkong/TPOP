#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ok() { curl -s -m 5 http://127.0.0.1:8140/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Llama-3.3-70B-Instruct","messages":[{"role":"user","content":"Say OK"}],"max_tokens":3}' 2>/dev/null | grep -q '"content"'; }
for i in $(seq 1 60); do ok && break; sleep 20; done
ok || { echo "70B NOT READY"; exit 1; }
echo "70B ready $(date +%H:%M)"
cd "$R"
for w in 0 1 2 3; do
  nohup /root/work/ICML2027/hiddenbench_env/bin/python run_planner_tagged.py --worker "$w" --workers 4 \
    --mode topk --tag "_l70k5m" --mask --port-base 9845 --base-url http://127.0.0.1:8140/v1 \
    --model-name Llama-3.3-70B-Instruct \
    --indices-file /root/work/ICML2027/analysis/missing_l70k5m_indices.json \
    >> "logs/l70k5m_missing_w${w}.log" 2>&1 &
done
wait
echo "L70_MISSING_DONE $(date +%H:%M)"
