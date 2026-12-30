#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ok() { curl -s -m 5 http://127.0.0.1:8002/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Say OK"}],"max_tokens":3}' 2>/dev/null | grep -q '"content"'; }
for i in $(seq 1 60); do ok && break; sleep 20; done
ok || { echo "SIM NOT READY"; exit 1; }
echo "sim ready $(date +%H:%M)"
cd "$R"; rm -rf topk2_mcl_outputs; : > logs/topk2_mcl_done.jsonl
for w in $(seq 0 7); do
  nohup /root/work/ICML2027/hiddenbench_env/bin/python run_planner_tagged.py --worker "$w" --workers 8 --mode topk2 --tag "_mcl" \
    --port-base 9945 --base-url http://127.0.0.1:8002/v1 --model-name Qwen3.8-27B --voi-deref --ask-ambig \
    --probe-file /root/work/ICML2027/analysis/probe_M.json --indices-file /root/work/ICML2027/analysis/probe_indices.json \
    >> "logs/mcl_w${w}.log" 2>&1 &
done
wait
echo "MCL_DONE $(date +%H:%M)"
