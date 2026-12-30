#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 150); do
  grep -q H2_DONE "$R/logs/run_H2.log" 2>/dev/null && break
  sleep 60
done
echo "H2 done"
ln -sfn "$R/topk2_h2_outputs" "$R/topk2_rH2_outputs"
cd /root/work/ICML2027/analysis && python3 probe_analyze.py
