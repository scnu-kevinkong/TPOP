#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 90); do
  grep -q M_DONE "$R/logs/run_M2.log" 2>/dev/null && break
  sleep 60
done
echo "M done"
rm -rf "$R/topk2_rM_outputs" && mv "$R/topk2_tM_outputs" "$R/topk2_rM_outputs"
cd /root/work/ICML2027/analysis && python3 probe_analyze.py
