#!/usr/bin/env bash
cd /root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 120); do
  grep -q PROBE_ALL_DONE logs/probe_driver3.log 2>/dev/null && break
  sleep 60
done
echo "probe driver done"
cd /root/work/ICML2027/analysis
python3 probe_analyze.py > logs_probe_analysis.txt 2>&1
cat logs_probe_analysis.txt
