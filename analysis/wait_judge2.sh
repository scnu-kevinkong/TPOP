#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 90); do
  [ -s "$R/topk2_judge100_mask_70b_metrics.json" ] && break
  sleep 60
done
echo "masked judge scoring done"
cd /root/work/ICML2027/analysis && python3 judge_effect.py
