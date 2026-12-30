#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 240); do grep -q QWEN_ALL_DONE "$R/logs/qwen_driver.log" 2>/dev/null && break; sleep 30; done
echo "qwen done detected $(date +%H:%M)"
bash /root/work/ICML2027/analysis/run_kimi.sh > "$R/logs/kimi_driver.log" 2>&1
