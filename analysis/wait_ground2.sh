#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 120); do grep -q GROUND_DONE "$R/logs/ground_driver2.log" 2>/dev/null && break; sleep 60; done
echo "ground2 done $(date +%H:%M)"
cd /root/work/ICML2027/analysis && python3 ground_analyze.py
