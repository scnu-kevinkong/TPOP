#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 200); do grep -q VOI_ds_DONE "$R/logs/voi_ds.log" 2>/dev/null && break; sleep 20; done
echo "ds lane done $(date +%H:%M)"
bash /root/work/ICML2027/analysis/run_voi_lane.sh glm > "$R/logs/voi_glm.log" 2>&1
