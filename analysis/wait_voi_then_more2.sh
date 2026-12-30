#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 300); do grep -q VOI_qw_BACKFILL_DONE "$R/logs/voi_backfill_qw.log" 2>/dev/null && break; sleep 20; done
bash /root/work/ICML2027/analysis/rerun_voi_model.sh glm http://127.0.0.1:8004/v1 > "$R/logs/voi_backfill_glm.log" 2>&1
