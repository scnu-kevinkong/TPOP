#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 300); do grep -q VOI_ds_BACKFILL_DONE "$R/logs/voi_backfill_ds.log" 2>/dev/null && break; sleep 20; done
bash /root/work/ICML2027/analysis/rerun_voi_model.sh km http://127.0.0.1:8002/v1 > "$R/logs/voi_backfill_km.log" 2>&1
