#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
D=/root/work/ICML2027/peoplejoin/runs/doc_creation
for i in $(seq 1 400); do
  if grep -q VOI_km_BACKFILL_DONE "$R/logs/voi_backfill_km.log" 2>/dev/null && \
     grep -q VOI_glm_BACKFILL_DONE "$R/logs/voi_backfill_glm.log" 2>/dev/null && \
     grep -q DOC_RERUN_DONE "$R/logs/doc_rerun_driver.log" 2>/dev/null; then break; fi
  sleep 30
done
echo "base backfills finished $(date +%H:%M)"
bash /root/work/ICML2027/analysis/final_fix_voi_doc.sh
