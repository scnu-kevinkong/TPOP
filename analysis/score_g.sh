#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for t in g1 g2 g3 g4; do
  [ -s "$R/topk2_${t}_metrics.json" ] && continue
  $PY "$R/score_parallel.py" --inputs "$R/topk2_${t}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk2_${t}_metrics.json" --tag "sg_${t}" >> "$R/logs/score_${t}.log" 2>&1
  echo "scored $t $(date +%H:%M)"
done
echo G_SCORED
