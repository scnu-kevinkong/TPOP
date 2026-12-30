#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
for i in $(seq 1 480); do grep -q B2_DONE logs/b2_driver.log 2>/dev/null && break; sleep 30; done
echo "driver finished $(date +%H:%M)"

for c in 0.0 0.5 0.6 0.8 1.0; do
  for attempt in 1 2 3; do
    $PY - "$c" <<'PY'
import json,os,sys
c=sys.argv[1]
R='/root/work/ICML2027/peoplejoin/runs/reactive_official'
ANN='/root/work/ICML2027/analysis'
allidx=json.load(open(f'{ANN}/endtoend_indices.json'))
done=f'{R}/logs/topk2_b2c{c}_done.jsonl'
ok=set()
if os.path.exists(done):
    for line in open(done):
        try:
            r=json.loads(line)
            if r.get('saved') and r.get('rc')==0: ok.add(r['index'])
        except Exception: pass
miss=[i for i in allidx if i not in ok]
json.dump(miss, open(f'{ANN}/missing_b2_{c}.json','w'))
PY
    n=$($PY -c "import json;print(len(json.load(open('$ANN/missing_b2_${c}.json'))))" 2>/dev/null || echo 0)
    [ "$n" -eq 0 ] && { echo "arm $c complete"; break; }
    echo "arm $c missing $n, attempt $attempt $(date +%H:%M)"
    $PY - "$c" <<'PY'
import json,sys
c=sys.argv[1]; ANN='/root/work/ICML2027/analysis'
miss=json.load(open(f'{ANN}/missing_b2_{c}.json'))
for w in range(4):
    json.dump(miss[w::4], open(f'{ANN}/missing_b2_{c}_w{w}.json','w'))
PY
    for w in 0 1 2 3; do
      $PY run_planner_tagged.py --worker 0 --workers 1 --mode topk2 --tag "_b2c${c}" \
        --port-base $((9990 + w)) --base-url http://127.0.0.1:8002/v1 --model-name Qwen3.8-27B --inject-only \
        --probe-file "$ANN/probe_c${c}.json" --indices-file "$ANN/missing_b2_${c}_w${w}.json" \
        --max-contacts 2 >> "logs/b2_backfill_${c}_w${w}.log" 2>&1 &
    done
    wait
    sleep 5
  done
done

for c in 0.0 0.5 0.6 0.8 1.0; do
  n=$(ls topk2_b2c${c}_outputs/*.datum.json 2>/dev/null | wc -l)
  echo "arm $c traces=$n"
  [ "$n" -lt 57 ] && { echo "SKIP score $c (incomplete)"; continue; }
  [ -s "topk2_b2c${c}_metrics.json" ] && { echo "have metrics $c"; continue; }
  $PY score_parallel.py --inputs "$R/topk2_b2c${c}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk2_b2c${c}_metrics.json" --tag "b2c${c/./}" >> "logs/score_b2_${c}.log" 2>&1
  [ -s "topk2_b2c${c}_metrics.json" ] && echo "scored $c $(date +%H:%M)" || echo "FAIL score $c"
done
$PY /root/work/ICML2027/analysis/b2_curve.py > /root/work/ICML2027/analysis/b2_curve_20261214.md 2>&1
echo "B2_ALL_DONE $(date +%H:%M)"
