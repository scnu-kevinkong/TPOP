#!/usr/bin/env bash
set -uo pipefail
source /root/work/ICML2027/analysis/api_keys.env
export PLANNER_API_KEY="$KIMI_API_KEY"
export PEOPLEJOIN_NO_EXTRA_BODY=1
export PEOPLEJOIN_DISABLE_THINKING=1
export PEOPLEJOIN_FORCE_TEMPERATURE=0.6
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
URL="https://api.moonshot.cn/v1"; MODEL="kimi-k3.1-pro"; SEM="Qwen3.8-27B"; SIMURL="http://127.0.0.1:8004/v1"; PORTB=9860

run_arm() { # mode tag indices-file extra...
  local mode=$1 tag=$2 idx=$3; shift 3
  : > "logs/${mode}${tag}_done.jsonl"
  for w in $(seq 0 7); do
    $PY run_planner_tagged.py --worker $w --workers 8 --mode "$mode" --tag "$tag" \
      --port-base $PORTB --base-url "$URL" --model-name "$MODEL" \
      --sim-model "$SEM" --sim-base-url "$SIMURL" --indices-file "$ANN/$idx" "$@" \
      >> "logs/km_${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "${tag} done $(date +%H:%M)"
}

run_arm topk2 _kmk2v redirection_100_indices.json
run_arm topk2 _kmk2m redirection_100_indices.json --mask
run_arm topk  _kmk5v redirection_100_indices.json --topk-k 5
run_arm topk  _kmk5m redirection_100_indices.json --topk-k 5 --mask
for cond in A W M G1 G2 G3 G4; do
  run_arm topk2 _kmp${cond} probe_indices.json --probe-file "$ANN/probe_${cond}.json"
done

backfill_arm() { # mode tag idx expect extra...
  local mode=$1 tag=$2 idx=$3 expect=$4; shift 4
  for attempt in 1 2; do
    $PY - "$mode" "$tag" "$idx" <<'PY'
import json,os,sys
mode,tag,idx=sys.argv[1],sys.argv[2],sys.argv[3]
R='/root/work/ICML2027/peoplejoin/runs/reactive_official'; ANN='/root/work/ICML2027/analysis'
ok=set(); done=f'{R}/logs/{mode}{tag}_done.jsonl'
if os.path.exists(done):
    for line in open(done):
        try:
            r=json.loads(line)
            if r.get('saved') and r.get('rc')==0: ok.add(r['index'])
        except Exception: pass
allidx=json.load(open(f'{ANN}/{idx}'))
json.dump([i for i in allidx if i not in ok], open(f'{ANN}/km_missing_{tag}.json','w'))
PY
    n=$($PY -c "import json;print(len(json.load(open('$ANN/km_missing_${tag}.json'))))" 2>/dev/null || echo 0)
    echo "$tag missing $n (attempt $attempt)"
    [ "$n" -eq 0 ] && break
    for w in 0 1 2 3; do
      $PY run_planner_tagged.py --worker $w --workers 4 --mode "$mode" --tag "$tag" \
        --port-base $PORTB --base-url "$URL" --model-name "$MODEL" \
        --sim-model "$SEM" --sim-base-url "$SIMURL" --indices-file "$ANN/km_missing_${tag}.json" "$@" \
        >> "logs/km_${tag}_w${w}.log" 2>&1 &
    done
    wait
  done
}
backfill_arm topk2 _kmk2v redirection_100_indices.json 100
backfill_arm topk2 _kmk2m redirection_100_indices.json 100 --mask
backfill_arm topk  _kmk5v redirection_100_indices.json 100 --topk-k 5
backfill_arm topk  _kmk5m redirection_100_indices.json 100 --topk-k 5 --mask
for cond in A W M G1 G2 G3 G4; do
  backfill_arm topk2 _kmp${cond} probe_indices.json 57 --probe-file "$ANN/probe_${cond}.json"
done

for spec in "topk2 _kmk2v" "topk2 _kmk2m" "topk _kmk5v" "topk _kmk5m" "topk2 _kmpA" "topk2 _kmpW" "topk2 _kmpM" "topk2 _kmpG1" "topk2 _kmpG2" "topk2 _kmpG3" "topk2 _kmpG4"; do
  set -- $spec; mode=$1; tag=$2
  out="$R/${mode}${tag}_metrics.json"
  [ -s "$out" ] && continue
  $PY score_parallel.py --inputs "$R/${mode}${tag}_outputs" --base-url http://127.0.0.1:8004/v1 \
    --shards 8 --out "$out" --tag "km${tag}" >> "logs/score_km${tag}.log" 2>&1
  echo "scored ${tag} $(date +%H:%M)"
done
echo "KIMI_ALL_DONE $(date +%H:%M)"
