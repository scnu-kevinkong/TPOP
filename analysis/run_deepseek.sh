#!/usr/bin/env bash
set -uo pipefail
source /root/work/ICML2027/analysis/api_keys.env
export PLANNER_API_KEY="$DEEPSEEK_API_KEY"
export PEOPLEJOIN_NO_EXTRA_BODY=1
export PEOPLEJOIN_DISABLE_THINKING=1
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
URL="https://api.deepseek.com/v1"
MODEL="deepseek-flash"
SEM="Qwen3.8-27B"
SIMURL="http://127.0.0.1:8003/v1"
PORTB=9800

run_arm() { # mode tag indices-file extra...
  local mode=$1 tag=$2 idx=$3; shift 3
  : > "logs/${mode}${tag}_done.jsonl"
  for w in $(seq 0 7); do
    $PY run_planner_tagged.py --worker $w --workers 8 --mode "$mode" --tag "$tag" \
      --port-base $PORTB --base-url "$URL" --model-name "$MODEL" \
      --sim-model "$SEM" --sim-base-url "$SIMURL" --indices-file "$ANN/$idx" "$@" \
      >> "logs/ds_${tag}_w${w}.log" 2>&1 &
  done
  wait
  echo "${tag} done $(date +%H:%M)"
}

# A: redirection 100 x {k2,k5} x {visible,masked}
run_arm topk2 _dsk2v redirection_100_indices.json
run_arm topk2 _dsk2m redirection_100_indices.json --mask
run_arm topk  _dsk5v redirection_100_indices.json --topk-k 5
run_arm topk  _dsk5m redirection_100_indices.json --topk-k 5 --mask
# B: fixed-k probes (7 conditions x 57)
for cond in A W M G1 G2 G3 G4; do
  run_arm topk2 _dsp${cond} probe_indices.json --probe-file "$ANN/probe_${cond}.json"
done

# backfill missing (up to 2 passes)
for spec in "topk2 _dsk2v redirection_100_indices.json 100" "topk2 _dsk2m redirection_100_indices.json 100" \
            "topk _dsk5v redirection_100_indices.json 100" "topk _dsk5m redirection_100_indices.json 100" \
            "topk2 _dspA probe_indices.json 57" "topk2 _dspW probe_indices.json 57" "topk2 _dspM probe_indices.json 57" \
            "topk2 _dspG1 probe_indices.json 57" "topk2 _dspG2 probe_indices.json 57" \
            "topk2 _dspG3 probe_indices.json 57" "topk2 _dspG4 probe_indices.json 57"; do
  set -- $spec; mode=$1; tag=$2; idx=$3; expect=$4
  for attempt in 1 2; do
    $PY - "$mode" "$tag" "$idx" "$expect" <<'PY'
import json,os,sys
mode,tag,idx,expect=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4])
R='/root/work/ICML2027/peoplejoin/runs/reactive_official'
ANN='/root/work/ICML2027/analysis'
done=f'{R}/logs/{mode}{tag}_done.jsonl'
ok=set()
if os.path.exists(done):
    for line in open(done):
        try:
            r=json.loads(line)
            if r.get('saved') and r.get('rc')==0: ok.add(r['index'])
        except Exception: pass
allidx=json.load(open(f'{ANN}/{idx}'))
miss=[i for i in allidx if i not in ok]
json.dump(miss, open(f'{ANN}/ds_missing_{tag}.json','w'))
PY
    n=$($PY -c "import json;print(len(json.load(open('$ANN/ds_missing_${tag}.json'))))" 2>/dev/null || echo 0)
    echo "$tag missing $n (attempt $attempt)"
    [ "$n" -eq 0 ] && break
    for w in 0 1 2 3; do
      $PY run_planner_tagged.py --worker $w --workers 4 --mode "$mode" --tag "$tag" \
        --port-base $PORTB --base-url "$URL" --model-name "$MODEL" \
        --sim-model "$SEM" --sim-base-url "$SIMURL" --indices-file "$ANN/ds_missing_${tag}.json" \
        $([ "$tag" = "_dsk2m" ] || [ "$tag" = "_dsk5m" ] && echo --mask) \
        $([ "$tag" = "_dsk5v" ] || [ "$tag" = "_dsk5m" ] && echo --topk-k 5) \
        $([ "$tag" != "_dsk2v" ] && [ "$tag" != "_dsk2m" ] && [ "$tag" != "_dsk5v" ] && [ "$tag" != "_dsk5m" ] && echo "--probe-file $ANN/probe_${tag#_dsp}.json") \
        >> "logs/ds_${tag}_w${w}.log" 2>&1 &
    done
    wait
  done
done

# scoring (judge = Qwen3.8-27B on 8003)
for spec in "topk2 _dsk2v" "topk2 _dsk2m" "topk _dsk5v" "topk _dsk5m" \
            "topk2 _dspA" "topk2 _dspW" "topk2 _dspM" "topk2 _dspG1" "topk2 _dspG2" "topk2 _dspG3" "topk2 _dspG4"; do
  set -- $spec; mode=$1; tag=$2
  out="$R/${mode}${tag}_metrics.json"
  [ -s "$out" ] && continue
  $PY score_parallel.py --inputs "$R/${mode}${tag}_outputs" --base-url http://127.0.0.1:8003/v1 \
    --shards 8 --out "$out" --tag "ds${tag}" >> "logs/score_ds${tag}.log" 2>&1
  echo "scored ${tag} $(date +%H:%M)"
done
echo "DEEPSEEK_ALL_DONE $(date +%H:%M)"
