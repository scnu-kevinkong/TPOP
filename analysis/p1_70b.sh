#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
mkdir -p logs/vllm

if ! curl -s -m 5 http://127.0.0.1:8002/v1/models | grep -q '"id"'; then
  nohup ./launch_vllm_8002_dev13.sh > logs/vllm/serve_p1_27b.log 2>&1 &
fi
if ! curl -s -m 5 http://127.0.0.1:8140/v1/models | grep -q '"id"'; then
  nohup ./launch_vllm_llama70b_v4.sh > logs/vllm/serve_p1_70b.log 2>&1 &
fi

ready() { local url=$1 model=$2; for i in $(seq 1 120); do
  curl -s -m 6 "$url/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK\"}],\"max_tokens\":3}" 2>/dev/null \
    | grep -q '"content"' && return 0; sleep 15; done; return 1; }
ready http://127.0.0.1:8002/v1 Qwen3.8-27B || { echo SIM_NOT_READY; exit 1; }
echo "sim ready $(date +%H:%M)"
ready http://127.0.0.1:8140/v1 Llama-3.3-70B-Instruct || { echo 70B_NOT_READY; exit 1; }
echo "70b ready $(date +%H:%M)"

M=Llama-3.3-70B-Instruct
U=http://127.0.0.1:8140/v1
SIM="--sim-model Qwen3.8-27B --sim-base-url http://127.0.0.1:8002/v1"

run_arm() { # mode tag extra...
  local mode=$1 tag=$2; shift 2
  ./run_slice.sh "$M" "$U" 9830 "$tag" "$mode" "$@"
  echo "${tag} DONE $(date +%H:%M)"
  # backfill up to 2 passes
  for attempt in 1 2; do
    $PY - "$mode" "$tag" <<'PY'
import json,os,sys
mode,tag=sys.argv[1],sys.argv[2]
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
miss=[i for i in range(500) if i not in ok]
json.dump(miss, open(f'{ANN}/p1_missing_{tag}.json','w'))
print(len(miss))
PY
    n=$($PY -c "import json;print(len(json.load(open('$ANN/p1_missing_${tag}.json'))))" 2>/dev/null || echo 0)
    [ "$n" -eq 0 ] && { echo "${tag} complete"; return 0; }
    echo "${tag} missing $n, backfill $attempt $(date +%H:%M)"
    for w in 0 1 2 3; do
      $PY run_planner_tagged.py --worker $w --workers 4 --mode "$mode" --tag "$tag" \
        --port-base 9840 --base-url "$U" --model-name "$M" \
        --indices-file "$ANN/p1_missing_${tag}.json" "$@" >> "logs/arm_backfill_${mode}${tag}_w${w}.log" 2>&1 &
    done
    wait
  done
}

run_arm topk2 _l70fk2v $SIM
run_arm topk2 _l70fk2m --mask $SIM
run_arm topk  _l70fk5v $SIM
run_arm topk  _l70fk5m --mask $SIM

# score all four arms
for spec in "topk2 _l70fk2v" "topk2 _l70fk2m" "topk _l70fk5v" "topk _l70fk5m"; do
  set -- $spec; mode=$1; tag=$2
  out="topk2_${tag#_}_metrics.json"
  case "$mode" in topk) out="topk_${tag#_}_metrics.json";; esac
  inputs="$R/${mode}${tag}_outputs"
  out="$R/${mode}${tag}_metrics.json"
  if [ -s "$out" ]; then echo "have $out"; continue; fi
  $PY score_parallel.py --inputs "$inputs" --base-url http://127.0.0.1:8002/v1 --shards 8 \
    --out "$out" --tag "p1${tag}" >> "logs/score_p1${tag}.log" 2>&1
  [ -s "$out" ] && echo "scored $tag $(date +%H:%M)" || echo "FAIL score $tag"
done

$PY - <<'PY'
import json
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
for tag,f in [('fixed k2v','topk2_l70fk2v_metrics.json'),('fixed k2m','topk2_l70fk2m_metrics.json'),
              ('self  k2v','topk2_l70k2v_metrics.json'),('self  k2m','topk2_l70k2m_metrics.json'),
              ('fixed k5v','topk_l70fk5v_metrics.json'),('fixed k5m','topk_l70fk5m_metrics.json'),
              ('self  k5v','topk_l70k5v_metrics.json'),('self  k5m','topk_l70k5m_metrics.json')]:
    try:
        d=json.load(open(R+f))['reference_overlap_using_llm']['reference_overlap_using_llm']
        print(f'{tag}: {d:.2f}')
    except Exception as e:
        print(tag,'missing')
PY
echo "P1_ALL_DONE $(date +%H:%M)"
