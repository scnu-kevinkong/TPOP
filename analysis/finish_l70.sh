#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 120); do n=$(ls "$R"/topk_l70k5m_outputs/*.conversation.txt 2>/dev/null | wc -l); [ "$n" -ge 500 ] && break; sleep 60; done
echo "missing run done $(date +%H:%M)"
# stop 70B
for p in $(pgrep -f "Llama-3.3-70[B]"); do pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null; done
sleep 10
for p in $(pgrep -f "Llama-3.3-70[B]"); do kill -KILL "$p" 2>/dev/null; done
echo "70B stopped $(date +%H:%M)"
# start 27B judge on 0,1
cd "$R"; nohup ./launch_vllm_8002_dev01.sh > logs/vllm/serve_8002_y.log 2>&1 &
ok() { curl -s -m 5 http://127.0.0.1:8002/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Say OK"}],"max_tokens":3}' 2>/dev/null | grep -q '"content"'; }
for i in $(seq 1 60); do ok && break; sleep 20; done
ok || { echo "JUDGE NOT READY"; exit 1; }
echo "judge ready $(date +%H:%M)"
# build new95 dir
PY=/root/work/ICML2027/hiddenbench_env/bin/python
$PY - <<'PY'
import json, os, shutil
R='/root/work/ICML2027/peoplejoin/runs/reactive_official'
ids=json.load(open('/root/work/ICML2027/analysis/missing_l70k5m_indices.json'))
man=json.load(open(R+'/configs/planner_manifest.json'))
dids=[man[i]['datum_id'] for i in ids]
dst='/tmp/new95'
shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
n=0
for d in dids:
    for suf in ('.datum.json','.conversation.txt'):
        src=f'{R}/topk_l70k5m_outputs/{d}{suf}'
        if os.path.exists(src):
            os.symlink(src, f'{dst}/{d}{suf}'); n+=1
print('linked', n, 'files for', len(dids), 'datums')
PY
$PY "$R/score_parallel.py" --inputs /tmp/new95 --base-url http://127.0.0.1:8002/v1 \
  --shards 4 --out /tmp/new95_metrics.json --tag new95 >> "$R/logs/score_new95.log" 2>&1
echo "scored new95 $(date +%H:%M)"
$PY - <<'PY'
import json
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
old=json.load(open(R+'topk_l70k5m_metrics.json'))
new=json.load(open('/tmp/new95_metrics.json'))
raw=dict(old['reference_overlap_using_llm_raw'])
raw.update(new['reference_overlap_using_llm_raw'])
merged={"reference_overlap_using_llm_raw": raw,
        "reference_overlap_using_llm": {"reference_overlap_using_llm": sum(raw.values())/len(raw),
                                        "reference_overlap_using_llm_count": len(raw)}}
json.dump(merged, open(R+'topk_l70k5m_metrics_500.json','w'), indent=1)
print('merged n', len(raw), 'mean', round(merged['reference_overlap_using_llm']['reference_overlap_using_llm'],2))
PY
echo "L70_FINISHED $(date +%H:%M)"
