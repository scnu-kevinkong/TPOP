#!/usr/bin/env bash
set -uo pipefail
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
ANN=/root/work/ICML2027/analysis
PY=/root/work/ICML2027/hiddenbench_env/bin/python
cd "$R"
for i in $(seq 1 240); do grep -q GLM_ALL_DONE logs/glm_driver.log 2>/dev/null && break; sleep 30; done
echo "glm driver done $(date +%H:%M)"
# build clean input dirs for the 4 A arms using redirection indices only
$PY - <<'PY'
import json,os,shutil
R='/root/work/ICML2027/peoplejoin/runs/reactive_official'
ANN='/root/work/ICML2027/analysis'
man=json.load(open(f'{R}/configs/planner_manifest.json'))
byidx={m['index']:m['datum_id'] for m in man}
red=json.load(open(f'{ANN}/redirection_100_indices.json'))
for outname,inp in [('topk2_glm54k2v_inputs','topk2_glmk2v_outputs'),
                    ('topk2_glm54k2m_inputs','topk2_glmk2m_outputs'),
                    ('topk_glm54k5v_inputs','topk_glmk5v_outputs'),
                    ('topk_glm54k5m_inputs','topk_glmk5m_outputs')]:
    dstdir=f'{R}/{outname}'
    if os.path.isdir(dstdir): shutil.rmtree(dstdir)
    os.makedirs(dstdir,exist_ok=True)
    n=0
    for idx in red:
        did=byidx[idx]
        for suf in ('.datum.json','.conversation.txt'):
            src=f'{R}/{inp}/{did}{suf}'
            if os.path.exists(src):
                os.link(src, f'{dstdir}/{did}{suf}'); n+=1
    print(outname,'linked',n)
PY
for spec in "topk2_glm54k2v_inputs topk2_glm54k2v_metrics.json g54k2v" \
            "topk2_glm54k2m_inputs topk2_glm54k2m_metrics.json g54k2m" \
            "topk_glm54k5v_inputs topk_glm54k5v_metrics.json g54k5v" \
            "topk_glm54k5m_inputs topk_glm54k5m_metrics.json g54k5m"; do
  set -- $spec
  $PY score_parallel.py --inputs "$R/$1" --base-url http://127.0.0.1:8003/v1 --shards 8 \
    --out "$R/$2" --tag "$3" >> "logs/score_$3.log" 2>&1
  echo "scored $1 -> $2 $(date +%H:%M)"
done
# ensure probe metrics exist (driver should have made them)
for cond in A W M G1 G2 G3 G4; do
  out="$R/topk2_glmp${cond}_metrics.json"
  [ -s "$out" ] && continue
  $PY score_parallel.py --inputs "$R/topk2_glmp${cond}_outputs" --base-url http://127.0.0.1:8003/v1 --shards 8 \
    --out "$out" --tag "glmp${cond}" >> "logs/score_glmp${cond}.log" 2>&1
  echo "scored probe $cond $(date +%H:%M)"
done
echo "GLM_FIX_DONE $(date +%H:%M)"
