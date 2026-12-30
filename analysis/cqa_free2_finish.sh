#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 90); do grep -q FREE2_DONE "$R/logs/cqa_free2.log" 2>/dev/null && break; sleep 60; done
echo "free2 arms done $(date +%H:%M)"
PY=/root/work/ICML2027/hiddenbench_env/bin/python
for cond in h5out_v h5out_m h5in_v h5in_m; do
  [ -s "$R/topk2_free2_${cond}_metrics.json" ] && continue
  $PY "$R/score_parallel.py" --inputs "$R/topk2_free2_${cond}_outputs" --base-url http://127.0.0.1:8002/v1 \
    --shards 4 --out "$R/topk2_free2_${cond}_metrics.json" --tag "fr2_${cond}" >> "$R/logs/score_free2_${cond}.log" 2>&1
  echo "scored $cond $(date +%H:%M)"
done
$PY - <<'PY'
import json, glob, os, re, statistics
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
DATA='/root/work/ICML2027/peoplejoin/peoplejoin/data/peoplejoin-qa'
man=json.load(open(R+'configs/planner_manifest.json'))
info={}
for m in man:
    if not m['datum_id'].startswith('cqa_h_'): continue
    t=json.load(open(f"{DATA}/{m['tenant_id']}.json"))
    info[m['datum_id']]={u['user_id']:u['full_name'] for u in t['users']}['h_b']
res={}
for cond in ['h5out_v','h5out_m','h5in_v','h5in_m']:
    hits=0; n=0
    for p in glob.glob(R+f'topk2_free2_{cond}_outputs/*.conversation.txt'):
        did=os.path.basename(p).replace('.conversation.txt','')
        if did not in info: continue
        seen=[]
        for l in open(p,errors='ignore'):
            m=re.match(r'Bot-to-([A-Z][^:]*[A-Za-z])',l)
            if m:
                x=m.group(1).strip()
                if x!='Alice Anastasiou' and x not in seen: seen.append(x)
        n+=1; hits+= 1 if info[did] in seen else 0
    m=json.load(open(R+f'topk2_free2_{cond}_metrics.json'))['reference_overlap_using_llm_raw']
    res[cond]=(hits/n if n else 0, statistics.mean(m.values()) if m else 0, n)
    print(cond,'n',n,'target',round(res[cond][0],2),'match',round(res[cond][1],2))
A,B,C,D=[res[c][0] for c in ['h5out_v','h5out_m','h5in_v','h5in_m']]
print('D5out %.2f D5in %.2f J %.2f'%(A-B,C-D,(A-B)-(C-D)))
PY
echo FREE2_SCORED
