#!/usr/bin/env bash
R=/root/work/ICML2027/peoplejoin/runs/reactive_official
for i in $(seq 1 60); do [ -s "$R/new95_metrics.json" ] && break; sleep 30; done
/root/work/ICML2027/hiddenbench_env/bin/python - <<'PY'
import json, random, statistics
from collections import defaultdict
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
old=json.load(open(R+'topk_l70k5m_metrics.json'))['reference_overlap_using_llm_raw']
new=json.load(open(R+'new95_metrics.json'))['reference_overlap_using_llm_raw']
raw=dict(old); raw.update(new)
json.dump({"reference_overlap_using_llm_raw": raw}, open(R+'topk_l70k5m_metrics_500.json','w'), indent=1)
print('merged n', len(raw), 'mean', round(statistics.mean(raw.values()),2))
# triple interaction on 500
attrs={}; tenant={}
for line in open('/root/work/ICML2027/peoplejoin/peoplejoin/data/peoplejoin-qa/test.jsonl'):
    d=json.loads(line); attrs[d['datum_id']]=d.get('datum_attributes',{}); tenant[d['datum_id']]=d['tenant_id']
def r(f): return json.load(open(R+f))['reference_overlap_using_llm_raw']
v2,m2,v5,m5=[r(f) for f in ['topk2_l70k2v_metrics.json','topk2_l70k2m_metrics.json','topk_l70k5v_metrics.json','topk_l70k5m_metrics_500.json']]
ids=sorted(set(v2)&set(m2)&set(v5)&set(m5))
red=[i for i in ids if attrs[i].get('datum_requires_redirection_handling')]
rest=[i for i in ids if i not in set(red)]
def d(sel): return statistics.mean((v2[i]-m2[i])-(v5[i]-m5[i]) for i in sel)
print('n',len(ids),'redir',len(red),'D',round(d(ids),2),'D_red',round(d(red),2),'D_rest',round(d(rest),2),'T',round(d(red)-d(rest),2))
PY
echo MERGED
