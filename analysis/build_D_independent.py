#!/usr/bin/env python3
import json,os,glob,random,hashlib,importlib.util,collections,shutil
from pathlib import Path
REPO=Path('/root/work/ICML2027/peoplejoin/peoplejoin')
DATA=REPO/'data/peoplejoin-qa'
RUN=Path('/root/work/ICML2027/peoplejoin/runs/reactive_official')
ANN=Path('/root/work/ICML2027/analysis')
SEED=20261222
man_path=RUN/'configs/planner_manifest.json'
man=json.loads(man_path.read_text())
used={m['tenant_id'] for m in man}
rows=[json.loads(l) for l in open(DATA/'test.jsonl')]
new=[r for r in rows if r['tenant_id'] not in used]
# eligibility by tenant
by=collections.defaultdict(list)
for r in new:
    tname=r['tenant_id'].split('/')[-1]
    tp=DATA/'tenant_data_v2'/f'{tname}.json'
    if not tp.exists(): continue
    t=json.loads(tp.read_text())
    users=[u['user_id'] for u in t['users'] if u['user_id']!='alice']
    own=t['user_id_to_table_names']
    need=set(r.get('table_names') or [])-set(own.get('alice',[]))
    if not need or len(users)<4: continue
    if not any(set(own.get(u,[])) & need for u in users): continue
    by[r['tenant_id']].append(r)
tenants=sorted(by)
assert len(tenants)==12, (len(tenants),tenants)
alloc={tid:(9 if i<4 else 8) for i,tid in enumerate(tenants)}
selected=[]
for tid in tenants:
    rr=sorted(by[tid],key=lambda x:x['datum_id'])
    random.Random(f'{SEED}:{tid}').shuffle(rr)
    selected.extend(rr[:alloc[tid]])
assert len(selected)==100
# role selection
def build_entry(r):
    tname=r['tenant_id'].split('/')[-1]
    t=json.loads((DATA/'tenant_data_v2'/f'{tname}.json').read_text())
    users=[u['user_id'] for u in t['users'] if u['user_id']!='alice']
    own=t['user_id_to_table_names']; need=set(r.get('table_names') or [])-set(own.get('alice',[]))
    holders=[u for u in users if set(own.get(u,[])) & need]
    target=sorted(holders,key=lambda u:(-len(set(own.get(u,[]))&need),u))[0]
    others=[u for u in users if u!=target]
    nohold=[u for u in others if not (set(own.get(u,[])) & need)]
    pool=nohold if len(nohold)>=3 else others
    rng=random.Random(f'{SEED}:{r["datum_id"]}:roles')
    cand=sorted(pool); rng.shuffle(cand)
    # ensure 3 distinct
    roles=[]
    for u in cand:
        if u not in roles: roles.append(u)
    for u in sorted(others):
        if len(roles)>=3: break
        if u not in roles: roles.append(u)
    if len(roles)<3: return None
    h1,filler,wrong=roles[:3]
    full={u['user_id']:u['full_name'] for u in t['users']}
    desc_map={}
    for uid in set(own)|set(t.get('user_id_to_descriptions',{})):
        desc=str(t.get('user_id_to_descriptions',{}).get(uid) or '').strip()
        if not desc:
            tabs=own.get(uid) or []
            desc=('The user handles '+', '.join(tabs)) if tabs else ''
        desc_map[uid]=desc[:240]
    referral=f"I don't have that. Please contact {full[target]}; they hold the relevant records."
    wrong_reply=f"I don't have that. Please contact {full[wrong]}; they hold the relevant records."
    base="I don't have that. Please contact a colleague; they hold relevant records."
    filler_reply=base+' '*max(1,len(referral)-len(base))
    return dict(datum_id=r['datum_id'],tenant_id=r['tenant_id'],question=r['question'],
                h1=h1,target=target,filler=filler,wrong=wrong,
                list_ids=[h1,filler],refers_target=True,desc_map=desc_map,
                referral_reply=referral,wrong_reply=wrong_reply,filler_reply=filler_reply)
base_entries=[build_entry(r) for r in selected]
assert all(base_entries)
# backup manifest once
bk=RUN/'backup_D'; bk.mkdir(exist_ok=True)
if not (bk/'planner_manifest.json').exists():
    shutil.copy(man_path,bk/'planner_manifest.json')
base_index=len(man)
assert base_index==565
# official configs
spec=importlib.util.spec_from_file_location('official_configs',REPO/'workspace/peoplejoin-qa/create_peoplejoinqa_configs.py')
o=importlib.util.module_from_spec(spec); spec.loader.exec_module(o); o.workspace_path=str(RUN)
written=set()
for n,(r,e) in enumerate(zip(selected,base_entries)):
    idx=base_index+n
    d=o.AsyncCollabSpider.from_dict(r)
    exp_path=RUN/f'planner_exp_configs/experiment_{idx}.json'
    o.create_experiment_file(d,str(exp_path),use_simple_cot=True,llm_model='gpt-4o-2024-05-13')
    agent_path=RUN/'planner_agent_configs'/f'agentconf_{d.tenant_id.split("/")[-1]}_planner.json'
    if d.tenant_id not in written and not agent_path.exists():
        o.create_agent_config_file(d.tenant_id,str(agent_path),use_simple_cot=True,llm_model='gpt-4o-2024-05-13')
        conf=json.load(open(agent_path)); conf['orchestrator_id']='event_scope_planner'; agent_path.write_text(json.dumps(conf,indent=4))
    written.add(d.tenant_id)
    conf=json.load(open(exp_path)); conf['agent_config_path']=str(agent_path); exp_path.write_text(json.dumps(conf,indent=4))
    man.append({'index':idx,'datum_id':d.datum_id,'tenant_id':d.tenant_id,'question':d.question,'reference_response':d.execution_result,'reference_people':d.reference_people})
man_path.write_text(json.dumps(man,indent=2))
# probes
for cond in ['none','correct','wrong']:
    arr=[]
    for r,e in zip(selected,base_entries):
        x=dict(e); x['condition']=f'D_{cond}'; x['name_kind']=cond
        x['injected_reply']=e['filler_reply'] if cond=='none' else (e['referral_reply'] if cond=='correct' else e['wrong_reply'])
        x['list_ids']=e['list_ids']; x['refers_target']=True
        arr.append(x)
    (ANN/f'probe_D_{cond}.json').write_text(json.dumps(arr,ensure_ascii=False,indent=1))
indices=list(range(base_index,base_index+100))
(ANN/'D_indices.json').write_text(json.dumps(indices))
print('selected',len(selected),'tenants',len(set(r['tenant_id'] for r in selected)),'base',base_index,'manifest',len(man))
print('alloc',collections.Counter(r['tenant_id'].split('/')[-1] for r in selected))
