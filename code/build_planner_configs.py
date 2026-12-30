import importlib.util, json
from pathlib import Path
REPO=Path('/root/work/ICML2027/peoplejoin/peoplejoin'); RUN=Path('/root/work/ICML2027/peoplejoin/runs/reactive_official')
spec=importlib.util.spec_from_file_location('official_configs', REPO/'workspace/peoplejoin-qa/create_peoplejoinqa_configs.py')
o=importlib.util.module_from_spec(spec); spec.loader.exec_module(o); o.workspace_path=str(RUN)
rows={json.loads(l)['datum_id']: json.loads(l) for l in open(REPO/'data/peoplejoin-qa/test.jsonl')}
selected=[]
for line in open(REPO/'workspace/peoplejoin-qa/experiments/selected_data.txt'):
    if line.startswith('datum_id'): continue
    datum_id, tenant_id=[x.strip() for x in line.split(',',1)]
    d=rows[datum_id]; assert d['tenant_id']==tenant_id
    selected.append(o.AsyncCollabSpider.from_dict(d))
assert len(selected)==500
written=set(); manifest=[]
for i,d in enumerate(selected):
    exp_path=RUN/f'planner_exp_configs/experiment_{i}.json'
    o.create_experiment_file(d,str(exp_path),use_simple_cot=True,llm_model='gpt-4o-2024-05-13')
    agent_path=RUN/'planner_agent_configs'/f'agentconf_{d.tenant_id.split("/")[-1]}_planner.json'
    if d.tenant_id not in written:
        o.create_agent_config_file(d.tenant_id,str(agent_path),use_simple_cot=True,llm_model='gpt-4o-2024-05-13')
        conf=json.load(open(agent_path)); conf['orchestrator_id']='event_scope_planner'
        Path(agent_path).write_text(json.dumps(conf,indent=4)); written.add(d.tenant_id)
    conf=json.load(open(exp_path)); conf['agent_config_path']=str(agent_path)
    Path(exp_path).write_text(json.dumps(conf,indent=4))
    manifest.append({'index':i,'datum_id':d.datum_id,'tenant_id':d.tenant_id,'question':d.question,'reference_response':d.execution_result,'reference_people':d.reference_people})
(RUN/'configs/planner_manifest.json').write_text(json.dumps(manifest,indent=2))
print(len(manifest),len(written))
