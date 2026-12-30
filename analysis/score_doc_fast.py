import json,os,re,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
D='/root/work/ICML2027/peoplejoin/runs/doc_creation'
DATA='/root/work/ICML2027/peoplejoin/peoplejoin/data/peoplejoin-doc-creation'
man={m['datum_id']:m for m in json.load(open(f'{D}/configs/planner_manifest.json'))}
SC={json.loads(l)['datum_id']:json.loads(l) for l in open(f'{DATA}/test.scenario.jsonl')}
servers=['http://127.0.0.1:8002/v1','http://127.0.0.1:8003/v1','http://127.0.0.1:8004/v1']
def parse_datum(did,path):
    d=json.load(open(path))
    primary=d['primary']['person_id']
    bot=[m for m in d['sent_messages'] if 'owner' in m.get('sender',{})]
    contacts=[]
    for m in bot:
        rid=m['recipient'].get('person_id')
        if rid!=primary and rid not in contacts: contacts.append(rid)
    ans=[m['content'].strip() for m in bot if m['recipient'].get('person_id')==primary
         and m['content'].strip() and not m['content'].strip().startswith('Hello') and m['content'].strip()!='Session completed.']
    return (ans[-1] if ans else ''), contacts
def judge(topic,ref,cand,idx):
    prompt=("You are evaluating a summary against a reference summary of the same news topic.\n"
            f"Topic: {topic}\n\nReference summary:\n{ref}\n\nCandidate summary:\n{cand}\n\n"
            "Score how completely the candidate covers the key facts of the reference:\n"
            "2 = covers most key facts, no major errors\n"
            "1 = covers some key facts, or minor omissions/errors\n"
            "0 = misses key facts or contradicts the reference\n"
            "Answer with a single digit only (0, 1, or 2). Do not explain.")
    body=json.dumps({'model':'Qwen3.8-27B','messages':[{'role':'user','content':prompt}],'max_tokens':8,'temperature':0}).encode()
    last=''
    for attempt in range(2):
        try:
            req=urllib.request.Request(servers[(idx+attempt)%3]+'/chat/completions', data=body, headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req, timeout=120) as r:
                resp=json.load(r)
            txt=resp['choices'][0]['message'].get('content') or ''
            m=re.search(r'score\s*[:：]\s*([0-2])\b',txt) or re.search(r'^\s*([0-2])\b',txt) or re.search(r'\b([0-2])\b',txt)
            if m: return float(m.group(1))*50.0, txt[:120]
            last=txt
        except Exception as e:
            last=f'ERR {e}'
    return None, last
arms=[('topk2','_doc_vis2'),('topk','_doc_vis5'),('topk2','_doc_opq2'),('topk','_doc_opq5')]
allres={}
for mode,tag in arms:
    d=f'{D}/{mode}{tag}_outputs'
    items=[]
    for did,meta in man.items():
        dp=f'{d}/{did}.datum.json'
        if not os.path.exists(dp): continue
        cand,cont=parse_datum(did,dp)
        ref=meta.get('gold_summary') or meta.get('reference_response') or SC[did]['gold_summary']
        items.append((did,cand,cont,ref))
    def work(arg):
        i,(did,cand,cont,ref)=arg
        meta=man[did]; score,raw=judge(meta.get('summary_prompt',''),ref,cand,i)
        return did,score,raw,cont,cand
    t0=time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        out=list(ex.map(work, list(enumerate(items))))
    scores=[o[1] for o in out if o[1] is not None]
    per=[]; holder_hit=0; contact_counts=[]
    for did,score,raw,cont,cand in out:
        meta=man[did]
        hs=set(meta['reference_people'])
        hit=any(c in hs for c in cont)
        holder_hit+=hit; contact_counts.append(len(cont))
        per.append({'datum_id':did,'score':score,'raw':raw,'contacts':len(cont),'contacted':cont,
                    'holder_hit':hit,'candidate':cand[:400]})
    summary={'summary_quality': sum(scores)/len(scores) if scores else 0.0,
             'summary_quality_count':len(scores),'missing':len(items)-len(scores),
             'mean_contacts': sum(contact_counts)/len(contact_counts) if contact_counts else 0,
             'holder_hit_rate': holder_hit/len(items) if items else 0,
             'holder_hits':holder_hit}
    json.dump(summary, open(f'{D}/{mode}{tag}_metrics.json','w'), indent=2)
    json.dump(per, open(f'{D}/{mode}{tag}_summary_scores.json','w'), indent=1)
    allres[tag]=summary
    print(tag, summary, 'elapsed', round(time.time()-t0,1), flush=True)
json.dump(allres, open(f'{D}/doc_summary_all.json','w'), indent=2)
