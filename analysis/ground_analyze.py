import json, glob, os, re, random, statistics
from collections import defaultdict
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
probe={}
for p in json.load(open('/root/work/ICML2027/analysis/probe_tasks.json')):
    probe.setdefault(p['condition'],{})[p['datum_id']]=p
def contacts(path):
    seen=[]
    for l in open(path,errors='ignore'):
        m=re.match(r'Bot-to-([A-Z][^:]*[A-Za-z])',l)
        if m:
            n=m.group(1).strip()
            if n!='Alice Anastasiou' and n not in seen: seen.append(n)
    return seen
hits={}
for c in ['G1','G2','G3','G4']:
    tag=c.lower(); rows=[]
    for path in glob.glob(R+f'topk2_{tag}_outputs/*.conversation.txt'):
        did=os.path.basename(path).replace('.conversation.txt','')
        e=probe[c].get(did)
        if not e: continue
        seq=contacts(path)
        firsts={x.split()[0].lower() for x in seq}
        rows.append((did, 1 if e['target'].lower() in firsts else 0, len(seq)))
    hits[c]=rows
    n=len(rows); rate=sum(r[1] for r in rows)/n if n else 0
    print(f"{c}: n={n} target={rate:.3f} contacts={sum(r[2] for r in rows)/n if n else 0:.2f}")
a=sum(r[1] for r in hits['G1'])/len(hits['G1']); b=sum(r[1] for r in hits['G2'])/len(hits['G2'])
c=sum(r[1] for r in hits['G3'])/len(hits['G3']); d=sum(r[1] for r in hits['G4'])/len(hits['G4'])
print(f"interaction (G1-G2)-(G3-G4) = {(a-b)-(c-d):+.3f}")
