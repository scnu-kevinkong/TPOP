#!/usr/bin/env python3
"""Summarize O subtypes and no_h1 tasks from data/o_action_rows.csv and data/no_h1_tasks.csv."""
import csv, collections
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'data'
rows=list(csv.DictReader(open(D/'o_action_rows.csv')))
agg=collections.defaultdict(lambda: collections.Counter())
for r in rows: agg[(r['dataset'],r['model'])][r['o_subtype']]+=1
print('### O-subtype audit')
for (ds,mk),c in sorted(agg.items()):
    print(f'{ds:10s} {mk:6s} O={sum(c.values()):4d} ' + ', '.join(f'{k}={v}' for k,v in sorted(c.items())))
noh=list(csv.DictReader(open(D/'no_h1_tasks.csv')))
print(f'\nno_h1_reply unique tasks: {len(noh)}; Unanswerable={sum(1 for r in noh if r["unanswerable"]=="yes")}')
for r in noh: print(r['datum_id'], r['tenant_id'], 'Unanswerable='+r['unanswerable'])
