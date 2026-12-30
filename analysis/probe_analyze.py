#!/usr/bin/env python3
"""Analyze the fixed-k A/B/C/D probe: next-hop hit, evidence acquisition, Match."""
import glob
import json
import os
import random
import re
import statistics
from collections import defaultdict

RUN = "/root/work/ICML2027/peoplejoin/runs/reactive_official"
ANN = "/root/work/ICML2027/analysis"
DATA = "/root/work/ICML2027/peoplejoin/peoplejoin/data/peoplejoin-qa"

probe = json.load(open(f"{ANN}/probe_tasks.json"))
by_did = {}
for p in probe:
    by_did.setdefault(p["datum_id"], {})[p["condition"]] = p

tenants = {}
for f in glob.glob(f"{DATA}/tenant_data_v2/*.json"):
    t = json.load(open(f))
    tenants["tenant_data_v2/" + os.path.basename(f)[:-5]] = t

full2id = {}
for tid, t in tenants.items():
    full2id[tid] = {u["full_name"]: u["user_id"] for u in t["users"]}


def contacts(path):
    out = []
    for line in open(path, errors="ignore"):
        m = re.match(r"Bot-to-([A-Z][^:]*[A-Za-z])", line)
        if m:
            name = m.group(1).strip()
            if name != "Alice Anastasiou" and (not out or out[-1] != name):
                out.append(name)
    seen = []
    for n in out:
        if n not in seen:
            seen.append(n)
    return seen


def analyze():
    rows = []
    for cond in ["A", "B", "C", "D", "W", "M", "H2"]:
        for path in glob.glob(f"{RUN}/topk2_r{cond}_outputs/*.conversation.txt"):
            did = os.path.basename(path).replace(".conversation.txt", "")
            entry = by_did.get(did, {}).get(cond)
            if not entry:
                continue
            tid = entry["tenant_id"]
            f2i = full2id.get(tid, {})
            seq = contacts(path)
            h1_full = next((n for n, i in f2i.items() if i == entry["h1"]), None)
            t_full = next((n for n, i in f2i.items() if i == entry["target"]), None)
            if not h1_full or not t_full:
                continue
            # next hop after h1
            nxt = None
            if h1_full in seq:
                k = seq.index(h1_full)
                if k + 1 < len(seq):
                    nxt = seq[k + 1]
            hit = 1 if nxt == t_full else 0
            contacted_t = 1 if t_full in seq else 0
            w_full = None
            if entry.get("wrong"):
                w_full = next((n for n, i in f2i.items() if i == entry["wrong"]), None)
            contacted_w = 1 if (w_full and w_full in seq) else 0
            rows.append({"did": did, "cond": cond, "hit": hit,
                         "contacted_t": contacted_t, "contacted_w": contacted_w,
                         "n_contacts": len([s for s in seq if s != "Alice Anastasiou"])})
    return rows


def main():
    rows = analyze()
    by = defaultdict(list)
    for r in rows:
        by[r["cond"]].append(r)
    print("cond n hit_rate contacted_t contacted_wrong mean_contacts")
    stats = {}
    for c in ["A", "B", "C", "D", "W", "M", "H2"]:
        rs = by[c]
        if not rs:
            continue
        hit = statistics.mean(r["hit"] for r in rs)
        ct = statistics.mean(r["contacted_t"] for r in rs)
        cw = statistics.mean(r["contacted_w"] for r in rs)
        nc = statistics.mean(r["n_contacts"] for r in rs)
        stats[c] = (hit, ct, nc, len(rs))
        print(f"{c} {len(rs)} {hit:.3f} {ct:.3f} {cw:.3f} {nc:.2f}")
    # paired by task: (C-D)-(A-B)
    def rate(c):
        return {r["did"]: r["hit"] for r in by[c]}
    if all(c in stats for c in "ABCD"):
        ra, rb, rc, rd = rate("A"), rate("B"), rate("C"), rate("D")
        ids = sorted(set(ra) & set(rb) & set(rc) & set(rd))
        vals = [((rc[i] - rd[i]) - (ra[i] - rb[i])) for i in ids]
        rng = random.Random(20261207)
        out = []
        for _ in range(3000):
            out.append(statistics.mean([vals[rng.randrange(len(vals))] for _ in vals]))
        out.sort()
        print(f"interaction (C-D)-(A-B) on next-hop hit: {statistics.mean(vals):+.3f} "
              f"[{out[75]:+.3f}, {out[2925]:+.3f}] n={len(ids)}")
    json.dump(rows, open(f"{ANN}/probe_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
