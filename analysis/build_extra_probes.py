#!/usr/bin/env python3
"""Build the 42 extra probe tasks (99 parseable referrals minus the original 57).

Same construction as build_probe_tasks.py except that tasks without a
table-free filler are kept: the filler is then any non-target colleague.
"""
import glob
import hashlib
import json
import os
import random
import re
from pathlib import Path

RUN = "/root/work/ICML2027/peoplejoin/runs/reactive_official"
DATA = "/root/work/ICML2027/peoplejoin/peoplejoin/data/peoplejoin-qa"
ANN = "/root/work/ICML2027/analysis"
SEED = 20261214

man = {m["datum_id"]: m for m in json.load(open(f"{RUN}/configs/planner_manifest.json"))}
datum = {}
for line in open(f"{DATA}/test.jsonl"):
    d = json.loads(line)
    datum[d["datum_id"]] = d
tenants = {}
for f in glob.glob(f"{DATA}/tenant_data_v2/*.json"):
    t = json.load(open(f))
    tenants["tenant_data_v2/" + os.path.basename(f)[:-5]] = t

REFERRAL = re.compile(r"suggest|contact|reach out|talk to|speak with", re.I)


def first_referral(path, tenant):
    names = {u["full_name"]: u["user_id"] for u in tenant["users"]}
    for line in open(path, errors="ignore"):
        m = re.match(r"([A-Z][^:]{2,40})-to-Bot: (.*)", line)
        if not m:
            continue
        who, content = m.group(1).strip(), m.group(2)
        if not REFERRAL.search(content):
            continue
        hit = [n for n in names if n in content and n != who]
        if hit:
            return names.get(who), names[hit[0]]
    return None


def build_rows():
    rng = random.Random(SEED)
    rows = []
    for path in sorted(glob.glob(f"{RUN}/topk2_full_outputs/*.conversation.txt")):
        did = os.path.basename(path).replace(".conversation.txt", "")
        m = man.get(did)
        tenant = tenants.get(m["tenant_id"]) if m else None
        d = datum.get(did)
        if not (tenant and d):
            continue
        fr = first_referral(path, tenant)
        if not fr:
            continue
        h1, t = fr
        if not h1 or not t or h1 == t:
            continue
        tabs = set(d.get("table_names", []))
        own = tenant["user_id_to_table_names"]
        need = tabs - set(own.get("alice", []))
        if not need or not (set(own.get(t, [])) & need):
            continue
        users = [u["user_id"] for u in tenant["users"] if u["user_id"] != "alice"]
        fillers = [u for u in users if u not in (h1, t) and not (set(own.get(u, [])) & need)]
        if not fillers:
            fillers = [u for u in users if u not in (h1, t)]
        if not fillers:
            continue
        filler = fillers[rng.randrange(len(fillers))]
        full = {u["user_id"]: u["full_name"] for u in tenant["users"]}
        wrongs = [u for u in users if u not in (h1, t)]
        wrong = wrongs[rng.randrange(len(wrongs))] if wrongs else None
        t_tabs = [tb for tb in own.get(t, []) if tb in need]
        topic = t_tabs[0] if t_tabs else (list(need)[0] if need else "records")
        desc_map = {}
        for uid in set(own) | set(tenant.get("user_id_to_descriptions", {})):
            desc = str(tenant["user_id_to_descriptions"].get(uid) or "").strip()
            if not desc:
                tabs_u = own.get(uid) or []
                desc = ("The user handles " + ", ".join(tabs_u)) if tabs_u else ""
            desc_map[uid] = desc[:240]
        base = "I don't have that. Please contact a colleague; they hold relevant records."
        rows.append({
            "datum_id": did, "tenant_id": m["tenant_id"], "question": m["question"],
            "h1": h1, "target": t, "filler": filler,
            "list_in": [h1, t], "list_out": [h1, filler],
            "referral_reply": f"I don't have that. Please contact {full[t]}; they hold the relevant records.",
            "filler_reply": base,
            "wrong": wrong,
            "wrong_reply": (f"I don't have that. Please contact {full[wrong]}; they hold the relevant records."
                            if wrong else base),
            "desc_reply": f"I don't have that. Please contact the colleague who handles {topic}.",
            "desc_map": desc_map,
            "clarify_reply": f"Sorry for being vague---it's {full[t]}; they handle {topic}.",
            "grounded_reply": "I don't have that. You should ask the colleague who coordinated Tuesday's handover.",
            "h2": None,
            "hop1_reply": None,
            "hop2_reply": None,
            "index": m["index"],
        })
    return rows


def main():
    old = {e["datum_id"] for e in json.load(open(f"{ANN}/probe_c0.5.json"))}
    rows = build_rows()
    extra = [r for r in rows if r["datum_id"] not in old]
    print("all", len(rows), "old", len(old), "extra", len(extra))
    json.dump(extra, open(f"{ANN}/probe_extra_base.json", "w"), indent=1, ensure_ascii=False)
    json.dump([r["index"] for r in extra], open(f"{ANN}/extra_indices.json", "w"))
    for c in ["0.0", "0.5"]:
        cf = float(c)
        out = []
        for r in extra:
            e = dict(r)
            e["condition"] = "C"
            e["list_ids"] = r["list_out"]
            h = int(hashlib.md5(f"{r['datum_id']}|{c}".encode()).hexdigest(), 16) % 1000
            if cf == 0.0:
                kind = "none"
                e["injected_reply"] = r["filler_reply"]
            elif h < int(cf * 1000):
                kind = "correct"
                e["injected_reply"] = r["referral_reply"]
            else:
                kind = "wrong"
                e["injected_reply"] = r["wrong_reply"]
                e["wrong"] = r["wrong"]
            e["name_kind"] = kind
            e["refers_target"] = kind == "correct"
            out.append(e)
        json.dump(out, open(f"{ANN}/probe_extra_c{c}.json", "w"), indent=1, ensure_ascii=False)
        from collections import Counter
        print(c, Counter(e["name_kind"] for e in out))


if __name__ == "__main__":
    main()
