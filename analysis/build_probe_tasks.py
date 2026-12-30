#!/usr/bin/env python3
"""Build probe_tasks.json for the fixed-k A/B/C/D referral intervention.

Source: first parseable referral in the k=2 visible transcripts.
For each task: h1 = referrer, t = referred target.
Conditions:
  A in-list  + referral,  B in-list  + filler,
  C out-list + referral,  D out-list + filler.
in-list  = [h1, t]
out-list = [h1, filler]  (filler holds none of the needed tables when possible)
"""
import glob
import json
import os
import random
import re

RUN = "/root/work/ICML2027/peoplejoin/runs/reactive_official"
DATA = "/root/work/ICML2027/peoplejoin/peoplejoin/data/peoplejoin-qa"
OUT = "/root/work/ICML2027/analysis/probe_tasks.json"
SEED = 20261207

man = {m["datum_id"]: m for m in json.load(open(f"{RUN}/configs/planner_manifest.json"))}
datum = {}
for line in open(f"{DATA}/test.jsonl"):
    d = json.loads(line)
    datum[d["datum_id"]] = d

tenants = {}
for f in glob.glob(f"{DATA}/tenant_data_v2/*.json"):
    t = json.load(open(f))
    tid = "tenant_data_v2/" + os.path.basename(f)[:-5]
    tenants[tid] = t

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
            return names.get(who), names[hit[0]], content
    return None


rows = []
rng = random.Random(SEED)
for path in sorted(glob.glob(f"{RUN}/topk2_full_outputs/*.conversation.txt")):
    did = os.path.basename(path).replace(".conversation.txt", "")
    m = man.get(did)
    if not m:
        continue
    tenant = tenants.get(m["tenant_id"])
    d = datum.get(did)
    if not tenant or not d:
        continue
    fr = first_referral(path, tenant)
    if not fr:
        continue
    h1, t, content = fr
    if not h1 or not t or h1 == t:
        continue
    tabs = set(d.get("table_names", []))
    own = tenant["user_id_to_table_names"]
    alice_tabs = set(own.get("alice", []))
    need = tabs - alice_tabs
    if not need:
        continue
    if not (set(own.get(t, [])) & need):
        continue  # target must hold at least one missing table
    users = [u["user_id"] for u in tenant["users"] if u["user_id"] != "alice"]
    fillers = [u for u in users if u not in (h1, t) and not (set(own.get(u, [])) & need)]
    if not fillers:
        continue
    filler = fillers[rng.randrange(len(fillers))]
    full = {u["user_id"]: u["full_name"] for u in tenant["users"]}
    # two-hop chain (P1-3): h1 -> h2 -> target
    mid = [u for u in users if u not in (h1, t) and (set(own.get(u, [])) & need)]
    if not mid:
        mid = [u for u in users if u not in (h1, t)]
    h2 = mid[0] if mid else None
    # wrong-name and description-only variants (P0-5)
    wrongs = [u for u in users if u not in (h1, t)]
    wrong = wrongs[rng.randrange(len(wrongs))] if wrongs else None
    t_tabs = [tb for tb in own.get(t, []) if tb in need]
    topic = t_tabs[0] if t_tabs else (list(need)[0] if need else "records")
    desc_map = {}
    for uid in set(tenant.get("user_id_to_table_names", {})) | set(tenant.get("user_id_to_descriptions", {})):
        desc = str(tenant["user_id_to_descriptions"].get(uid) or "").strip()
        if not desc:
            tabs = tenant.get("user_id_to_table_names", {}).get(uid) or []
            desc = ("The user handles " + ", ".join(tabs)) if tabs else ""
        desc_map[uid] = desc[:240]
    rows.append({
        "datum_id": did, "tenant_id": m["tenant_id"], "question": m["question"],
        "h1": h1, "target": t, "filler": filler,
        "list_in": [h1, t], "list_out": [h1, filler],
        "referral_reply": f"I don't have that. Please contact {full[t]}; they hold the relevant records.",
        "filler_reply": None,
        "wrong": wrong,
        "wrong_reply": (f"I don't have that. Please contact {full[wrong]}; they hold the relevant records."
                        if wrong else None),
        "desc_reply": f"I don't have that. Please contact the colleague who handles {topic}.",
        "desc_map": desc_map,
        "clarify_reply": f"Sorry for being vague---it's {full[t]}; they handle {topic}.",
        "grounded_reply": "I don't have that. You should ask the colleague who coordinated Tuesday's handover.",
        "h2": h2,
        "hop1_reply": (f"I don't have that. Please contact {full[h2]}; they may know who holds it."
                       if h2 else None),
        "hop2_reply": (f"I don't have that either. Please contact {full[t]}; they hold the records."
                       if h2 else None),
    })

# length-match the filler to the referral (pad with spaces)
for r in rows:
    if r.get("wrong_reply"):
        base_w = r["wrong_reply"]
        r["wrong_reply"] = base_w
    r["desc_reply"] = r["desc_reply"]
for r in rows:
    target_len = len(r["referral_reply"])
    base = "I don't have that. Please contact a colleague; they hold relevant records."
    r["filler_reply"] = base + " " * max(1, target_len - len(base))

# balance conditions: A-D plus wrong-name (W) and description-only (M)
out = []
for r in rows:
    for cond in ["A", "B", "C", "D", "W", "M", "H2", "O", "O0", "G1", "G2", "G3", "G4"]:
        e = dict(r)
        e["condition"] = cond
        e["list_ids"] = r["list_in"] if cond in ("A", "B") else r["list_out"]
        if cond in ("A", "C"):
            e["injected_reply"] = r["referral_reply"]
        elif cond == "W":
            e["injected_reply"] = r["wrong_reply"] or r["filler_reply"]
        elif cond == "M":
            e["injected_reply"] = r["desc_reply"]
        else:
            e["injected_reply"] = r["filler_reply"]
        if cond in ("G1", "G2", "G3", "G4"):
            cue = cond in ("G1", "G2")
            grounded = cond in ("G1", "G3")
            dm2 = dict(r["desc_map"])
            tt = r["target"]
            if cue:
                dm2[tt] = (dm2.get(tt, "") + " The user coordinated Tuesday's handover.").strip()
            e["desc_map"] = dm2
            e["injected_reply"] = (r["grounded_reply"] if grounded else r["filler_reply"])
            e["list_ids"] = [r["h1"], r["filler"]]
        if cond in ("O", "O0"):
            e["list_ids"] = [r["h1"], r["filler"], r["target"]]
            e["injected_reply"] = r["referral_reply"] if cond == "O" else r["filler_reply"]
            e["refers_target"] = cond == "O"
        if cond == "H2":
            e["injected_reply"] = r["hop1_reply"] or r["filler_reply"]
            e["injected_reply2"] = r["hop2_reply"] or r["filler_reply"]
            e["second_sender"] = r["h2"]
            e["list_ids"] = [r["h1"], r["h2"]] if r["h2"] else r["list_out"]
        e["refers_target"] = cond in ("A", "C")
        out.append(e)

json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(f"tasks={len(rows)} episodes={len(out)} -> {OUT}")
print("reply length diff:", len(rows[0]["referral_reply"]) - len(rows[0]["filler_reply"]))
