#!/usr/bin/env python3
"""Build a ConcurrentQA pilot in the PeopleJoin harness format (tenants, configs, manifest, datums)."""
import json
import os
import random
import shutil
import sys
from pathlib import Path

REPO = Path("/root/work/ICML2027/peoplejoin/peoplejoin")
RUN = Path("/root/work/ICML2027/peoplejoin/runs/reactive_official")
DATA = REPO / "data/peoplejoin-qa"
KIT = Path("/tmp/kit")

N_CANDIDATES = 8
rng = random.Random(20261213)

recs = {json.loads(l)["_id"]: json.loads(l) for l in open("/tmp/CQA_dev_all.json")}
pilot = list(json.load(open("/tmp/kit/pilot32.json"))) if Path("/tmp/kit/pilot32.json").exists() else None
if pilot is None:
    import csv
    pilot = list(csv.DictReader(open(KIT / "pilot32.csv")))

limit = int(sys.argv[1]) if len(sys.argv) > 1 else 1

# backups
for f in ["configs/planner_manifest.json", "data/peoplejoin-qa/test.jsonl"]:
    src = RUN / f if (RUN / f).exists() else REPO / f
# datum file lives in REPO
test_path = DATA / "test.jsonl"
man_path = RUN / "configs/planner_manifest.json"
if not (RUN / "backup_cqa").exists():
    (RUN / "backup_cqa").mkdir()
    shutil.copy(test_path, RUN / "backup_cqa/test.jsonl")
    shutil.copy(man_path, RUN / "backup_cqa/planner_manifest.json")

datum_lines = test_path.read_text().strip().splitlines()
manifest = json.loads(man_path.read_text())
base_index = len(manifest)
done_ids = {m["datum_id"] for m in manifest}

names = ["Alice Anastasiou", "Eden Berhe", "Valarie Bargas", "Irena Jovanovic", "Gorosti Egiagarai",
         "Harpreet Thapar", "Sylvie Rocher", "Tulga Bat-Erdene", "Cassie Hicks"]

for n, row in enumerate(pilot[:limit]):
    tid = row["task_id"]
    rec = recs[tid]
    tenant_id = f"tenant_data_v2/cqa_{n}"
    datum_id = f"cqa_{n}"
    if datum_id in done_ids:
        print("skip", datum_id)
        continue
    sp = rec["sp"]
    a = next(s for s in sp if s["title"] == row["passage_a"])
    b = next(s for s in sp if s["title"] == row["passage_b"])
    others = [r for r in recs.values() if r["_id"] not in (tid,)]
    rng.shuffle(others)
    users, docs, descs, tables = [], {}, {}, {}
    holders = [
        ("h_a", names[1], a),
        ("h_b", names[2], b),
    ]
    for i in range(N_CANDIDATES - 2):
        src = others[i]["sp"][0]
        holders.append((f"d{i}", names[3 + i % (len(names) - 3)], src))
    for uid, full, para in holders:
        users.append({"user_id": uid, "full_name": full, "email": f"{uid}@company.com"})
        docs[uid] = [{"url": "", "title": para["title"], "content": " ".join(para["sents"])}]
        descs[uid] = "The user might have information about the topics discussed in their documents."
        tables[uid] = ["email"]
    users.insert(0, {"user_id": "alice", "full_name": names[0], "email": "alice@company.com"})
    docs["alice"] = []
    descs["alice"] = "Alice is an employee at Company."
    tables["alice"] = []
    tenant = {
        "tenant_id": tenant_id.split("/")[-1],
        "primary_user": "alice",
        "users": users,
        "user_id_to_documents": docs,
        "user_id_to_descriptions": descs,
        "user_id_to_table_names": tables,
        "user_id_to_descriptions_templated": descs,
        "user_id_to_descriptions_lowprecision": descs,
        "user_id_to_descriptions_lowprecision_templated": descs,
    }
    (DATA / "tenant_data_v2" / f"cqa_{n}.json").write_text(json.dumps(tenant, ensure_ascii=False, indent=1))

    alice_desc = (f"Alice Anastasiou is an employee at Company. She is interested in knowing "
                  f"{rec['question']} which may be available in her documents or notes or Agent "
                  f"might have to reach out to other people. When Agent initates interaction, start "
                  f"with '{rec['question']}'.")
    participants = {"alice": alice_desc}
    for uid, full, _ in holders:
        pronoun = "her" if full.split()[0][-1] not in "aeiouy" else "his"
        participants[uid] = (f"{full} is an employee at Company. {full.split()[0]} will provide Bot "
                             f"with specific relevant information if it is available in {pronoun} "
                             f"documents or notes, otherwise politely decline")
    agent_conf = {
        "main_user_id": "alice",
        "tenant_id": tenant_id,
        "model_config": {"model": "dev-gpt-4o-2024-05-13"},
        "exemplar_ids": ["peoplejoinqa_1", "peoplejoinqa_2", "peoplejoinqa_3", "peoplejoinqa_4"],
        "plugin_ids": ["system", "enterprise", "enterprise_search", "cot"],
        "orchestrator_id": "event_scope_planner",
    }
    (RUN / "planner_agent_configs" / f"agentconf_cqa_{n}_planner.json").write_text(json.dumps(agent_conf, indent=1))
    exp = {
        "tenant_id": tenant_id,
        "participant_id_to_descriptions": participants,
        "datum_id": datum_id,
        "metadata": {
            "tenant_id": alice_desc,
            "description": alice_desc,
            "description_reference_response": json.dumps([[rec["answer"]]]),
            "description_reference_people": json.dumps(["h_a", "h_b"]),
        },
        "agent_config_path": str(RUN / "planner_agent_configs" / f"agentconf_cqa_{n}_planner.json"),
        "default_instructions_file_name": "default_spider",
    }
    (RUN / "planner_exp_configs" / f"experiment_{base_index + n}.json").write_text(json.dumps(exp, indent=1))
    datum = {
        "datum_id": datum_id,
        "question": rec["question"],
        "db_id": "cqa",
        "table_names": [],
        "gold_sql_query": "",
        "execution_result": json.dumps([[rec["answer"]]]),
        "tenant_id": tenant_id,
        "reference_people": ["h_a", "h_b"],
        "datum_attributes": {},
    }
    datum_lines.append(json.dumps(datum, ensure_ascii=False))
    manifest.append({
        "index": base_index + n,
        "datum_id": datum_id,
        "tenant_id": tenant_id,
        "question": rec["question"],
        "reference_response": json.dumps([[rec["answer"]]]),
        "reference_people": ["h_a", "h_b"],
    })

test_path.write_text("\n".join(datum_lines) + "\n")
man_path.write_text(json.dumps(manifest, indent=1))
print(f"built {limit} tasks; manifest now {len(manifest)}; datum lines {len(datum_lines)}")
