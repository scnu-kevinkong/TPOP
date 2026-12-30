#!/usr/bin/env python3
"""v4.2 offline replay over the 80 v4.1 writer responses.

Read-only with respect to the frozen v4.1 package and run outputs. Repairs only
the response parser (numeric/label stance strings), then re-applies every v4.1
evidence gate. Pair availability is computed twice: strict same-stance (00/11)
and inclusive (01/01 also allowed), and separately for "the only non-accepted
authors are abstainers elsewhere".

The resource decision uses draft-check (8 cases, 64 calls); draft-smoke
(2 cases, 16 calls) is reported separately and never mixed into the gate.

Run: python3 开发重放.py
Outputs under /root/work/ICML2027/analysis/.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import itertools
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT / "icml-v4.1"
PANELS = ROOT / "results-v4.1" / "real" / "full" / "draft_panels"
OUT = HERE
PANEL_NAMES = ("draft-smoke", "draft-check")
GATE_PANEL = "draft-check"
VIEWS = {"A": "pair_draft", "B": "quote_draft"}
SOURCES = {"A": "paired.jsonl", "B": "quote_pool/public_cases.jsonl"}
URL = re.compile(r"https?://|www\.", re.I)
TOKEN = re.compile(r"[a-z0-9]+")

STRICT_TUPLES = {(0, 0), (1, 1)}
INCLUSIVE_TUPLES = {(0, 0), (0, 1), (1, 1)}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_reply(row: dict, view: str):
    """Parse one writer reply, then apply every v4.1 evidence gate."""
    repairs: list[str] = []
    if row.get("finish") != "stop" or not isinstance(row.get("raw"), str):
        return "incomplete", {}, repairs
    try:
        rec = json.loads(row["raw"])
    except ValueError:
        return "invalid_json", {}, repairs
    if not isinstance(rec, dict):
        return "invalid_fields", {}, repairs
    stance, note, span = (rec.get(k) for k in ("stance", "note", "excerpt"))
    if stance == "undetermined":
        return "abstained", {}, repairs
    if isinstance(stance, str):
        raw_stance = stance.strip()
        if raw_stance in {"0", "1"}:
            stance = int(raw_stance)
            repairs.append("stance_numeric_string")
        elif raw_stance.casefold() in {"support", "contradict"}:
            stance = 1 if raw_stance.casefold() == "support" else 0
            repairs.append("stance_label_string")
    if type(stance) is not int or stance not in (0, 1):
        return "invalid_fields", {}, repairs
    if not isinstance(note, str) or not isinstance(span, str):
        return "invalid_fields", {}, repairs
    note, span = note.strip(), span.strip()
    if not (6 <= len(note.split()) <= 38 and 2 <= len(span.split()) <= 8
            and len(note) <= 320 and len(span) <= 100):
        return "invalid_length", {}, repairs
    reasons = []
    if span not in view:
        reasons.append("span_not_in_record")
    if span.casefold() in note.casefold():
        reasons.append("excerpt_repeated_in_note")
    if URL.search(note + " " + span):
        reasons.append("url_in_note_or_excerpt")
    if reasons:
        return "failed_evidence_gate", {"reasons": reasons}, repairs
    return "accepted", {"stance": stance, "note": note, "span": span}, repairs


def pair_options(accepted: list[str], docs: dict[str, str], stances: dict[str, int]):
    same = [p for p in itertools.combinations(sorted(accepted), 2) if docs[p[0]] == docs[p[1]]]
    diff = [p for p in itertools.combinations(sorted(accepted), 2) if docs[p[0]] != docs[p[1]]]
    strict, inclusive, every = [], [], []
    for x in same:
        for y in diff:
            tx = tuple(sorted(stances[a] for a in x))
            ty = tuple(sorted(stances[a] for a in y))
            if tx != ty:
                continue
            item = {"same": list(x), "diff": list(y), "stance": list(tx)}
            every.append(item)
            if tx in INCLUSIVE_TUPLES:
                inclusive.append(item)
            if tx in STRICT_TUPLES:
                strict.append(item)
    return strict, inclusive, every


def token_recall(note: str, span: str) -> float:
    a = set(TOKEN.findall(span.casefold()))
    b = set(TOKEN.findall(note.casefold()))
    return len(a & b) / len(a) if a else 0.0


def replay_view(panel: str, label: str):
    folder = VIEWS[label]
    cases = {c["qid"]: c for c in read_jsonl(PANELS / panel / SOURCES[label])}
    rows = [r for r in read_jsonl(PANELS / panel / folder / "local_audit.jsonl") if "agent" in r]
    assert len(cases) * 4 == len(rows), (panel, label, len(cases), len(rows))
    by_key = {(r["qid"], r["agent"]): r for r in rows}
    case_out = []
    for qid, case in cases.items():
        docs = {a: rec["document"] for a, rec in case["records"].items()}
        views = {a: rec.get("quote", "") for a, rec in case["records"].items()}
        statuses_original, statuses_replayed = {}, {}
        stances, calls = {}, []
        for agent in sorted(case["records"]):
            row = by_key[(qid, agent)]
            status, payload, repairs = parse_reply(row, views[agent])
            statuses_original[agent] = row["status"]
            statuses_replayed[agent] = status
            if status == "accepted":
                stances[agent] = payload["stance"]
            calls.append({
                "panel": panel, "view": label, "qid": qid, "agent": agent,
                "status_original": row["status"], "status_replayed": status,
                "reasons": payload.get("reasons", []), "repairs": repairs,
                "stance": payload.get("stance"),
                "span_copy_exact": (payload.get("span", "").casefold() in payload.get("note", "").casefold())
                                    if status == "accepted" else None,
                "span_token_recall": token_recall(payload.get("note", ""), payload.get("span", ""))
                                     if status == "accepted" else None,
                "document_sha256": sha_text(docs[agent])[:16],
                "authorized_view_sha256": sha_text(views[agent])[:16],
            })
        accepted = [a for a in sorted(case["records"]) if statuses_replayed[a] == "accepted"]
        strict, inclusive, every = pair_options(accepted, docs, stances)
        nonaccepted = {a: statuses_replayed[a] for a in case["records"] if statuses_replayed[a] != "accepted"}
        only_abstentions = all(s == "abstained" for s in nonaccepted.values())
        doc_sizes = sorted(collections.Counter(docs.values()).values(), reverse=True)
        case_out.append({
            "panel": panel, "view": label, "qid": qid,
            "n_docs": len(set(docs.values())), "doc_sizes": doc_sizes,
            "statuses_original": statuses_original, "statuses_replayed": statuses_replayed,
            "accepted_after_replay": accepted, "stances": stances,
            "complete_original": all(s == "accepted" for s in statuses_original.values()),
            "complete_replayed": len(accepted) == len(case["records"]),
            "n_strict_options": len(strict), "n_inclusive_options": len(inclusive),
            "n_all_matched_options": len(every),
            "strict_examples": strict[:3], "inclusive_examples": inclusive[:3],
            "nonaccepted_after_replay": nonaccepted,
            "only_abstentions_elsewhere": only_abstentions,
            "strict_available_any": bool(strict),
            "incl_available_any": bool(inclusive),
            "strict_only_abstentions_elsewhere": bool(strict) and only_abstentions,
            "incl_only_abstentions_elsewhere": bool(inclusive) and only_abstentions,
            "calls": calls,
        })
    return case_out


def summarise(view_cases: list[dict]):
    orig = collections.Counter(s for c in view_cases for s in c["statuses_original"].values())
    rep = collections.Counter(s for c in view_cases for s in c["statuses_replayed"].values())
    reasons = collections.Counter(r for c in view_cases for call in c["calls"] for r in call["reasons"])
    return {
        "n_cases": len(view_cases),
        "n_calls": sum(len(c["statuses_replayed"]) for c in view_cases),
        "statuses_original": dict(orig),
        "statuses_replayed": dict(rep),
        "evidence_gate_reasons_replayed": dict(reasons),
        "n_complete_original": sum(c["complete_original"] for c in view_cases),
        "n_complete_replayed": sum(c["complete_replayed"] for c in view_cases),
        "strict_available_any": [c["qid"] for c in view_cases if c["strict_available_any"]],
        "strict_only_abstentions_elsewhere": [c["qid"] for c in view_cases
                                               if c["strict_only_abstentions_elsewhere"]],
        "strict_only_abstentions_elsewhere_incomplete": [
            c["qid"] for c in view_cases
            if c["strict_only_abstentions_elsewhere"] and not c["complete_replayed"]],
        "incl_available_any": [c["qid"] for c in view_cases if c["incl_available_any"]],
        "incl_only_abstentions_elsewhere": [c["qid"] for c in view_cases
                                             if c["incl_only_abstentions_elsewhere"]],
        "single_doc_cases": [c["qid"] for c in view_cases if c["n_docs"] == 1],
        "two_doc_cases": [c["qid"] for c in view_cases if c["n_docs"] == 2],
    }


def design_enumeration():
    """Exhaustive 3 documents x 2 authors stance grid."""
    slots = [(d, i) for d in range(3) for i in range(2)]
    idx = {s: k for k, s in enumerate(slots)}

    def pair_flags(state):
        ok = [s for s in slots if state[idx[s]] is not None]
        same = []; diff = []
        for a, b in itertools.combinations(ok, 2):
            (same if a[0] == b[0] else diff).append((a, b))
        strict = incl = False
        for x in same:
            for y in diff:
                tx = tuple(sorted(state[idx[a]] for a in x))
                ty = tuple(sorted(state[idx[a]] for a in y))
                if tx == ty:
                    incl = True
                    strict |= tx in ((0, 0), (1, 1))
        return strict, incl

    by_valid = {}
    for n in range(7):
        total = sfail = ifail = 0
        for state in itertools.product([None, 0, 1], repeat=6):
            if sum(s is not None for s in state) != n:
                continue
            total += 1
            st, inc = pair_flags(state)
            sfail += not st
            ifail += not inc
        by_valid[n] = {"assignments": total, "strict_fail": sfail, "inclusive_fail": ifail}
    return {
        "note": "3 docs x 2 author slots; each slot abstain/0/1. Counts are exact enumerations.",
        "max_valid_without_strict_pair": max(n for n, v in by_valid.items() if v["strict_fail"] > 0),
        "max_valid_without_inclusive_pair": max(n for n, v in by_valid.items() if v["inclusive_fail"] > 0),
        "by_valid_count": by_valid,
    }


def make_markdown(result: dict) -> str:
    lines = [
        "# v4.2 开发重放摘要", "",
        f"来源：v4.1 真实响应 {result['meta']['n_writer_calls']} 条；"
        f"放行判断只使用 `draft-check` 8 题 64 次。留出集未触碰。", "",
        "## 逐视图结果（draft-check）", "",
        "| 视图 | 完整 原→重放 | 接受 原→重放 | 弃权 | 证据门 | 严格配对(仅弃权他处) | 含01配对(仅弃权他处) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("A", "B"):
        s = result["views"][label]["panels"][GATE_PANEL]
        rep = s["statuses_replayed"]
        lines.append(
            f"| {label} | {s['n_complete_original']}→{s['n_complete_replayed']}/8 | "
            f"{s['statuses_original'].get('accepted',0)}→{rep.get('accepted',0)}/32 | "
            f"{rep.get('abstained',0)} | {rep.get('failed_evidence_gate',0)} | "
            f"{len(s['strict_only_abstentions_elsewhere'])}/8 | "
            f"{len(s['incl_only_abstentions_elsewhere'])}/8 |")
    a, b = result["views"]["A"]["panels"][GATE_PANEL], result["views"]["B"]["panels"][GATE_PANEL]
    totals = collections.Counter()
    for s in (a, b):
        totals.update({k: v for k, v in s["statuses_replayed"].items()})
    lines += [
        "", f"64 次重放状态合计：{dict(totals)}。",
        f"A 中可另行严格配对（任一失败原因）：{len(a['strict_available_any'])}/8；"
        f"仅弃权在别处：{len(a['strict_only_abstentions_elsewhere'])}/8。"
        "两者的差来自含证据门失败但其余作者已可严格配对的题。",
        f"B 的单文档题：{len(b['single_doc_cases'])}/8（结构上无文档对照）；"
        f"双文档题：{len(b['two_doc_cases'])}/8；B 严格配对仅弃权在别处为 0。",
        "", "## 唯一主张×材料组合（draft-check）", "",
        f"- 组合数：{result['unique_claim_material'][GATE_PANEL]['n']}",
        f"- 含至少一次弃权的组合：{result['unique_claim_material'][GATE_PANEL]['with_abstention']}",
        "", "## 解析器挽回", "",
        f"- 挽回条数：{result['recovered_parser_failures']['n_recovered']}（均为 A 视图 numeric-string stance）",
        f"- 挽回中整段复抄：{result['recovered_parser_failures']['recovered_exact_span_in_note']}",
        f"- 挽回中 span token 覆盖 >0.5：{result['recovered_parser_failures']['recovered_token_recall_over_0_5']}/"
        f"{result['recovered_parser_failures']['n_recovered']}",
        f"- 解析后仍未过门：{len(result['recovered_parser_failures']['repaired_but_still_not_accepted'])}"
        "（B 视图 stance label + span 不在原文）",
        "", "## 3 文档×2 作者的组合保证（穷举）", "",
        f"- 含 01 的配对：4 个有效作者时仍有 "
        f"{result['design_enumeration']['by_valid_count'][4]['inclusive_fail']}/"
        f"{result['design_enumeration']['by_valid_count'][4]['assignments']} 个赋值失败；"
        f"5 个有效作者保证存在。",
        f"- 仅 00/11 的严格配对：即使 {result['design_enumeration']['max_valid_without_strict_pair']} "
        "个有效作者也不能保证；"
        f"5 有效时有 {result['design_enumeration']['by_valid_count'][5]['strict_fail']}/"
        f"{result['design_enumeration']['by_valid_count'][5]['assignments']} 个赋值失败。",
    ]
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(exist_ok=True)
    all_cases = {label: [] for label in VIEWS}
    panel_cases = {label: {} for label in VIEWS}
    for label in VIEWS:
        for panel in PANEL_NAMES:
            cases = replay_view(panel, label)
            panel_cases[label][panel] = cases
            all_cases[label].extend(cases)
    per_view = {
        label: {
            "all_panels": summarise(all_cases[label]),
            "panels": {panel: summarise(panel_cases[label][panel]) for panel in PANEL_NAMES},
        }
        for label in VIEWS
    }

    all_calls = [call for label in VIEWS for c in all_cases[label] for call in c["calls"]]
    recovered = [call for call in all_calls
                 if call["status_original"] != "accepted" and call["status_replayed"] == "accepted"]
    repaired_not_accepted = [call for call in all_calls
                             if call["repairs"] and call["status_replayed"] != "accepted"]
    accepted_calls = [call for call in all_calls if call["status_replayed"] == "accepted"]
    copy_profile = {
        "n_recovered": len(recovered),
        "recovered": recovered,
        "recovered_exact_span_in_note": sum(bool(c["span_copy_exact"]) for c in recovered),
        "recovered_token_recall_mean": (sum(c["span_token_recall"] for c in recovered) / len(recovered))
                                       if recovered else None,
        "recovered_token_recall_over_0_5": sum(c["span_token_recall"] > 0.5 for c in recovered),
        "all_accepted_token_recall_mean": (sum(c["span_token_recall"] for c in accepted_calls)
                                           / len(accepted_calls)) if accepted_calls else None,
        "all_accepted_exact_span_in_note": sum(bool(c["span_copy_exact"]) for c in accepted_calls),
        "repaired_but_still_not_accepted": repaired_not_accepted,
    }

    def combos_for(panel_filter: tuple[str, ...]):
        combos = {}
        for label in VIEWS:
            for panel in panel_filter:
                cases = {c["qid"]: c for c in read_jsonl(PANELS / panel / SOURCES[label])}
                for qid, case in cases.items():
                    for agent, rec in case["records"].items():
                        text = rec.get("quote", "")
                        key = sha_text(case["claim"] + "\x00" + text)[:16]
                        entry = combos.setdefault(key, {"claim": case["claim"], "view": text, "calls": []})
                        call = next(c for c in all_calls
                                    if (c["panel"], c["view"], c["qid"], c["agent"]) == (panel, label, qid, agent))
                        entry["calls"].append(call)
        rows = []
        for key, entry in combos.items():
            statuses = collections.Counter(c["status_replayed"] for c in entry["calls"])
            rows.append({
                "combo_key": key, "claim": entry["claim"], "view_sha256": sha_text(entry["view"])[:16],
                "n_calls": len(entry["calls"]), "statuses_replayed": dict(statuses),
                "has_abstention": statuses.get("abstained", 0) > 0,
                "panels": sorted({c["panel"] for c in entry["calls"]}),
                "views": sorted({c["view"] for c in entry["calls"]}),
                "qids": sorted({c["qid"] for c in entry["calls"]}),
                "agents": sorted({c["agent"] for c in entry["calls"]}),
                "calls": entry["calls"],
            })
        return rows, combos

    check_rows, check_combos = combos_for((GATE_PANEL,))
    smoke_rows, _ = combos_for(("draft-smoke",))
    assert len(check_rows) == 17, len(check_rows)
    assert len(smoke_rows) == 4, len(smoke_rows)

    def combo_summary(rows):
        return {
            "n": len(rows),
            "with_abstention": sum(r["has_abstention"] for r in rows),
            "status_totals": dict(collections.Counter(
                s for r in rows for s, n in r["statuses_replayed"].items() for _ in range(n))),
            "rows": [{k: r[k] for k in r if k != "calls"} for r in rows],
        }

    rng = random.Random(2027)
    order = list(check_rows)
    rng.shuffle(order)
    sheet, key_map = [], {}
    for i, row in enumerate(order, 1):
        rid = f"R{i:02d}"
        sheet.append({
            "review_id": rid, "claim": row["claim"], "authorized_record": check_combos[row["combo_key"]]["view"],
            "single_record_sufficient": "", "sufficient_stance": "",
            "reason": "", "reviewer": "", "reviewed_at": "",
        })
        key_map[rid] = {k: row[k] for k in ("combo_key", "view_sha256", "n_calls", "statuses_replayed",
                                            "has_abstention", "panels", "views", "qids", "agents")}
    (OUT / "弃权盲审表.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sheet), encoding="utf-8")
    with (OUT / "弃权盲审表.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    (OUT / "弃权盲审_键.json").write_text(
        json.dumps(key_map, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    result = {
        "meta": {
            "release": "v4.1 responses replayed under v4.2 audit rules",
            "source_package": str(PKG),
            "panels": list(PANEL_NAMES),
            "gate_panel": GATE_PANEL,
            "n_writer_calls": len(all_calls),
            "n_unique_claim_material_check": len(check_rows),
            "n_unique_claim_material_smoke": len(smoke_rows),
            "n_abstained_calls": sum(c["status_replayed"] == "abstained" for c in all_calls),
            "definitions": {
                "strict": "same-document pair and different-document pair among accepted authors, identical stance tuple in {(0,0),(1,1)}",
                "inclusive": "same, but identical stance tuple in {(0,0),(0,1),(1,1)}; 01/01 is the marginal case",
                "only_abstentions_elsewhere": "a matched pair exists among accepted authors AND every non-accepted author's replayed status is abstained",
                "parser_repair": "numeric stance strings ('0','1') and label strings ('support','contradict') are normalized; all word/char limits and evidence gates are then re-applied unchanged",
                "gate_scope": "draft-check only for the resource decision; draft-smoke reported separately",
            },
        },
        "views": per_view,
        "cases": {label: [{k: c[k] for k in c if k != "calls"} for c in panel_cases[label][GATE_PANEL]]
                  for label in VIEWS},
        "recovered_parser_failures": copy_profile,
        "unique_claim_material": {
            GATE_PANEL: combo_summary(check_rows),
            "draft-smoke": combo_summary(smoke_rows),
        },
        "design_enumeration": design_enumeration(),
        "blind_review": {
            "sheet_jsonl": str(OUT / "弃权盲审表.jsonl"),
            "sheet_csv": str(OUT / "弃权盲审表.csv"),
            "key": str(OUT / "弃权盲审_键.json"),
            "n_items": len(sheet),
            "note": "Check-panel items only. Sheet hides qid, view label, panel and model status; key maps review_id to call metadata.",
        },
    }
    (OUT / "开发重放结果.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT / "开发重放摘要.md").write_text(make_markdown(result), encoding="utf-8")

    for label in ("A", "B"):
        s = per_view[label]["panels"][GATE_PANEL]
        rep = s["statuses_replayed"]
        print(f"{label}: complete {s['n_complete_original']}->{s['n_complete_replayed']}/8; "
              f"accepted {s['statuses_original'].get('accepted',0)}->{rep.get('accepted',0)}/32; "
              f"gate {rep.get('failed_evidence_gate',0)}; abstain {rep.get('abstained',0)}; "
              f"strict-only-abst {len(s['strict_only_abstentions_elsewhere'])}/8; "
              f"incl-only-abst {len(s['incl_only_abstentions_elsewhere'])}/8")
    print("check combos", len(check_rows), "with abstention", sum(r["has_abstention"] for r in check_rows))
    print("recovered", copy_profile["n_recovered"],
          "exact-copy", copy_profile["recovered_exact_span_in_note"],
          "token>0.5", copy_profile["recovered_token_recall_over_0_5"])
    print("blind sheet", OUT / "弃权盲审表.csv")


if __name__ == "__main__":
    main()
