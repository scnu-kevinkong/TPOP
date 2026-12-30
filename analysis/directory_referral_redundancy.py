#!/usr/bin/env python3
"""Offline reconstruction of the directory ranking used by the planner.

Answers one question before any GPU time is spent: given the public directory,
was the person named in a referral already inside the top-k purchase list?

If yes for almost every referral, then the referral carries no routing
information in this benchmark: the group buyer would have contacted that
holder anyway, and masking the holder name cannot move the final score.  That
is a falsifiable prediction for the planned intervention, computable on CPU.

Usage:
  python3 directory_referral_redundancy.py --k 5 --out redundancy_k5.json
"""
import argparse
import json
import os
import re
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PJ = os.path.join(ROOT, "peoplejoin")
RUN = os.path.join(PJ, "runs", "reactive_official")
DATA = os.path.join(PJ, "peoplejoin", "data", "peoplejoin-qa")

STOPWORDS = {
    "a", "an", "the", "of", "all", "for", "to", "and", "or", "in", "on", "at",
    "by", "with", "that", "who", "which", "what", "are", "is", "was", "were",
    "give", "me", "please", "tell", "list", "find", "show", "return", "get",
    "how", "many", "much", "their", "his", "her", "its", "from", "as", "has",
    "have", "had", "do", "does", "did", "can", "could", "would", "should",
    "there", "this", "these", "those", "each", "any", "more", "than", "not",
    "no", "yes", "information", "data", "records", "record", "details",
}


def norm_tokens(value):
    tokens = re.findall(r"[a-z0-9]+", value.lower())
    out = set()
    for token in tokens:
        if token in STOPWORDS or len(token) < 2:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        out.add(token)
    return out


def parse_description(description):
    match = re.search(r"about (.+?)(?:, including (.+?))?\.", description or "")
    if not match:
        return (description or "").strip().lower(), ""
    return match.group(1).strip().lower(), (match.group(2) or "").strip().lower()


@dataclass
class Cand:
    person_id: str
    topic: str
    attrs: str
    score: int
    group: int = 0


def rank_candidates(question, descriptions, primary="alice"):
    q = norm_tokens(question)
    raw = []
    for pid, desc in descriptions.items():
        if pid == primary:
            continue
        topic, attrs = parse_description(desc)
        if topic == "unknown":
            raw.append(Cand(pid, topic, attrs, 0))
            continue
        score = 2 * len(q & norm_tokens(topic)) + len(q & norm_tokens(attrs + " " + (desc or "")))
        if score > 0:
            raw.append(Cand(pid, topic, attrs, score))
    groups = {}
    for c in raw:
        groups.setdefault(c.topic, []).append(c)
    gid = 0
    for members in groups.values():
        gid += 1
        for c in members:
            c.group = gid
    return sorted(raw, key=lambda c: (-c.score, c.person_id))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--audit", default=os.path.join(HERE, "topk_referral.json"))
    args = ap.parse_args()

    audit = {}
    if os.path.exists(args.audit):
        for r in json.load(open(args.audit))["per_task"]:
            audit[r["datum_id"]] = r

    tasks = {}
    for line in open(os.path.join(DATA, "test.jsonl")):
        d = json.loads(line)
        tasks[d["datum_id"]] = d

    rows = []
    for did, d in tasks.items():
        if did not in audit:
            continue
        tenant_path = os.path.join(DATA, d["tenant_id"] + ".json")
        tenant = json.load(open(tenant_path))
        draft = tenant.get("user_id_to_descriptions") or {}
        # the loader defaults every listed user to the literal string "unknown"
        descs = {u["user_id"]: draft.get(u["user_id"], "unknown") for u in tenant.get("users", [])}
        ranked = rank_candidates(d["question"], descs)
        order = [c.person_id for c in ranked]
        pos = {p: i for i, p in enumerate(order)}

        a = audit[did]
        named = [r["named"] for r in a.get("referrals", [])]
        gold = d.get("reference_people", [])
        rows.append(
            {
                "datum_id": did,
                "redirection": a.get("redirection", False),
                "division": a.get("division", False),
                "unanswerable": a.get("unanswerable", False),
                "named": named,
                "named_ranks": [pos.get(p) for p in named],
                "named_in_topk": any(pos.get(p) is not None and pos[p] < args.k for p in named),
                "gold": gold,
                "gold_ranks": [pos.get(p) for p in gold],
                "gold_in_topk": bool(gold) and all(pos.get(p) is not None and pos[p] < args.k for p in gold),
                "n_cands": len(order),
                "order_top8": order[:8],
            }
        )

    def rate(sel, key):
        return round(100 * sum(1 for r in sel if r[key]) / len(sel), 1) if sel else None

    out = {}
    groups = {
        "all": rows,
        "redirection": [r for r in rows if r["redirection"]],
        "division": [r for r in rows if r["division"]],
        "unanswerable": [r for r in rows if r["unanswerable"]],
    }
    key_named = "named_in_top%d" % args.k
    key_gold = "gold_in_top%d" % args.k
    for name, sel in groups.items():
        with_named = [r for r in sel if r["named"]]
        out[name] = {
            "n": len(sel),
            "n_with_named": len(with_named),
            key_named + "_pct": rate(with_named, "named_in_topk"),
            key_gold + "_pct": rate([r for r in sel if r["gold"]], "gold_in_topk"),
        }
    print(json.dumps(out, indent=1))
    if args.out:
        json.dump({"k": args.k, "summary": out, "per_task": rows}, open(args.out, "w"), indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
