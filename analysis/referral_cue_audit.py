#!/usr/bin/env python3
"""Referral-cue audit over saved PEOPLEJOIN-QA runs (CPU only, no model calls).

For every saved task transcript, this measures:

  * how often a secondary reader's reply contains a usable holder pointer
    ("I don't have X; contact Niks Dzenis"), and
  * whether the agent's next contact is the named holder,
  * whether the named holder was already scheduled by the directory policy.

The point is to separate two explanations of the redirection gain:
(a) the agent parsed the referral, or (b) the directory ranking already
contained the right holder.  If (b) dominates, masking the holder name in the
reply should not move the final score, and that prediction is falsifiable
before spending any GPU time.

Usage:
  python3 referral_cue_audit.py --arm topk --out topk_referral.json
"""
import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PJ = os.path.join(ROOT, "peoplejoin")
RUN = os.path.join(PJ, "runs", "reactive_official")
DATA = os.path.join(PJ, "peoplejoin", "data", "peoplejoin-qa")

def ts(value):
    """Parse both '...Z' and '...+00:00' stamps to a sortable epoch float."""
    if not value:
        return None
    v = value.strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(v).timestamp()
    except ValueError:
        return None


CUE = re.compile(
    r"\b(contact|reach out|reach|ask|talk to|speak (?:to|with)|check with|"
    r"suggest(?:ing)?|recommend|refer|has (?:the )?(?:relevant|information|records)|"
    r"knows? (?:about|the)|in charge of|maintains?|owns?)\b",
    re.I,
)

ARM_DIRS = {
    "baseline3": "official_outputs",
    "structured": None,           # HiddenBench, not PEOPLEJOIN
    "official": "official_outputs",
    "compositional": "compositional_outputs",
    "topk": "topk_outputs",
    "single_step": "single_step_outputs",
}

METRICS = {
    "official": "official_metrics.json",
    "compositional": "compositional_metrics.json",
    "topk": "topk_metrics.json",
    "single_step": "single_step_metrics.json",
}


def load_attrs():
    attrs = {}
    with open(os.path.join(DATA, "test.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            attrs[d["datum_id"]] = {
                "redirection": bool(
                    d.get("datum_attributes", {}).get("datum_requires_redirection_handling")
                ),
                "division": bool(
                    d.get("datum_attributes", {}).get(
                        "datum_requires_accessing_subtable_division"
                    )
                ),
                "unanswerable": bool(
                    d.get("datum_attributes", {}).get("datum_is_unanswerable")
                ),
                "reference_people": d.get("reference_people", []),
            }
    return attrs


def load_people(tenant_id):
    path = os.path.join(DATA, tenant_id + ".json")
    if not os.path.exists(path):
        return {}
    d = json.load(open(path))
    out = {}
    for u in d.get("users", []):
        out[u["user_id"]] = u["full_name"]
    return out


def person_tokens(full_name):
    """Matchable name strings: full name and first name (>=3 chars)."""
    parts = full_name.split()
    toks = {full_name}
    if parts and len(parts[0]) >= 3:
        toks.add(parts[0])
    if len(parts) > 1 and len(parts[-1]) >= 3:
        toks.add(parts[-1])
    return toks


def mentioned_people(content, people, exclude):
    """Return people ids whose name appears in content, in order of appearance."""
    hits = []
    low = content.lower()
    for pid, full in people.items():
        if pid in exclude:
            continue
        best = None
        for tok in person_tokens(full):
            for m in re.finditer(r"(?<![A-Za-z])" + re.escape(tok.lower()) + r"(?![A-Za-z])", low):
                if best is None or m.start() < best:
                    best = m.start()
                break
        if best is not None:
            hits.append((best, pid))
    hits.sort()
    return [pid for _, pid in hits]


def has_cue_near(content, pos, window=160):
    return bool(CUE.search(content[max(0, pos - window) : pos + window]))


def audit_task(path, arm, attrs):
    d = json.load(open(path))
    did = d["datum_id"]
    primary = d["primary"]["person_id"]
    # people directory is rebuilt from the transcript itself
    people = {}
    for ev in d["events"]:
        for side in (ev.get("sender", {}),):
            pid = side.get("person_id")
            full = side.get("full_name")
            if pid and full:
                people[pid] = full

    contacts = []  # (epoch, person_id), first request per person (retries collapse)
    seen_contact = set()
    for m in d.get("sent_messages", []):
        try:
            pid = m["recipient"]["person_id"]
        except KeyError:
            continue
        if pid == primary or pid in seen_contact:
            continue
        seen_contact.add(pid)
        contacts.append((ts(m.get("created_on")), pid))

    seen = set()
    replies = []
    for ev in d.get("events", []):
        s = ev.get("sender", {})
        pid = s.get("person_id")
        if pid == primary:
            continue
        key = (pid, ev.get("content", "")[:200])
        if key in seen:
            continue
        seen.add(key)
        replies.append((ev.get("created_on", ""), pid, ev.get("content", "")))

    referrals = []
    for ts_str, sender, content in replies:
        hits = mentioned_people(content, people, {primary, sender})
        for pid in hits:
            # position of the name for a local cue window
            pos = content.lower().find(people[pid].split()[0].lower())
            if pos < 0:
                pos = content.lower().find(people[pid].lower())
            if not has_cue_near(content, max(pos, 0)):
                continue
            t0 = ts(ts_str)
            before = [p for t, p in contacts if t is not None and t0 is not None and t <= t0]
            after = [p for t, p in contacts if t is not None and t0 is not None and t > t0]
            next_contact = after[0] if after else None
            referrals.append(
                {
                    "from": sender,
                    "named": pid,
                    "next_contact": next_contact,
                    "already_contacted": pid in before,
                    "contacted_after": pid in after,
                    "in_contacts": pid in before or pid in after,
                    "followed": next_contact == pid,
                    "snippet": content[:240],
                }
            )
            break  # first usable pointer per reply

    return {
        "datum_id": did,
        "arm": arm,
        "contacts": [p for _, p in contacts],
        "n_replies": len(replies),
        "referrals": referrals,
        "has_referral": bool(referrals),
        "followed": any(r["followed"] for r in referrals),
        "named_contacted_after": any(r["contacted_after"] for r in referrals),
        "named_in_contacts": any(r["in_contacts"] for r in referrals),
        "already_held": any(r["already_contacted"] for r in referrals),
        **attrs.get(did, {}),
    }


def summarize(rows, raw, arm):
    def match(r):
        return raw.get(r["datum_id"])

    groups = {
        "all": rows,
        "redirection": [r for r in rows if r.get("redirection")],
        "division": [r for r in rows if r.get("division")],
        "unanswerable": [r for r in rows if r.get("unanswerable")],
        "plain": [r for r in rows if not r.get("redirection") and not r.get("division") and not r.get("unanswerable")],
    }
    out = {}
    for name, g in groups.items():
        n = len(g)
        if not n:
            continue
        with_ref = [r for r in g if r["has_referral"]]
        followed = [r for r in with_ref if r["followed"]]
        held = [r for r in with_ref if r["already_held"]]
        out[name] = {
            "n": n,
            "match": round(sum(match(r) or 0 for r in g) / n, 2),
            "has_referral_pct": round(100 * len(with_ref) / n, 1),
            "mean_replies": round(sum(r["n_replies"] for r in g) / n, 2),
            "followed_given_referral_pct": round(100 * len(followed) / len(with_ref), 1) if with_ref else None,
            "already_held_given_referral_pct": round(100 * len(held) / len(with_ref), 1) if with_ref else None,
            "match_referral": round(sum(match(r) or 0 for r in with_ref) / len(with_ref), 2) if with_ref else None,
            "match_followed": round(sum(match(r) or 0 for r in followed) / len(followed), 2) if followed else None,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="topk")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    outdir = ARM_DIRS[args.arm]
    if outdir is None:
        sys.exit(f"no PEOPLEJOIN transcripts for arm {args.arm}")

    attrs = load_attrs()
    raw = json.load(open(os.path.join(RUN, METRICS[args.arm])))[
        "reference_overlap_using_llm_raw"
    ]

    files = sorted(glob.glob(os.path.join(RUN, outdir, "*.datum.json")))
    rows = []
    for f in files:
        did = os.path.basename(f).replace(".datum.json", "")
        if did not in raw:
            continue
        rows.append(audit_task(f, args.arm, attrs))

    summary = summarize(rows, raw, args.arm)
    result = {"arm": args.arm, "n_tasks": len(rows), "summary": summary, "per_task": rows}

    print(f"== {args.arm}  n={len(rows)}")
    for name, s in summary.items():
        print(
            f"{name:13s} n={s['n']:3d} match={s['match']:6.2f} "
            f"referral={s['has_referral_pct']:5.1f}% followed={s['followed_given_referral_pct']} "
            f"already_held={s['already_held_given_referral_pct']} "
            f"match|ref={s['match_referral']} match|followed={s['match_followed']}"
        )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
