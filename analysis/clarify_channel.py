#!/usr/bin/env python3
"""Measure the clarification channel g(p_hat) for the VoI-Deref policy.

For a referral "ask X" we build an *ambiguous* version that names only the
target's directory topic ("the colleague who handles enzymes").  The scorer
turns the referring expression into a posterior over directory members; the
referrer is then asked one disambiguation question and the posterior is
recomputed from the answer.

Outputs per case: p_hat_pre, argmax_pre, p_hat_post, argmax_post, whether each
argmax is the true referred person, and the clarification reply.  The empirical
curve g(p_hat) = E[p_hat_post | p_hat_pre] is what Theorem 2 needs.

Offline mode (--dry-run) skips the LLM and only reports the ambiguity structure;
run the clarification calls once a model endpoint is free.
"""
import argparse
import json
import os
import re
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "peoplejoin", "peoplejoin", "data", "peoplejoin-qa")
RUN = os.path.join(ROOT, "peoplejoin", "runs", "reactive_official")

STOP = set("a an the of all for to and or in on at by with that who which what are is was were "
           "user might have information about including their his her its from as has do does "
           "can could would should there this these those each any more than not no yes records "
           "record data details relevant".split())


def toks(s):
    out = []
    for t in re.findall(r"[a-z0-9]+", (s or "").lower()):
        if t in STOP or len(t) < 2:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return set(out)


def topic_of(desc):
    m = re.search(r"about (.+?)(?:, including (.+?))?\.", desc or "")
    return (m.group(1).strip().lower() if m else (desc or "").strip().lower())


def load_tenant(tid):
    return json.load(open(os.path.join(DATA, tid + ".json")))


def score(expr, descs, temp=0.15, view="full"):
    """Posterior over candidates from token overlap between expression and description.

    view="full": the receiver sees names and attributes.
    view="topic": the receiver sees only the role/topic (no shared namespace).
    """
    q = toks(expr)
    sims = {}
    for pid, desc in descs.items():
        d = toks(topic_of(desc)) if view == "topic" else (toks(topic_of(desc)) | toks(desc))
        if not q or not d:
            sims[pid] = 0.0
            continue
        sims[pid] = len(q & d) / (len(q | d) ** 0.5)
    mx = max(sims.values()) if sims else 0.0
    ex = {p: 2.718281828 ** ((s - mx) / temp) for p, s in sims.items()}
    z = sum(ex.values()) or 1.0
    return {p: v / z for p, v in ex.items()}


def ask_llm(base_url, model, prompt, max_tokens=120):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=180) as resp:
        d = json.loads(resp.read())
    return d["choices"][0]["message"]["content"].strip()


def build_cases(limit=100):
    audit = json.load(open(os.path.join(HERE, "topk_referral.json")))["per_task"]
    cases = []
    for r in audit:
        for ref in r["referrals"]:
            cases.append({
                "datum_id": r["datum_id"],
                "referrer": ref["from"],
                "target": ref["named"],
                "source_reply": ref["snippet"],
            })
    return cases[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--base-url", default="http://127.0.0.1:8002/v1")
    ap.add_argument("--model", default="Qwen3.8-27B")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--view", choices=["full", "topic"], default="full")
    ap.add_argument("--referrer-view", choices=["full", "topic", "none"], default="full",
                    help="what the referrer can consult when asked to disambiguate")
    ap.add_argument("--referrer-coverage", type=float, default=1.0,
                    help="fraction of colleagues listed in the referrer's directory")
    ap.add_argument("--out", default=os.path.join(HERE, "clarify_channel.json"))
    args = ap.parse_args()

    meta = {}
    for line in open(os.path.join(DATA, "test.jsonl")):
        d = json.loads(line)
        meta[d["datum_id"]] = d

    rows = []
    for case in build_cases(args.limit):
        d = meta.get(case["datum_id"])
        if not d:
            continue
        tenant = load_tenant(d["tenant_id"])
        draft = tenant.get("user_id_to_descriptions") or {}
        primary = tenant.get("primary_user", {}).get("user_id", "alice")
        descs = {u["user_id"]: draft.get(u["user_id"], "unknown")
                 for u in tenant["users"] if u["user_id"] != primary}
        target = case["target"]
        if target not in descs:
            continue
        topic = topic_of(descs[target]) or "records"
        expr = f"the colleague who handles {topic}"
        names = {u["user_id"]: u.get("full_name", "") for u in tenant["users"]
                 if u["user_id"] != primary}
        pre = score(expr, descs, view=args.view)
        order = sorted(pre, key=lambda p: -pre[p])
        row = {
            **case,
            "expr": expr,
            "p_pre": round(pre[order[0]], 3),
            "argmax_pre": order[0],
            "top2": order[:2],
            "r_pre": round(pre.get(target, 0.0), 3),
            "clarify": None,
            "p_post": None,
            "argmax_post": None,
            "r_post": None,
        }
        if not args.dry_run:
            person = next((u for u in tenant["users"] if u["user_id"] == case["referrer"]), None)
            docs = tenant.get("user_id_to_documents", {}).get(case["referrer"], [])
            doc_text = "\n".join(f"[{x.get('title')}] {x.get('content','')[:1500]}" for x in docs)
            import random as _random
            listed = [u for u in tenant["users"] if u["user_id"] != primary]
            if args.referrer_coverage < 1.0:
                rng = _random.Random(hash(case["datum_id"]) & 0xFFFF)
                k_list = max(1, int(round(len(listed) * args.referrer_coverage)))
                listed = rng.sample(listed, k_list)
            if args.referrer_view == "none":
                directory = "(no directory available)"
            elif args.referrer_view == "topic":
                directory = "\n".join(
                    f"- {u.get('full_name','')}: handles {topic_of(descs.get(u['user_id'],''))}"
                    for u in listed
                )
            else:
                directory = "\n".join(
                    f"- {u.get('full_name','')}: {descs.get(u['user_id'],'')}" for u in listed
                )
            prompt = (
                f"You are {person['full_name'] if person else case['referrer']}, an employee. "
                f"Your documents:\n{doc_text}\n\n"
                f"Company directory (names and what each person handles):\n{directory}\n\n"
                f"You told a colleague: \"{expr}\". "
                "The colleague asks: \"Which colleague exactly do you mean?\" "
                "Answer in one short sentence with the person's name."
            )
            try:
                reply = ask_llm(args.base_url, args.model, prompt)
            except Exception as exc:
                reply = f"__error__ {exc}"
            row["clarify"] = reply
            post = score(expr, descs, view=args.view)
            named = [pid for pid, full in names.items()
                     if re.search(r"\b" + re.escape(pid) + r"\b", reply.lower())
                     or (full and re.search(r"\b" + re.escape(full.split()[0].lower()) + r"\b", reply.lower()))]
            if named:
                share = 0.9 / len(named)
                post = {pid: 0.9 * (share if pid in named else 0.0) + 0.1 * post[pid] for pid in post}
            order2 = sorted(post, key=lambda p: -post[p])
            row["p_post"] = round(post[order2[0]], 3)
            row["argmax_post"] = order2[0]
            row["r_post"] = round(post.get(target, 0.0), 3)
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("datum_id", "target", "p_pre", "r_pre", "p_post", "r_post")}, ensure_ascii=False))

    json.dump(rows, open(args.out, "w"), indent=1)
    print("wrote", args.out, "cases", len(rows))


if __name__ == "__main__":
    main()
