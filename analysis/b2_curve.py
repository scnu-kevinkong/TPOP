#!/usr/bin/env python3
"""Compare hard-budget (B=2) and soft-budget end-to-end c curves.

Reads:
  soft: topk2_endo{c}_metrics.json + topk2_endo{c}_outputs
  hard: topk2_b2c{c}_metrics.json  + topk2_b2c{c}_outputs
Writes a markdown table to stdout.
"""
import glob
import json
import os
import random
import re
import statistics
from pathlib import Path

R = Path("/root/work/ICML2027/peoplejoin/runs/reactive_official")
ANN = Path("/root/work/ICML2027/analysis")
CS = ["0.0", "0.5", "0.6", "0.8", "1.0"]
SEED = 20261214


def metrics(prefix, c):
    p = R / f"{prefix}{c}_metrics.json"
    if not p.exists():
        return None
    return json.load(open(p))


def episode_map(c):
    p = ANN / f"probe_c{c}.json"
    return {e["datum_id"]: e for e in json.load(open(p))}


def parse_follow(outdir, c):
    eps = episode_map(c)
    rows = []
    for f in glob.glob(f"{outdir}/*.conversation.txt"):
        did = os.path.basename(f).replace(".conversation.txt", "")
        ep = eps.get(did)
        if not ep:
            continue
        names = re.findall(r"^Bot-to-([^:]+):", open(f, errors="ignore").read(), re.M)
        names = [n.strip() for n in names if "alice" not in n.lower()]
        # unique, preserve order
        seq = []
        for n in names:
            if n not in seq:
                seq.append(n)
        second = seq[1].lower() if len(seq) > 1 else ""
        kind = ep.get("name_kind", "")
        wrong = ep["wrong"].lower()
        target = ep["target"].lower()
        if kind == "wrong":
            followed = wrong in second
        elif kind == "correct":
            followed = target in second
        else:
            followed = False
        rows.append({"datum_id": did, "kind": "correct" if kind=="correct" else kind, "n_contacts": len(seq),
                     "followed": int(followed), "second": second})
    return rows


def boot(vals, n=5000, seed=SEED):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        out.append(statistics.mean([vals[rng.randrange(len(vals))] for _ in vals]))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n)]


def main():
    print("| c | soft score | hard score | soft full | hard full | soft contacts | hard contacts | hard−soft |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    hard_rows = {}
    for c in CS:
        s = metrics("topk2_endo", c)
        h = metrics("topk2_b2c", c)
        if not s or not h:
            print(f"| {c} | - | - | - | - | - | - | - |")
            continue
        sm = s["reference_overlap_using_llm"]["reference_overlap_using_llm"]
        hm = h["reference_overlap_using_llm"]["reference_overlap_using_llm"]
        sv = list(s["reference_overlap_using_llm_raw"].values())
        hv = list(h["reference_overlap_using_llm_raw"].values())
        sf = sum(1 for x in sv if x >= 99.999) / len(sv)
        hf = sum(1 for x in hv if x >= 99.999) / len(hv)
        sc = s["task_efficiency"]["task_efficiency_people_contacted"]
        hc = h["task_efficiency"]["task_efficiency_people_contacted"]
        print(f"| {c} | {sm:.2f} | {hm:.2f} | {sf:.3f} | {hf:.3f} | {sc:.2f} | {hc:.2f} | {hm-sm:+.2f} |")

    # paired contrasts
    print()
    print("## Paired contrasts (task level, 95% bootstrap)")
    for c in CS[1:]:
        s = metrics("topk2_endo", c)
        h = metrics("topk2_b2c", c)
        s0 = metrics("topk2_endo", "0.0")
        h0 = metrics("topk2_b2c", "0.0")
        if not (s and h and s0 and h0):
            continue
        ids = sorted(set(s["reference_overlap_using_llm_raw"]) &
                     set(h["reference_overlap_using_llm_raw"]) &
                     set(s0["reference_overlap_using_llm_raw"]) &
                     set(h0["reference_overlap_using_llm_raw"]))
        d_soft = [s["reference_overlap_using_llm_raw"][i] - s0["reference_overlap_using_llm_raw"][i] for i in ids]
        d_hard = [h["reference_overlap_using_llm_raw"][i] - h0["reference_overlap_using_llm_raw"][i] for i in ids]
        did = [a - b for a, b in zip(d_hard, d_soft)]
        lo, hi = boot(d_hard)
        print(f"- hard {c}−0: {statistics.mean(d_hard):+.2f} [{lo:+.2f}, {hi:+.2f}] "
              f"(soft {statistics.mean(d_soft):+.2f}); DiD {statistics.mean(did):+.2f}")

    # follow rates
    print()
    print("## Follow / contact structure")
    for c in CS:
        for label, prefix in [("soft", "topk2_endo"), ("hard", "topk2_b2c")]:
            outdir = R / f"{prefix}{c}_outputs"
            if not outdir.exists():
                continue
            rows = parse_follow(str(outdir), c)
            named = [r for r in rows if r["kind"] in ("wrong", "correct")]
            followed = sum(r["followed"] for r in named) / len(named) if named else float("nan")
            wrong = [r for r in rows if r["kind"] == "wrong"]
            wf = sum(r["followed"] for r in wrong) / len(wrong) if wrong else float("nan")
            contacts = statistics.mean(r["n_contacts"] for r in rows) if rows else float("nan")
            print(f"- {label} c={c}: n={len(rows)} contacts={contacts:.2f} "
                  f"follow|named={followed:.3f} follow|wrong={wf:.3f}")


if __name__ == "__main__":
    main()
