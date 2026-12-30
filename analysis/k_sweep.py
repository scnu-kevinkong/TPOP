#!/usr/bin/env python3
"""Four-point test of the substitution law: Delta_ref(k) vs (1 - q(k)).

Arms: k in {2,3,4,5}, each with visible and masked referral names.
q(k) is the offline directory coverage of the referred holder (measured).
Fit Delta_ref(k) = V * (1 - q(k)) with one parameter and report R^2; also
report the per-k implied V, which is only constant if the law holds.
"""
import json
import os
import random
import statistics
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = os.path.join(ROOT, "peoplejoin", "runs", "reactive_official")
DATA = os.path.join(ROOT, "peoplejoin", "peoplejoin", "data", "peoplejoin-qa")
HERE = os.path.dirname(os.path.abspath(__file__))

ARMS = {
    2: ("topk2_full_metrics.json", "topk2_mask_metrics.json"),
    3: ("topk_k3_metrics.json", "topk_k3mask_metrics.json"),
    4: ("topk_k4_metrics.json", "topk_k4mask_metrics.json"),
    5: ("topk_metrics.json", "topk_mask_metrics.json"),
}
QFILE = {k: os.path.join(HERE, f"redundancy_k{k}.json") for k in ARMS}


def boot(vals, groups, n=5000, seed=13):
    rng = random.Random(seed)
    by = defaultdict(list)
    for v, g in zip(vals, groups):
        by[g].append(v)
    keys = list(by)
    est = statistics.mean(vals)
    out = []
    for _ in range(n):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        out.append(statistics.mean([x for k in pick for x in by[k]]))
    out.sort()
    return est, out[int(0.025 * n)], out[int(0.975 * n)]


def main():
    meta = {}
    for line in open(os.path.join(DATA, "test.jsonl")):
        d = json.loads(line)
        meta[d["datum_id"]] = d

    rows = {}
    for k, (vf, mf) in ARMS.items():
        pv, pm = os.path.join(RUN, vf), os.path.join(RUN, mf)
        if not (os.path.exists(pv) and os.path.exists(pm)):
            print(f"k={k}: missing {vf if not os.path.exists(pv) else mf}")
            continue
        v = json.load(open(pv))["reference_overlap_using_llm_raw"]
        m = json.load(open(pm))["reference_overlap_using_llm_raw"]
        ids = [i for i in v if i in m]
        deltas = [v[i] - m[i] for i in ids]
        groups = [meta[i]["tenant_id"] for i in ids]
        est, lo, hi = boot(deltas, groups)

        q = None
        redir = None
        if os.path.exists(QFILE[k]):
            s = json.load(open(QFILE[k]))["summary"]
            q = s["all"].get(f"named_in_top{k}_pct")
            redir = s["redirection"].get(f"named_in_top{k}_pct")
        rows[k] = {"delta": est, "lo": lo, "hi": hi, "q": q, "q_redir": redir, "n": len(ids)}
        print(f"k={k}: Delta_ref={est:+6.2f} [{lo:+6.2f},{hi:+6.2f}]  q={q}%  n={len(ids)}")

    pts = [(rows[k]["delta"], rows[k]["q"]) for k in sorted(rows) if rows[k]["q"] is not None]
    if len(pts) >= 2:
        xs = [1 - q / 100 for _, q in pts]
        ys = [d for d, _ in pts]
        xm, ym = statistics.mean(xs), statistics.mean(ys)
        num = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
        den = sum((x - xm) ** 2 for x in xs)
        slope = num / den if den else 0.0
        intercept = ym - slope * xm
        # theory-constrained fit: Delta = V*(1-q), no intercept
        V = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
        pred = [V * x for x in xs]
        ss_res = sum((y - p) ** 2 for y, p in zip(ys, pred))
        ss_tot = sum((y - ym) ** 2 for y in ys)
        r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
        print(f"\nconstrained fit Delta = V*(1-q): V={V:.2f}, R^2={r2:.3f}")
        print(f"free fit: slope={slope:.2f}, intercept={intercept:+.2f}, R^2=(see above)")
        print("implied V per k:", {k: round(rows[k]['delta'] / (1 - rows[k]['q'] / 100), 2)
                                   for k in sorted(rows) if rows[k]['q'] is not None})

    with open(os.path.join(HERE, "k_sweep.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
