#!/usr/bin/env python3
"""Merged (57 original + 42 extra = 99 task) hard-vs-soft analysis for c in {0, 0.5}."""
import json
import random
import statistics
from pathlib import Path

R = Path("/root/work/ICML2027/peoplejoin/runs/reactive_official")
ANN = Path("/root/work/ICML2027/analysis")


def raw(prefix, c, extra=False):
    tag = "topk2_" + (prefix + c if not extra else prefix + c)
    # original: topk2_endo0.5 / topk2_b2c0.5 ; extra tags: topk2_xendo0.5 / topk2_xb2c0.5
    p = R / f"{tag}_metrics.json"
    if not p.exists():
        return None
    return json.load(open(p))["reference_overlap_using_llm_raw"]


def full(prefix, c):
    a = raw(prefix, c) or {}
    x = raw("x" + prefix, c) or {}
    out = dict(a)
    out.update(x)
    return out


def kinds(c, extra=False):
    f = f"probe_extra_c{c}.json" if extra else f"probe_c{c}.json"
    return {e["datum_id"]: e["name_kind"] for e in json.load(open(ANN / f))}


def boot(d, n=10000, seed=20261214):
    rng = random.Random(seed)
    bs = sorted(statistics.mean([d[rng.randrange(len(d))] for _ in d]) for _ in range(n))
    return bs[int(0.025 * n)], bs[int(0.975 * n)]


def main():
    for budget, pref in [("hard", "b2c"), ("soft", "endo")]:
        m0 = full(pref, "0.0")
        m5 = full(pref, "0.5")
        if not m0 or not m5:
            print(budget, "missing metrics")
            continue
        ids = sorted(set(m0) & set(m5))
        k = dict(kinds("0.0"))
        k.update(kinds("0.0", extra=True))
        k.update(kinds("0.5"))
        k.update(kinds("0.5", extra=True))
        d = [m5[i] - m0[i] for i in ids]
        lo, hi = boot(d)
        print(f"\n== {budget}  n={len(ids)}  c=0: {statistics.mean(m0[i] for i in ids):.2f}  "
              f"c=0.5: {statistics.mean(m5[i] for i in ids):.2f}  diff {statistics.mean(d):+.2f} [{lo:+.2f},{hi:+.2f}]")
        for kind in ["wrong", "correct"]:
            sub = [i for i in ids if k.get(i) == kind]
            if not sub:
                continue
            dd = [m5[i] - m0[i] for i in sub]
            l, h = boot(dd)
            print(f"   {kind:7s} n={len(sub):2d}: {statistics.mean(dd):+.2f} [{l:+.2f},{h:+.2f}] "
                  f"(c=0.5 {statistics.mean(m5[i] for i in sub):.1f}, c=0 {statistics.mean(m0[i] for i in sub):.1f})")
        globals()[pref] = (ids, k, m0, m5)

    if "b2c" in globals() and "endo" in globals():
        ids, k, h0, h5 = globals()["b2c"]
        _, _, s0, s5 = globals()["endo"]
        print("\n== DiD (hard minus soft), by injected name kind")
        for kind in ["wrong", "correct"]:
            sub = [i for i in ids if k.get(i) == kind]
            dd = [(h5[i] - h0[i]) - (s5[i] - s0[i]) for i in sub]
            l, h = boot(dd)
            print(f"   {kind:7s} n={len(sub):2d}: DiD {statistics.mean(dd):+.2f} [{l:+.2f},{h:+.2f}]")


if __name__ == "__main__":
    main()
