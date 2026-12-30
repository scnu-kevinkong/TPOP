#!/usr/bin/env python3
"""2x2 table (contact budget x referral visibility) for PEOPLEJOIN-QA 500.

Reads the official metrics JSONs of four arms, prints Match by condition,
paired differences with organization-clustered bootstrap, and the
difference-in-differences that is the core mechanism test:

    interaction = (k2_visible - k2_masked) - (k5_visible - k5_masked)

Positive interaction means the pointer matters more when the budget is tight,
which is the substitution claim.  The script also reports the same quantity on
the redirection and division subsets.

Usage:
  python3 two_by_two.py --config arms.json
"""
import argparse
import json
import os
import random
import statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "peoplejoin", "peoplejoin", "data", "peoplejoin-qa")


def load_attrs():
    attrs = {}
    with open(os.path.join(DATA, "test.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            attrs[d["datum_id"]] = {
                "redirection": bool(d.get("datum_attributes", {}).get("datum_requires_redirection_handling")),
                "division": bool(d.get("datum_attributes", {}).get("datum_requires_accessing_subtable_division")),
                "unanswerable": bool(d.get("datum_attributes", {}).get("datum_is_unanswerable")),
                "tenant": d["tenant_id"],
            }
    return attrs


def boot_ci(values, groups, n=5000, seed=11):
    """Organization-clustered bootstrap of the mean."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for v, g in zip(values, groups):
        by[g].append(v)
    keys = list(by)
    est = statistics.mean(values)
    stats = []
    for _ in range(n):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        vals = [v for k in pick for v in by[k]]
        stats.append(statistics.mean(vals))
    stats.sort()
    return est, stats[int(0.025 * n)], stats[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON: arm -> metrics path")
    args = ap.parse_args()
    arms = json.load(open(args.config))
    raw = {}
    for name, path in arms.items():
        if not os.path.exists(path):
            print(f"[skip] {name}: no metrics at {path}")
            continue
        raw[name] = json.load(open(path))["reference_overlap_using_llm_raw"]
    if not raw:
        raise SystemExit("no metrics found")

    attrs = load_attrs()
    ids = [i for i in raw[list(raw)[0]] if i in attrs]
    print(f"tasks={len(ids)} arms={list(raw)}")

    def sub(rows, cond):
        if cond == "all":
            return rows
        return [i for i in rows if attrs[i][cond]]

    print("\n== Match by condition")
    header = ["arm"] + ["all", "redirection", "division", "unanswerable"]
    print(" | ".join(f"{h:>12s}" for h in header))
    for name, r in raw.items():
        row = [name]
        for c in header[1:]:
            sel = sub(ids, c)
            row.append(f"{statistics.mean(r[i] for i in sel):12.2f}")
        print(" | ".join(f"{v:>12s}" for v in row))

    print("\n== paired differences (organization-clustered 95% CI)")
    pairs = [
        ("k2_visible", "k5_visible"),
        ("k2_masked", "k2_visible"),
        ("k5_masked", "k5_visible"),
    ]
    for a, b in pairs:
        if a not in raw or b not in raw:
            continue
        vals = [raw[a][i] - raw[b][i] for i in ids]
        groups = [attrs[i]["tenant"] for i in ids]
        est, lo, hi = boot_ci(vals, groups)
        print(f"{a:11s} - {b:11s}  {est:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]")

    print("\n== difference-in-differences: pointer effect, tight minus wide budget")
    need = ["k2_visible", "k2_masked", "k5_visible", "k5_masked"]
    if all(n in raw for n in need):
        for cond in ["all", "redirection", "division"]:
            sel = sub(ids, cond)
            vals = [
                (raw["k2_visible"][i] - raw["k2_masked"][i])
                - (raw["k5_visible"][i] - raw["k5_masked"][i])
                for i in sel
            ]
            groups = [attrs[i]["tenant"] for i in sel]
            est, lo, hi = boot_ci(vals, groups)
            print(f"{cond:12s} n={len(sel):3d}  {est:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]")
    else:
        missing = [n for n in need if n not in raw]
        print("waiting for arms:", missing)


if __name__ == "__main__":
    main()
