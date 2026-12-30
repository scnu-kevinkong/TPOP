#!/usr/bin/env python3
"""End-to-end c curve from the 285-trace rerun (official judge)."""
import json, random, statistics, sys
from pathlib import Path

R = Path("/root/work/ICML2027/peoplejoin/runs/reactive_official")
CS = ["0.0", "0.5", "0.6", "0.8", "1.0"]


def load(c):
    p = R / f"topk2_endo{c}_metrics.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    return d["reference_overlap_using_llm_raw"]


def boot_mean_ci(vals, n=4000, seed=20261214):
    rng = random.Random(seed)
    out = []
    k = len(vals)
    for _ in range(n):
        s = [vals[rng.randrange(k)] for _ in range(k)]
        out.append(statistics.mean(s))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n)]


def main():
    data = {c: load(c) for c in CS}
    have = [c for c in CS if data[c]]
    if not have:
        print("no metrics yet")
        return 1
    ids = sorted(set.intersection(*[set(data[c]) for c in have]))
    print(f"conditions={have} n_common={len(ids)}")
    print()
    print("| c | n | 官方均分(0-100) | 恢复率=满分占比 | ≥50 占比 | 95% CI(均分) |")
    print("|---|---:|---:|---:|---:|---|")
    rows = {}
    for c in have:
        v = [data[c][i] for i in ids]
        m = statistics.mean(v)
        rows[c] = v
        lo, hi = boot_mean_ci(v)
        p100 = sum(1 for x in v if x >= 99.999) / len(v)
        p50 = sum(1 for x in v if x >= 50) / len(v)
        print(f"| {c} | {len(v)} | {m:.2f} | {p100:.3f} | {p50:.3f} | [{lo:.2f}, {hi:.2f}] |")
    print()
    # paired deltas vs c=0
    base = rows[have[0]]
    for c in have[1:]:
        d = [a - b for a, b in zip(rows[c], base)]
        rng = random.Random(7)
        bs = sorted(statistics.mean([d[rng.randrange(len(d))] for _ in d]) for _ in range(4000))
        print(f"{c} - {have[0]}: {statistics.mean(d):+.2f}  CI [{bs[100]:+.2f}, {bs[3900]:+.2f}]")
    # monotonic check
    print()
    monotone = all(
        statistics.mean(rows[have[i]]) <= statistics.mean(rows[have[i + 1]]) + 1e-9
        for i in range(len(have) - 1)
    )
    print("monotone:", monotone)
    return 0


if __name__ == "__main__":
    sys.exit(main())
