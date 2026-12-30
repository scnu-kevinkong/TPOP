#!/usr/bin/env python3
"""Compare the 27B judge and the 70B judge on the same 100 answers."""
import json

R = "/root/work/ICML2027/peoplejoin/runs/reactive_official/"


def raw(name):
    return json.load(open(R + name))["reference_overlap_using_llm_raw"]


a = raw("topk2_full_metrics.json")          # 27B judge scores
b = raw("topk2_judge100_70b_metrics.json")  # 70B judge scores
ids = sorted(set(a) & set(b))
print("paired items:", len(ids))

cats = [0, 50, 100]
def cat(v):
    return min(cats, key=lambda c: abs(v - c))

pa = [cat(a[i]) for i in ids]
pb = [cat(b[i]) for i in ids]

agree = sum(1 for x, y in zip(pa, pb) if x == y) / len(ids)
print(f"exact agreement (0/50/100): {agree:.3f}")

# quadratic weighted kappa
n = len(ids)
mat = [[0] * 3 for _ in range(3)]
for x, y in zip(pa, pb):
    mat[cats.index(x)][cats.index(y)] += 1
w = [[((i - j) ** 2) / 4 for j in range(3)] for i in range(3)]
row = [sum(mat[i]) for i in range(3)]
col = [sum(mat[i][j] for i in range(3)) for j in range(3)]
obs = sum(w[i][j] * mat[i][j] for i in range(3) for j in range(3))
exp = sum(w[i][j] * row[i] * col[j] / n for i in range(3) for j in range(3))
kappa = 1 - obs / exp
print(f"quadratic weighted kappa: {kappa:.3f}")

# Pearson on the raw 0/50/100 scores
ma = sum(pa) / n
mb = sum(pb) / n
cov = sum((x - ma) * (y - mb) for x, y in zip(pa, pb))
va = sum((x - ma) ** 2 for x in pa) ** 0.5
vb = sum((y - mb) ** 2 for y in pb) ** 0.5
print(f"pearson r: {cov / (va * vb):.3f}")
print(f"mean 27B={ma:.1f}  70B={mb:.1f}")
