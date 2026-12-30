#!/usr/bin/env python3
"""Re-check the visibility contrast under the 70B judge on the same 100 items."""
import json

R = "/root/work/ICML2027/peoplejoin/runs/reactive_official/"


def raw(name):
    return json.load(open(R + name))["reference_overlap_using_llm_raw"]


v27 = raw("topk2_full_metrics.json")
m27 = raw("topk2_mask_metrics.json")
v70 = raw("topk2_judge100_70b_metrics.json")
m70 = raw("topk2_judge100_mask_70b_metrics.json")
ids = sorted(set(v70) & set(m70) & set(v27) & set(m27))
print("paired items:", len(ids))


def effect(a, b):
    return sum(a[i] - b[i] for i in ids) / len(ids)


e27 = effect(v27, m27)
e70 = effect(v70, m70)
print(f"27B judge: visible-masked = {e27:+.2f}")
print(f"70B judge: visible-masked = {e70:+.2f}")
print(f"means 27B v/m: {sum(v27[i] for i in ids)/len(ids):.1f}/{sum(m27[i] for i in ids)/len(ids):.1f}")
print(f"means 70B v/m: {sum(v70[i] for i in ids)/len(ids):.1f}/{sum(m70[i] for i in ids)/len(ids):.1f}")
