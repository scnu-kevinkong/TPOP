import json, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
R='/root/work/ICML2027/peoplejoin/runs/reactive_official/'
def m(f): return json.load(open(R+f))['reference_overlap_using_llm_raw']
def cell(a,b):
    A,B=m(a),m(b); ids=sorted(set(A)&set(B))
    return statistics.mean(A[i] for i in ids), statistics.mean(B[i] for i in ids)
sets={
 '27B (held-out)':[('k=2','topk2_cqa_hv_metrics.json','topk2_cqa_hm_metrics.json'),
                   ('k=5','topk2_cqa_h5out_v_metrics.json','topk2_cqa_h5out_m_metrics.json'),
                   ('k=5 + holder','topk2_cqa_h5in_v_metrics.json','topk2_cqa_h5in_m_metrics.json')],
 '70B (held-out)':[('k=2','topk2_h70_hv_metrics.json','topk2_h70_hm_metrics.json'),
                   ('k=5','topk2_h70_h5out_v_metrics.json','topk2_h70_h5out_m_metrics.json'),
                   ('k=5 + holder','topk2_h70_h5in_v_metrics.json','topk2_h70_h5in_m_metrics.json')]}
fig,axes=plt.subplots(1,2,figsize=(9,3.1),sharey=True)
for ax,(name,cells) in zip(axes,sets.items()):
    x=np.arange(len(cells)); vis=[cell(a,b)[0] for _,a,b in cells]; mask=[cell(a,b)[1] for _,a,b in cells]
    ax.bar(x-0.18, vis, 0.36, label='name visible', color='#2b6cb0')
    ax.bar(x+0.18, mask, 0.36, label='name masked', color='#c53030')
    for i,(v,mv) in enumerate(zip(vis,mask)):
        ax.text(i-0.18, v+2, f'{v:.0f}', ha='center', fontsize=7)
        ax.text(i+0.18, mv+2, f'{mv:.0f}', ha='center', fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cells], fontsize=7)
    ax.set_title(name, fontsize=8); ax.set_ylim(0,60)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
axes[0].set_ylabel('Match', fontsize=8)
axes[0].legend(fontsize=7, frameon=False, loc='upper right')
fig.tight_layout()
fig.savefig('/root/work/ICML2027/paper/fig4.pdf', bbox_inches='tight')
fig.savefig('/tmp/fig4.png', dpi=140, bbox_inches='tight')
print('wrote fig4')
