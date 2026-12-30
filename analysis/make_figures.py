#!/usr/bin/env python3
"""Generate Figures 1-3 for the ACL submission (frozen numbers)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/root/work/ICML2027/paper"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 300})

# ---------------- Figure 1 ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
ax = axes[0]
q = np.array([8.9, 35.5, 62.1, 77.6]) / 100.0
x = 1 - q
y = np.array([9.90, 7.50, 3.10, 1.30])
err = np.array([[9.90 - 5.98, 7.50 - 4.35, 3.10 - 0.10, 1.30 + 0.61],
                [14.11 - 9.90, 10.83 - 7.50, 6.29 - 3.10, 3.27 - 1.30]])
ax.errorbar(x, y, yerr=err, fmt="o", color="#1f4e79", capsize=2, ms=4)
xs = np.linspace(0, 1, 50)
ax.plot(xs, 10.64 * xs, "--", color="#c0504d", lw=1)
ax.set_xlabel(r"$1-q(k)$ (directory mass not covered)")
ax.set_ylabel(r"$\Delta_{\mathrm{ref}}(k)$ (Match points)")
ax.set_title("Substitution law ($V$=10.64, $R^2$=0.947)", fontsize=8)
ax.set_xlim(0.15, 0.98)
ax.set_ylim(0, 16)

ax = axes[1]
labels = ["redirection", "division"]
k2 = [51.5, 1.3]
k5 = [10.5, -2.1]
pos = np.arange(2)
ax.bar(pos - 0.18, k2, 0.34, label="k=2", color="#1f4e79")
ax.bar(pos + 0.18, k5, 0.34, label="k=5", color="#9dc3e6")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(pos)
ax.set_xticklabels(labels)
ax.set_ylabel("pointer effect (visible $-$ masked)")
ax.legend(frameon=False, fontsize=7)
ax.set_title("Double dissociation (27B)", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 2 ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
ax = axes[0]
c = np.array([0.0, 0.5, 0.6, 0.8, 1.0])
r = np.array([0.474, 0.402, 0.440, 0.528, 0.857])
ci_lo = np.array([0.470, 0.300, 0.338, 0.427, 0.857])
ci_hi = np.array([0.477, 0.502, 0.541, 0.629, 0.858])
ax.errorbar(c, r, yerr=[r - ci_lo, ci_hi - r], fmt="o-", color="#1f4e79",
            capsize=2, ms=4, lw=1, label="observed")
ax.axhline(0.474, ls=":", color="#7f7f7f", lw=1, label="no-name baseline")
ax.plot(c, 0.474 + 0.383 * c, "--", color="#c0504d", lw=1, label="linear expectation")
ax.set_xlabel("manipulated coverage $c$")
ax.set_ylabel("$r_{\\mathrm{post}}$")
ax.set_ylim(0.2, 0.95)
ax.legend(frameon=False, fontsize=6.5)
ax.set_title("(a) manipulation axis", fontsize=8)

ax = axes[1]
ch = np.array([0.438, 0.484, 0.594, 1.000])
rp = np.array([0.402, 0.440, 0.528, 0.857])
ax.scatter(ch, rp, color="#1f4e79", s=22, zorder=3, label="coverage levels")
xx = np.linspace(0.35, 1.02, 50)
ax.plot(xx, 0.047 + 0.810 * xx, "-", color="#c0504d", lw=1,
        label=r"$w+(r_{full}-w)\hat c$")
ax.axhline(0.474, ls=":", color="#7f7f7f", lw=1)
ax.axvline(0.526, ls="--", color="#e2a03f", lw=1, label=r"empirical $c^\star$")
ax.axvline(0.553, ls="-.", color="#7f9a3f", lw=1, label=r"theory $p/r_{full}$")
ax.set_xlabel(r"correct-naming probability $\hat c$")
ax.set_ylabel("$r_{\\mathrm{post}}$")
ax.set_ylim(0.2, 0.95)
ax.legend(frameon=False, fontsize=6)
ax.set_title("(b) mechanism axis", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 3 ----------------
fig, ax = plt.subplots(figsize=(3.4, 2.6))
frontier = [(1.94, 69.90, "k=2"), (2.34, 72.70, "BEA"), (2.59, 74.60, "k=3"),
            (2.97, 76.30, "k=4"), (3.23, 76.50, "k=5")]
xs = [p[0] for p in frontier]
ys = [p[1] for p in frontier]
ax.plot(xs, ys, "o-", color="#1f4e79", ms=4, lw=1, label="budget frontier")
for xx, yy, name in frontier:
    ax.annotate(name, (xx, yy), textcoords="offset points", xytext=(3, 4), fontsize=7)
ax.scatter([1.94], [70.70], marker="*", s=90, color="#c0504d", zorder=5,
           label="masked+clarify")
ax.scatter([1.95], [65.80], marker="s", s=26, color="#e2a03f", zorder=5,
           label="conditional broaden")
ax.scatter([1.94], [64.50], marker="^", s=30, color="#7f7f7f", zorder=5,
           label="random expand")
ax.scatter([1.94], [70.50], marker="v", s=30, color="#6a3d9a", zorder=5,
           label="clarify+broaden cascade")
ax.set_xlabel("contacts / task")
ax.set_ylabel("Match")
ax.set_ylim(60, 80)
ax.legend(frameon=False, fontsize=6.5, loc="lower right")
ax.set_title("Equal-budget frontier", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3.pdf", bbox_inches="tight")
plt.close(fig)
print("wrote fig1.pdf fig2.pdf fig3.pdf")
