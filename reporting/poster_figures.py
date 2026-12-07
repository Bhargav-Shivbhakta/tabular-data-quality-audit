"""Poster figures (vector PDF) drawn directly from the result files."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9893", "#e6e4df"
C = {"before": "#c9c6bf", "fixed_pipeline": "#52514e", "rule_based": "#9a9893", "best_fixed_truth": "#eb6834",
     "dqn": "#2a78d6", "dueling_dqn": "#1baf7a"}
LAB = {"before": "Before cleaning", "fixed_pipeline": "Hand pipeline", "rule_based": "Rule-based",
       "best_fixed_truth": "Best fixed (searched)", "dqn": "DQN", "dueling_dqn": "Dueling DQN"}
DS = {"adult": "Adult", "bc": "Breast Cancer"}
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "legend.frameon": False, "savefig.bbox": "tight",
    "pdf.fonttype": 42})

# 1. Native defects in raw Adult
p = pd.read_csv(f"{R}/adult/E1_profile_raw.csv")
p = p[p.missing > 0].sort_values("missing")
fig, ax = plt.subplots(figsize=(6.2, 2.2))
ax.barh(p.column, p.missing, color="#2a78d6", height=0.55)
for y, (v, r) in enumerate(zip(p.missing, p.missing_rate)):
    ax.text(v + 40, y, f"{v:,} ({r:.1%})", va="center", fontsize=10, color=INK)
ax.set_xlabel("Cells marked \"?\" in the published Adult data")
ax.set_xlim(0, p.missing.max() * 1.35)
ax.grid(axis="y", visible=False)
fig.savefig(f"{OUT}/p_native.pdf")
plt.close(fig)

# 2. Detection precision / recall / F1 (pooled over numeric-error conditions)
fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.8), sharey=True)
dets = ["Rules(range)", "IQR", "MAD", "IsolationForest"]
names = {"Rules(range)": "Range rules", "IQR": "IQR", "MAD": "Robust z (MAD)", "IsolationForest": "Isolation Forest"}
cols = {"precision": "#52514e", "recall": "#2a78d6", "f1": "#eb6834"}
d_all = json.load(open(sys.argv[3]))
for ax, ds in zip(axes, DS):
    det = d_all[ds]["detection"]
    x = np.arange(len(dets))
    for i, m in enumerate(["precision", "recall", "f1"]):
        ax.bar(x + (i - 1) * 0.26, [det[k][m] for k in dets], 0.25, color=cols[m], label=m.capitalize() if m != "f1" else "F1")
    ax.set_xticks(x, [names[k] for k in dets], rotation=15)
    ax.set_title(DS[ds])
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Score")
axes[1].legend(loc="upper right", fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/p_detection.pdf")
plt.close(fig)

# 3. Residual defects before / after (in-distribution, 10% rate etc. as stored)
keys = [("residual_missing_cells", "Missing cells"), ("residual_rule_violations", "Rule violations"),
        ("residual_duplicate_rows", "Duplicate rows")]
order = ["before", "fixed_pipeline", "rule_based", "best_fixed_truth", "dqn"]
fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.9))
for ax, ds in zip(axes, DS):
    b = pd.read_csv(f"{R}/{ds}/E3b_dq_before_after.csv").set_index("method")
    x = np.arange(len(keys))
    for i, m in enumerate(order):
        vals = [b.loc[m, k] for k, _ in keys]
        ax.bar(x + (i - 2) * 0.16, vals, 0.15, color=C[m], label=LAB[m])
    ax.set_xticks(x, [k[1] for k in keys])
    ax.set_title(DS[ds])
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Residual defects per row")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=9.5, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f"{OUT}/p_before_after.pdf")
plt.close(fig)

# 4. Order sensitivity: repair accuracy of every ordering of the same operations
fig, ax = plt.subplots(figsize=(6.2, 2.4))
rows = []
for ds in DS:
    o = pd.read_csv(f"{R}/{ds}/E6_order_summary.csv").groupby("condition")[["min", "max"]].mean()
    for cond, r in o.iterrows():
        rows.append((f"{DS[ds]}: {cond.replace('_', ' ')}", r["min"], r["max"]))
for y, (lab, lo, hi) in enumerate(rows):
    ax.plot([lo, hi], [y, y], color=MUTED, linewidth=3, solid_capstyle="round")
    ax.plot([lo], [y], "o", color="#eb6834", markersize=7)
    ax.plot([hi], [y], "o", color="#2a78d6", markersize=7)
    ax.text(hi + 0.012, y, f"range {hi - lo:.2f}", va="center", fontsize=9.5, color=INK)
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.set_xlabel("Repair accuracy: worst (orange) to best (blue) order")
ax.set_xlim(0, 0.9)
ax.grid(axis="y", visible=False)
fig.savefig(f"{OUT}/p_order.pdf")
plt.close(fig)

# 5. Subgroup repair accuracy on Adult
s = pd.read_csv(f"{R}/adult/E12_subgroups.csv")
s = s[s.method.isin(["fixed_pipeline", "rule_based", "dqn"])]
g = s.groupby(["attribute", "group", "method"])["repair_score"].mean().unstack()
g = g.loc[[("sex", "Female"), ("sex", "Male"), ("race", "Asian-Pac-Islander"), ("race", "Black"), ("race", "White")]]
fig, ax = plt.subplots(figsize=(6.2, 2.4))
x = np.arange(len(g))
for i, m in enumerate(["fixed_pipeline", "rule_based", "dqn"]):
    ax.bar(x + (i - 1) * 0.26, g[m], 0.25, color=C[m], label=LAB[m])
ax.set_xticks(x, [k[1].replace("Asian-Pac-Islander", "Asian-Pac.") for k in g.index])
ax.set_ylabel("Repair accuracy")
ax.set_ylim(0.4, 0.62)
ax.grid(axis="x", visible=False)
ax.legend(ncol=3, fontsize=9.5, loc="upper left")
fig.savefig(f"{OUT}/p_subgroups.pdf")
plt.close(fig)
g.round(3).to_csv(f"{OUT}/p_subgroups.csv")
print("ok")
