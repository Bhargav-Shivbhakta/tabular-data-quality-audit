"""Report figures (vector PDF) drawn directly from the result files."""
import glob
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
COL = {"dqn": "#2a78d6", "double_dqn": "#6250d6", "dueling_dqn": "#1baf7a", "tabular_q": "#eda100",
       "fixed_pipeline": "#52514e", "rule_based": "#9a9893", "best_fixed_truth": "#eb6834"}
LAB = {"dqn": "DQN", "double_dqn": "Double DQN", "dueling_dqn": "Dueling DQN", "tabular_q": "Tabular Q-learning",
       "fixed_pipeline": "Hand-designed pipeline", "rule_based": "Rule-based", "best_fixed_truth": "Best fixed (searched)",
       "greedy": "Greedy", "condition_specific": "Condition-specific"}
DS = {"adult": "Adult", "bc": "Breast Cancer"}
plt.rcParams.update({
    "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "legend.frameon": False, "lines.linewidth": 1.8,
    "savefig.bbox": "tight", "pdf.fonttype": 42})


def boot(x, n=1000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


# Figure 1: learning curves
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
for ax, ds in zip(axes, DS):
    for algo in ("tabular_q", "dqn", "double_dqn", "dueling_dqn"):
        L = [json.load(open(p)) for p in sorted(glob.glob(f"{R}/{ds}/train_logs/{algo}__main__seed*.json"))]
        x = np.array(L[0]["eval_episode"])
        Y = np.array([l["eval_return"][:len(x)] for l in L])
        ax.plot(x, Y.mean(0), color=COL[algo], label=f"{LAB[algo]}")
        ax.fill_between(x, Y.min(0), Y.max(0), color=COL[algo], alpha=0.12, linewidth=0)
    ax.set_title(DS[ds])
    ax.set_xlabel("Training episode")
    if ds == "adult":
        ax.set_ylim(-3, 2.2)
axes[0].set_ylabel("Validation return (no exploration)")
axes[1].legend(loc="lower right", fontsize=7.5)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_learning.pdf")
plt.close(fig)

# Figure 2: repair score by split, with bootstrap CIs over instances
order = ["fixed_pipeline", "rule_based", "best_fixed_truth", "tabular_q", "dqn", "double_dqn", "dueling_dqn"]
splits = [("in_distribution", "Training rates"), ("heldout_severity", "Unseen 15% rate"), ("heldout_mixture", "Unseen mixture")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for ax, ds in zip(axes, DS):
    r = pd.read_csv(f"{R}/{ds}/E5_test_results.csv")
    r = r[r.method.isin(order)]
    w = 0.11
    for i, m in enumerate(order):
        ys, lo, hi = [], [], []
        for sp, _ in splits:
            g = r[(r.method == m) & (r.split == sp)].groupby(["condition", "severity", "inst_seed"])["repair_score"].mean()
            a, b, c = boot(g.values)
            ys.append(a); lo.append(a - b); hi.append(c - a)
        xs = np.arange(3) + (i - 3) * w
        ax.bar(xs, ys, w * 0.92, color=COL[m], label=LAB[m], edgecolor="white", linewidth=0.4)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1)
    ax.set_xticks(range(3), [s[1] for s in splits])
    ax.grid(axis="x", visible=False)
    ax.set_title(DS[ds])
axes[0].set_ylabel("Repair accuracy")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=7, fontsize=6.8, bbox_to_anchor=(0.5, -0.06), handlelength=1.2, columnspacing=0.9)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(f"{OUT}/fig_splits.pdf")
plt.close(fig)

# Figure 3: action heatmap for DQN, both datasets
SHORT = {"impute_median": "median imp.", "impute_knn": "KNN imp.", "impute_mode": "mode imp.",
         "impute_groupwise": "group imp.", "clip_conservative": "clip 3 IQR", "clip_moderate": "clip 1.5 IQR",
         "iforest_to_missing": "IForest", "fix_typos": "fix typos", "rule_repair_linked": "linked repair",
         "dedup_exact": "exact dedup", "dedup_near": "near dedup", "drop_violations": "drop rows", "STOP": "STOP"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.35, 1]})
for ax, ds in zip(axes, DS):
    d = pd.read_csv(f"{R}/{ds}/E9_action_sequences.csv")
    d = d[d.method == "dqn"]
    tab = d.groupby(["condition", "action"])["count"].sum().unstack(fill_value=0)
    tab = tab.div(tab.sum(axis=1), axis=0)
    tab = tab[[c for c in tab.columns if tab[c].max() >= 0.05]]
    tab.columns = [SHORT.get(c, c) for c in tab.columns]
    tab.index = [i.replace("unseen_mix", "unseen mixture").replace("_", " ") for i in tab.index]
    ax.imshow(tab.to_numpy(), cmap="Blues", vmin=0, vmax=0.6, aspect="auto")
    ax.set_xticks(range(tab.shape[1]), tab.columns, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(tab.shape[0]), tab.index if ds == "adult" else tab.index, fontsize=7)
    ax.grid(False)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.iat[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if v > 0.33 else INK)
    ax.set_title(DS[ds])
fig.tight_layout()
fig.savefig(f"{OUT}/fig_actions.pdf")
plt.close(fig)

# Figure 4: severity
meths = ["fixed_pipeline", "rule_based", "best_fixed_truth", "tabular_q", "dqn", "double_dqn", "dueling_dqn"]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
for ax, ds in zip(axes, DS):
    v = pd.read_csv(f"{R}/{ds}/E10b_severity.csv")
    p = v.pivot_table(index="severity", columns="method", values="repair_score")
    for m in meths:
        ax.plot(p.index * 100, p[m], color=COL[m], marker="o", markersize=3.5, label=LAB[m],
                linestyle="--" if m in ("fixed_pipeline", "rule_based", "best_fixed_truth") else "-")
    ax.axvspan(13.5, 16.5, color=GRID, alpha=0.6, linewidth=0)
    ax.set_xticks([5, 10, 15, 20])
    ax.set_xlabel("Error rate (%)  -  shaded: unseen in training")
    ax.set_title(DS[ds])
axes[0].set_ylabel("Repair accuracy")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=7, fontsize=6.8, bbox_to_anchor=(0.5, -0.08), handlelength=1.8, columnspacing=0.9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f"{OUT}/fig_severity.pdf")
plt.close(fig)
print("ok")
