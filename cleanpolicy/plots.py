"""Charts for the poster (PNG, 200 dpi).

Colour rules: one neutral ink for baselines, one highlight hue for learned (RL) policies; series
colours follow the entity (fixed map, never by rank); single y-axis per chart; legends whenever
there are two or more series.
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9893", "#e6e4df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ENTITY = {"dqn": SERIES[0], "double_dqn": SERIES[6], "dueling_dqn": SERIES[2], "tabular_q": SERIES[3],
          "best_fixed_truth": SERIES[1]}
RL = {"tabular_q", "dqn", "double_dqn", "dueling_dqn"}
ORDER = ["no_clean", "random", "fixed_pipeline", "rule_based", "greedy", "best_fixed_proxy",
         "best_fixed_truth", "condition_specific", "tabular_q", "dqn", "double_dqn", "dueling_dqn",
         "oracle_upper_bound"]
LABEL = {"no_clean": "No cleaning", "random": "Random", "fixed_pipeline": "Fixed pipeline",
         "rule_based": "Rule-based", "greedy": "Greedy", "best_fixed_proxy": "Best fixed seq. (proxy)",
         "best_fixed_truth": "Best fixed seq. (tuned)", "condition_specific": "Condition-specific seq.",
         "tabular_q": "Tabular Q-learning", "dqn": "DQN", "double_dqn": "Double DQN",
         "dueling_dqn": "Dueling DQN", "oracle_upper_bound": "Oracle (upper bound)"}


def _style():
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
        "savefig.bbox": "tight", "lines.linewidth": 2})


def _save(fig, out, name):
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    p = os.path.join(out, "figures", name)
    fig.savefig(p)
    plt.close(fig)
    return p


def _hbar(ax, labels, vals, lo, hi, colors):
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, height=0.6, edgecolor="white", linewidth=2)
    err = np.vstack([np.clip(vals - lo, 0, None), np.clip(hi - vals, 0, None)])
    ax.errorbar(vals, y, xerr=err, fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def methods_chart(out):
    p = os.path.join(out, "E5_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    for metric, title, fname in [("repair_score", "Repair score (higher is better)", "E5_repair_score.png"),
                                 ("error_reduction", "Share of numeric damage undone (higher is better)", "E3_error_reduction.png"),
                                 ("false_mod_rate", "Correct cells damaged (lower is better)", "E4_false_modification.png"),
                                 ("J", "Overall objective J (repair - damage - lost rows)", "E5_objective_J.png")]:
        d = s[(s.split == "in_distribution") & ~s.method.str.contains(r"\[")].copy()
        d["k"] = d.method.map(lambda m: ORDER.index(m) if m in ORDER else 50)
        d = d.sort_values("k")
        fig, ax = plt.subplots(figsize=(7, 0.38 * len(d) + 1.2))
        colors = [ENTITY.get(m, SERIES[0]) if m in RL else (SERIES[1] if m == "best_fixed_truth" else MUTED) for m in d.method]
        _hbar(ax, [LABEL.get(m, m) for m in d.method], d[metric].to_numpy(), d[metric + "_lo"].to_numpy(),
              d[metric + "_hi"].to_numpy(), colors)
        ax.set_xlabel(f"{metric} (mean, 95% bootstrap CI, held-out test instances)")
        ax.set_title(title)
        _save(fig, out, fname)


def shift_chart(out):
    p = os.path.join(out, "E5_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    keep = [m for m in ["fixed_pipeline", "rule_based", "best_fixed_truth", "tabular_q", "dqn", "double_dqn", "dueling_dqn"] if m in set(s.method)]
    splits = [x for x in ["in_distribution", "heldout_severity", "heldout_mixture"] if x in set(s.split)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / max(len(splits), 1)
    split_col = {"in_distribution": SERIES[0], "heldout_severity": SERIES[1], "heldout_mixture": SERIES[2]}
    x = np.arange(len(keep))
    for i, sp in enumerate(splits):
        d = s[s.split == sp].set_index("method").reindex(keep)
        ax.bar(x + i * w - 0.4 + w / 2, d.repair_score, width=w, color=split_col[sp], label=sp.replace("_", " "),
               edgecolor="white", linewidth=2)
    ax.set_xticks(x, [LABEL.get(m, m) for m in keep], rotation=20, ha="right")
    ax.set_ylabel("Repair score")
    ax.set_title("Generalization: in-distribution vs held-out corruption (E10)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    _save(fig, out, "E10_generalization.png")


def learning_curves(out):
    logs = sorted(glob.glob(os.path.join(out, "train_logs", "*__main__seed*.json")))
    if not logs:
        return
    by = {}
    for p in logs:
        algo = os.path.basename(p).split("__")[0]
        by.setdefault(algo, []).append(json.load(open(p)))
    fig, ax = plt.subplots(figsize=(7, 4))
    for algo, L in by.items():
        x = np.array(L[0]["eval_episode"])
        Y = np.array([l["eval_return"][:len(x)] for l in L if len(l["eval_return"]) >= len(x)])
        m = Y.mean(0)
        ax.plot(x, m, color=ENTITY.get(algo, INK2), label=f"{LABEL.get(algo, algo)} (n={len(Y)} seeds)")
        if len(Y) > 1:
            ax.fill_between(x, Y.min(0), Y.max(0), color=ENTITY.get(algo, INK2), alpha=0.15, linewidth=0)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Greedy return on validation instances")
    ax.set_title("Learning curves, main reward (E7/E9); band = min-max over seeds")
    ax.legend()
    _save(fig, out, "E7_learning_curves.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for algo, L in by.items():
        if algo == "tabular_q":
            continue
        tl = [np.array(l["diag"]["td_loss"]) for l in L if l["diag"]["td_loss"]]
        if not tl:
            continue
        n = min(map(len, tl))
        m = np.mean([t[:n] for t in tl], axis=0)
        k = max(1, n // 50)
        sm = np.convolve(m, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(len(sm)) * 10, sm, color=ENTITY.get(algo, INK2), label=LABEL.get(algo, algo))
    ax.set_xlabel("Gradient update")
    ax.set_ylabel("TD loss (Huber, smoothed)")
    ax.set_title("TD loss during training (E7)")
    ax.legend()
    _save(fig, out, "E7_td_loss.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for algo, L in by.items():
        if algo == "tabular_q":
            continue
        qm = [np.array(l["diag"]["q_mean"]) for l in L if l["diag"]["q_mean"]]
        if not qm:
            continue
        n = min(map(len, qm))
        m = np.mean([t[:n] for t in qm], axis=0)
        k = max(1, n // 50)
        sm = np.convolve(m, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(len(sm)) * 10, sm, color=ENTITY.get(algo, INK2), label=LABEL.get(algo, algo))
    ax.set_xlabel("Gradient update")
    ax.set_ylabel("Mean Q(s, a) of sampled actions")
    ax.set_title("Q-value estimates: overestimation check (Double vs DQN)")
    ax.legend()
    _save(fig, out, "E9_q_values.png")


def reward_ablation_chart(out):
    p = os.path.join(out, "E5_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    d = s[(s.split == "in_distribution") & (s.method.str.startswith("dqn"))].copy()
    if len(d) < 2:
        return
    d["label"] = d.method.map(lambda m: "main reward" if m == "dqn" else m[4:-1])
    order = ["main reward", "no_q", "no_u", "no_l", "no_c", "util_only", "oracle"]
    d["k"] = d.label.map(lambda x: order.index(x) if x in order else 99)
    d = d.sort_values("k")
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.4 * len(d) + 1.4))
    for ax, metric, title in [(axes[0], "repair_score", "Repair score"), (axes[1], "false_mod_rate", "Correct cells damaged")]:
        colors = [SERIES[7] if l == "oracle" else (SERIES[0] if l == "main reward" else MUTED) for l in d.label]
        _hbar(ax, d.label.tolist(), d[metric].to_numpy(), d[metric + "_lo"].to_numpy(), d[metric + "_hi"].to_numpy(), colors)
        ax.set_title(title)
    axes[1].set_yticklabels([])
    axes[0].set_ylabel("DQN reward variant (oracle = diagnostic upper bound)")
    fig.suptitle("Reward ablations (E8), held-out test instances", color=INK, fontweight="bold")
    _save(fig, out, "E8_reward_ablations.png")


def order_chart(out):
    p = os.path.join(out, "E6_order_sensitivity.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    if d.empty:
        return
    conds = list(dict.fromkeys(d.condition))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    data = [d[d.condition == c].repair_score.dropna().to_numpy() for c in conds]
    bp = ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, medianprops={"color": INK})
    for b in bp["boxes"]:
        b.set(facecolor="#d6e6f8", edgecolor=SERIES[0])
    for i, arr in enumerate(data, 1):
        ax.scatter(arr, np.full(len(arr), i) + np.random.default_rng(0).uniform(-0.12, 0.12, len(arr)),
                   s=12, color=SERIES[0], zorder=3)
    ax.set_yticks(range(1, len(conds) + 1), [c.replace("mixed_", "").replace("_", " + ") for c in conds])
    ax.set_xlabel("Repair score of each ordering of the same 4 actions")
    ax.set_title("Cleaning order changes the result (E6)")
    _save(fig, out, "E6_order_sensitivity.png")


def detection_chart(out):
    p = os.path.join(out, "E2_detection.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p).groupby(["detector", "condition"])[["auc_pr", "precision", "recall", "f1"]].mean().reset_index()
    dets = list(dict.fromkeys(d.detector))
    conds = list(dict.fromkeys(d.condition))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    w = 0.8 / len(conds)
    for i, c in enumerate(conds):
        v = d[d.condition == c].set_index("detector").reindex(dets)
        ax.bar(np.arange(len(dets)) + i * w - 0.4 + w / 2, v.f1, width=w, color=SERIES[i], label=c,
               edgecolor="white", linewidth=2)
    ax.set_xticks(np.arange(len(dets)), dets)
    ax.set_ylabel("F1 for finding corrupted numeric cells")
    ax.set_title("Error detection quality by detector (E2)")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    _save(fig, out, "E2_detection_f1.png")


def dq_dimensions_chart(out):
    p = os.path.join(out, "E1_dq_dimensions.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p).set_index("table")
    dims = ["completeness", "validity", "consistency", "uniqueness", "plausibility"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / len(d)
    for i, (name, row) in enumerate(d.iterrows()):
        ax.bar(np.arange(len(dims)) + i * w - 0.4 + w / 2, row[dims], width=w, color=SERIES[i % 8], label=name,
               edgecolor="white", linewidth=2)
    lo = max(0.0, float(d[dims].values.min()) - 0.05)
    ax.set_ylim(lo, 1.005)
    ax.set_xticks(np.arange(len(dims)), dims)
    ax.set_ylabel("Score (1 = perfect)")
    ax.set_title("Data-quality dimensions before cleaning (E1)")
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _save(fig, out, "E1_dq_dimensions.png")


def downstream_chart(out):
    p = os.path.join(out, "E5_downstream.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    d = d[(d.model == "lr") & (d.method != "clean_reference")]
    if d.empty:
        return
    g = d.groupby("method")[["f1", "repair_score"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for _, r in g.iterrows():
        c = ENTITY.get(r.method, SERIES[7] if "util_only" in r.method else MUTED)
        ax.scatter(r.repair_score, r.f1, s=60, color=c, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(LABEL.get(r.method, r.method), (r.repair_score, r.f1), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color=INK2)
    ref = pd.read_csv(p)
    ref = ref[(ref.method == "clean_reference") & (ref.model == "lr")]
    if len(ref):
        ax.axhline(ref.f1.iloc[0], color=MUTED, linestyle="--", linewidth=1)
        ax.annotate("clean data", (ax.get_xlim()[0], ref.f1.iloc[0]), xytext=(4, 4), textcoords="offset points",
                    fontsize=8, color=INK2)
    ax.set_xlabel("Repair score (true correctness)")
    ax.set_ylabel("Downstream macro-F1 (logistic regression)")
    ax.set_title("Model accuracy vs true repair (utility-correctness gap)")
    _save(fig, out, "E5_accuracy_vs_correctness.png")


def subgroup_chart(out):
    p = os.path.join(out, "E12_subgroups.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    keep = [m for m in ["fixed_pipeline", "best_fixed_truth", "dqn"] if m in set(d.method)]
    if not keep:
        return
    g = d[d.method.isin(keep)].groupby(["attribute", "group", "method"])["repair_score"].mean().reset_index()
    groups = list(dict.fromkeys(zip(g.attribute, g.group)))
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(groups) * len(keep) / 2 + 2))
    h = 0.8 / len(keep)
    for i, m in enumerate(keep):
        v = [g[(g.attribute == a) & (g.group == gr) & (g.method == m)].repair_score.mean() for a, gr in groups]
        ax.barh(np.arange(len(groups)) + i * h - 0.4 + h / 2, v, height=h,
                color=MUTED if m == "fixed_pipeline" else ENTITY.get(m, SERIES[1]), label=LABEL.get(m, m))
    ax.set_yticks(np.arange(len(groups)), [f"{a}: {gr}" for a, gr in groups])
    ax.invert_yaxis()
    ax.set_xlabel("Repair score")
    ax.set_title("Repair quality by subgroup (E12)")
    ax.legend(ncol=len(keep), loc="upper center", bbox_to_anchor=(0.5, -0.14))
    _save(fig, out, "E12_subgroups.png")


def headroom_chart(out):
    p = os.path.join(out, "E15_headroom_summary.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(d) + 1.4))
    _hbar(ax, d.condition.tolist(), d["mean"].to_numpy(), d["lo"].to_numpy(), d["hi"].to_numpy(), [SERIES[2]] * len(d))
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_xlabel("Headroom in J: condition-specific minus best fixed sequence (95% CI)")
    ax.set_title("Adaptivity headroom: how much can adapting help? (E15)")
    _save(fig, out, "E15_headroom.png")


def action_heatmap(out):
    p = os.path.join(out, "E9_action_sequences.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    d = d[d.method == "dqn"]
    if d.empty:
        return
    tab = d.groupby(["condition", "action"])["count"].sum().unstack(fill_value=0)
    tab = tab.div(tab.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(tab) + 1.8))
    im = ax.imshow(tab.to_numpy(), cmap="Blues", vmin=0, vmax=max(0.01, float(tab.to_numpy().max())), aspect="auto")
    ax.set_xticks(range(len(tab.columns)), tab.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(tab.index)), tab.index)
    ax.grid(False)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.iat[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.5 * tab.to_numpy().max() else INK)
    fig.colorbar(im, ax=ax, fraction=0.03, label="Share of DQN actions")
    ax.set_title("What DQN does for each error type (E9, held-out test instances)")
    _save(fig, out, "E9_action_heatmap.png")


def before_after_chart(out):
    p = os.path.join(out, "E3b_dq_before_after.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p).set_index("method")
    keep = [m for m in ["before", "fixed_pipeline", "best_fixed_truth", "dqn"] if m in d.index]
    col = {"before": MUTED, "fixed_pipeline": INK2, "best_fixed_truth": SERIES[1], "dqn": SERIES[0]}
    lab = {"before": "Corrupted (before cleaning)", **LABEL}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [5, 3]})
    for ax, dims, title, ylab in [
            (axes[0], ["completeness", "validity", "consistency", "uniqueness", "plausibility"],
             "Data-quality dimensions (1 = perfect)", "Score"),
            (axes[1], ["residual_missing_cells", "residual_rule_violations", "residual_duplicate_rows"],
             "Residual defects (lower is better)", "Per row")]:
        w = 0.8 / len(keep)
        x = np.arange(len(dims))
        for i, m in enumerate(keep):
            ax.bar(x + i * w - 0.4 + w / 2, d.loc[m, dims], width=w, color=col[m], label=lab.get(m, m),
                   edgecolor="white", linewidth=2)
        ax.set_xticks(x, [c.replace("residual_", "").replace("_", " ") for c in dims], rotation=15, ha="right")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        if dims[0] == "completeness":
            lo = max(0.0, float(d.loc[keep, dims].values.min()) - 0.05)
            ax.set_ylim(lo, 1.005)
        else:
            ax.set_ylim(0, float(d.loc[keep, dims].values.max()) * 1.25 + 1e-9)
            for i, m in enumerate(keep):
                for j, v in enumerate(d.loc[m, dims]):
                    ax.text(j + i * w - 0.4 + w / 2, v, f" {v:.2f}", ha="center", va="bottom", fontsize=7, color=INK2, rotation=90)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(keep), loc="upper center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Data quality before and after cleaning (E3b, in-distribution test tables)", fontweight="bold", y=1.03)
    _save(fig, out, "E3b_dq_before_after.png")


def severity_chart(out):
    p = os.path.join(out, "E10b_severity.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    keep = [m for m in ["no_clean", "fixed_pipeline", "best_fixed_truth", "tabular_q", "dqn"] if m in set(d.method)]
    col = {"no_clean": MUTED, "fixed_pipeline": INK2, **ENTITY}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, metric, title in [(axes[0], "repair_score", "Repair score by error rate"),
                              (axes[1], "false_mod_rate", "Correct cells damaged by error rate")]:
        for m in keep:
            g = d[d.method == m].sort_values("severity")
            x = g.severity * 100
            ax.plot(x, g[metric], marker="o", markersize=5, color=col.get(m, SERIES[4]), label=LABEL.get(m, m))
            if m in ("dqn", "best_fixed_truth"):
                ax.fill_between(x, g[metric + "_lo"], g[metric + "_hi"], color=col[m], alpha=0.12, linewidth=0)
        ax.axvline(15, color=MUTED, linestyle=":", linewidth=1)
        ax.set_xlabel("Error rate (%)  -  15% is held out from training")
        ax.set_title(title)
        ax.set_xticks([5, 10, 15, 20])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Repair performance across corruption severity (E10b; bands: 95% CI for DQN and best fixed sequence)",
                 fontweight="bold", y=1.03)
    _save(fig, out, "E10b_severity.png")


def all_plots(out):
    _style()
    for f in (dq_dimensions_chart, detection_chart, order_chart, learning_curves, methods_chart,
              reward_ablation_chart, shift_chart, downstream_chart, subgroup_chart, headroom_chart,
              action_heatmap, before_after_chart, severity_chart):
        try:
            f(out)
        except Exception as exc:  # a missing stage should not stop the other charts
            print(f"[plots] {f.__name__} skipped: {exc}")
    figs = sorted(glob.glob(os.path.join(out, "figures", "*.png")))
    print(f"[plots] {len(figs)} charts in {os.path.join(out, 'figures')}")
