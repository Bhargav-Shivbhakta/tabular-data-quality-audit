"""Collect every number used in the poster from the saved results."""
import json, sys, glob, os
import numpy as np, pandas as pd

R = sys.argv[1]
OUT = sys.argv[2]


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return [None, None, None]
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


MAIN = ["no_clean", "random", "fixed_pipeline", "rule_based", "greedy", "best_fixed_proxy", "best_fixed_truth",
        "condition_specific", "tabular_q", "dqn", "double_dqn", "dueling_dqn", "oracle_upper_bound"]
ABL = ["dqn", "dqn[no_q]", "dqn[no_u]", "dqn[no_l]", "dqn[no_c]", "dqn[util_only]", "dqn[oracle]"]
MET = ["repair_score", "error_reduction", "false_mod_rate", "retention", "dup_recall", "J", "steps"]
out = {}
for ds in ["adult", "bc"]:
    d = {}
    res = pd.read_csv(f"{R}/{ds}/E5_test_results.csv")
    d["n_test_rows"] = int(len(res))
    d["splits"] = res.split.value_counts().to_dict()
    d["n_instances"] = {s: int(res[res.split == s][["condition", "severity", "inst_seed"]].drop_duplicates().shape[0]) for s in res.split.unique()}
    tab = {}
    for m in MAIN + ABL:
        g = res[res.method == m]
        if g.empty:
            continue
        tab[m] = {k: boot(g[k]) for k in MET if k in g}
        tab[m]["by_split"] = {s: {k: float(g[g.split == s][k].mean()) for k in ["repair_score", "error_reduction", "false_mod_rate", "retention", "J"]}
                              for s in g.split.unique()}
    d["methods"] = tab
    d["verdict"] = json.load(open(f"{R}/{ds}/H1_verdict.json"))
    # per-condition repair for dqn vs strongest conventional vs condition_specific
    d["by_condition"] = res[res.method.isin(["dqn", "fixed_pipeline", "rule_based", "best_fixed_truth", "condition_specific"])] \
        .groupby(["condition", "method"])["repair_score"].mean().unstack().round(4).to_dict()
    # training logs
    tr = {}
    for f in glob.glob(f"{R}/{ds}/train_logs/*.json"):
        L = json.load(open(f)); algo, var, seed = os.path.basename(f)[:-5].split("__")
        tr.setdefault(f"{algo}__{var}", []).append({"final": L["eval_return"][-1], "sec": L["seconds"], "episodes": len(L["episode"])})
    d["training"] = {k: {"n": len(v), "final_mean": float(np.mean([x["final"] for x in v])),
                         "final_min": float(min(x["final"] for x in v)), "final_max": float(max(x["final"] for x in v)),
                         "minutes_mean": float(np.mean([x["sec"] for x in v]) / 60), "episodes": sorted({x["episodes"] for x in v})}
                     for k, v in tr.items()}
    d["weights"] = json.load(open(f"{R}/{ds}/reward_weights.json"))["weights"]
    d["weight_selection"] = pd.read_csv(f"{R}/{ds}/E0_weight_selection.csv")[["w_q", "w_u", "w_l", "w_c", "val_J"]].round(4).to_dict("records")
    s = json.load(open(f"{R}/{ds}/search_sequences.json"))
    d["search"] = {"best_fixed_truth": s["best_fixed_truth"], "best_fixed_proxy": s["best_fixed_proxy"], "condition_specific": s["condition_specific"]}
    d["manifest"] = json.load(open(f"{R}/{ds}/manifest.json"))["dataset"]
    # DQ results
    e2 = pd.read_csv(f"{R}/{ds}/E2_detection.csv")
    d["detection"] = e2.groupby("detector")[["precision", "recall", "f1"]].mean().round(4).to_dict("index")
    b = pd.read_csv(f"{R}/{ds}/E3b_dq_before_after.csv")
    d["before_after"] = b.set_index("method").drop(columns=["table", "n"]).round(4).to_dict("index")
    o = pd.read_csv(f"{R}/{ds}/E6_order_summary.csv")
    d["order"] = o.groupby("condition")[["min", "max", "range"]].mean().round(4).to_dict("index")
    dn = pd.read_csv(f"{R}/{ds}/E5_downstream.csv")
    d["downstream_f1"] = dn.pivot_table(index="method", columns="model", values="f1").round(4).to_dict("index")
    sev = pd.read_csv(f"{R}/{ds}/E10b_severity.csv")
    d["severity"] = sev[sev.method.isin(["no_clean", "fixed_pipeline", "rule_based", "best_fixed_truth", "dqn"])][["method", "severity", "repair_score", "false_mod_rate"]].round(4).to_dict("records")
    p1 = pd.read_csv(f"{R}/{ds}/E1_profile_raw.csv")
    d["profile_columns"] = p1.columns.tolist()
    d["native_defects"] = json.load(open(f"{R}/{ds}/E1_native_defects.json"))
    if os.path.exists(f"{R}/{ds}/E12_subgroups.csv"):
        sg = pd.read_csv(f"{R}/{ds}/E12_subgroups.csv")
        d["subgroups"] = sg[sg.method.isin(["dqn", "fixed_pipeline", "rule_based"])].groupby(["method", "attribute", "group"])[["repair_score", "error_reduction", "false_mod_rate", "n_rows"]].mean().round(4).reset_index().to_dict("records")
    out[ds] = d
json.dump(out, open(OUT, "w"), indent=1, default=float)
print("written", OUT)
