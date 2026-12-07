"""Builds LaTeX table bodies from numbers.json so every reported figure comes from the result files."""
import json
import sys

d = json.load(open(sys.argv[1]))
out = sys.argv[2]

NAMES = {
    "no_clean": "No cleaning", "random": "Random actions", "fixed_pipeline": "Hand-designed pipeline",
    "rule_based": "Rule-based", "greedy": "Greedy (one-step)", "best_fixed_proxy": "Best fixed (proxy search)",
    "best_fixed_truth": "Best fixed (searched)", "condition_specific": "Condition-specific$^\\dagger$",
    "tabular_q": "Tabular Q-learning", "dqn": "DQN", "double_dqn": "Double DQN", "dueling_dqn": "Dueling DQN",
    "oracle_upper_bound": "Oracle upper bound$^\\dagger$",
}
ABL = {"dqn": "Full reward", "dqn[no_q]": "No quality term", "dqn[no_u]": "No utility term",
       "dqn[no_l]": "No loss penalty", "dqn[no_c]": "No step cost", "dqn[util_only]": "Utility only",
       "dqn[oracle]": "Oracle reward$^\\dagger$"}


def f(x, k=3):
    return f"{x:.{k}f}"


def mc(v):
    return f"{v[0]:.3f}"


lines = []


def main_table(ds):
    m = d[ds]["methods"]
    rows = []
    for key in NAMES:
        if key not in m:
            continue
        v = m[key]
        rs = v["repair_score"]
        cells = [NAMES[key], f"{rs[0]:.3f} {{\\scriptsize[{rs[1]:.3f}, {rs[2]:.3f}]}}",
                 mc(v["error_reduction"]), mc(v["false_mod_rate"]), mc(v["retention"]),
                 mc(v["dup_recall"]), mc(v["J"]), f"{v['steps'][0]:.1f}"]
        if key in ("tabular_q",):
            rows.append("\\midrule")
        if key == "oracle_upper_bound":
            rows.append("\\midrule")
        rows.append(" & ".join(cells) + " \\\\")
    return "\n".join(rows)


def abl_table():
    rows = []
    for key, name in ABL.items():
        a, b = d["adult"]["methods"][key], d["bc"]["methods"][key]
        rows.append(" & ".join([name] + [mc(a[k]) for k in ("repair_score", "false_mod_rate", "retention")]
                               + [f"{a['steps'][0]:.1f}"]
                               + [mc(b[k]) for k in ("repair_score", "false_mod_rate", "retention")]
                               + [f"{b['steps'][0]:.1f}"]) + " \\\\")
    return "\n".join(rows)


def verdict_table(which):
    rows = []
    for ds, dn in (("adult", "Adult"), ("bc", "Breast Cancer")):
        v = d[ds]["verdict"][which]
        meths = [x for x in ("tabular_q", "dqn", "double_dqn", "dueling_dqn") if x in v]
        for meth in meths:
            r = v[meth]
            rows.append(" & ".join([dn if meth == meths[0] else "", NAMES[meth], NAMES[r["comparator"]].replace("$^\\dagger$", ""),
                                    f"{r['diff_mean']:+.3f}", f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]",
                                    str(r["n_pairs"]), f"{r['preservation']:.3f}",
                                    "Yes" if r["supported"] else "No"]) + " \\\\")
        rows.append("\\midrule")
    return "\n".join(rows[:-1])


def split_table():
    rows = []
    for key in ("fixed_pipeline", "rule_based", "best_fixed_truth", "tabular_q", "dqn", "double_dqn", "dueling_dqn"):
        cells = [NAMES[key]]
        for ds in ("adult", "bc"):
            bs = d[ds]["methods"][key]["by_split"]
            for sp in ("in_distribution", "heldout_severity", "heldout_mixture"):
                cells.append(f"{bs[sp]['repair_score']:.3f}")
        rows.append(" & ".join(cells) + " \\\\")
    return "\n".join(rows)


def train_table():
    rows = []
    for key, name in (("tabular_q__main", "Tabular Q"), ("dqn__main", "DQN"), ("double_dqn__main", "Double DQN"),
                      ("dueling_dqn__main", "Dueling DQN")):
        a, b = d["adult"]["training"][key], d["bc"]["training"][key]
        rows.append(f"{name} & {a['n']} & {a['final_mean']:.2f} & {a['minutes_mean']:.0f} & {b['n']} & {b['final_mean']:.2f} & {b['minutes_mean']:.0f} \\\\")
    return "\n".join(rows)


tabs = {
    "TabAdultMain": main_table("adult"), "TabBCMain": main_table("bc"), "TabAblation": abl_table(),
    "TabRQone": verdict_table("vs_searched_sequence"), "TabHone": verdict_table("h1"),
    "TabSplits": split_table(), "TabTrain": train_table(),
}
with open(out, "w") as fh:
    for k, v in tabs.items():
        fh.write(f"\\newcommand{{\\{k}}}{{%\n{v}\n}}\n")
print(open(out).read())
