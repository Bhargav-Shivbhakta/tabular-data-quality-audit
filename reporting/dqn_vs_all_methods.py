"""DQN against every conventional method on the held-out test tables.

Same paired bootstrap as the H1 test (cleanpolicy.experiments). Writes
results/<dataset>/H1_vs_all_methods.csv. Usage: python reporting/dqn_vs_all_methods.py
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cleanpolicy.experiments import _paired, CONVENTIONAL

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
for ds in ("adult", "bc"):
    res = pd.read_csv(os.path.join(ROOT, ds, "E5_test_results.csv"))
    held = res[res.split.astype(str).str.startswith("heldout")]
    rows = []
    for comp in [c for c in CONVENTIONAL if c in set(held.method)]:
        p = _paired(held, "dqn", comp)
        if p:
            rows.append({"dataset": ds, "method": "dqn", "comparator": comp, "diff_mean": round(p["diff_mean"], 4),
                         "ci95_low": round(p["ci95"][0], 4), "ci95_high": round(p["ci95"][1], 4), "n_pairs": p["n_pairs"],
                         "significant": p["ci95"][0] > 0 or p["ci95"][1] < 0})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, ds, "H1_vs_all_methods.csv"), index=False)
    print(out.to_string(index=False))
