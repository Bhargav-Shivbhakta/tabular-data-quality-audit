"""Order sensitivity within groups of orderings that executed the same set of operations.

Usage: python reporting/e6_within_set.py <results_dir>

E6_order_summary.csv gives the repair-score range over all 24 orderings of a table. Some orderings skip an
operation (for example a second imputer once nothing is missing), so they do not run the same operations.
This script groups the orderings of each table by the set of operations actually executed, takes the
repair-score range within each group, and reports the largest such range per table.
"""
import os
import sys

import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "results"
for ds in ("adult", "bc"):
    p = os.path.join(R, ds, "E6_order_sensitivity.csv")
    if not os.path.exists(p):
        continue
    o = pd.read_csv(p)
    o["executed_set"] = o["executed"].astype(str).map(lambda t: "-".join(sorted(t.split("-"))))
    g = (o.groupby(["condition", "seed", "executed_set"])["repair_score"]
         .agg(lambda x: x.max() - x.min())
         .groupby(["condition", "seed"]).max()
         .rename("max_within_set_range").reset_index())
    g["all_orderings_range"] = (o.groupby(["condition", "seed"])["repair_score"]
                                .agg(lambda x: x.max() - x.min()).values)
    out = os.path.join(R, ds, "E6_order_within_set.csv")
    g.round(4).to_csv(out, index=False)
    print(f"{ds}:\n{g.round(3).to_string(index=False)}\n-> {out}\n")
