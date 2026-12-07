"""Evaluator: the ONLY module that reads the hidden truth of a CorruptedInstance.

Primary metric (frozen contract)
  repair_score = mean(T_num, A_cat) over applicable components, on corrupted cells only
    T_num : share of corrupted numeric cells restored within 0.1 x training SD
    A_cat : exact-match rate on corrupted categorical cells
  Cells of rows that were deleted count as NOT repaired.

Secondary metrics
  mae / rmse (corrupted numeric cells still present and non-missing), residual_missing,
  false_mod_rate (originally-correct cells that were changed), preservation = 1 - false_mod_rate,
  retention (original rows kept), dup_recall / dup_precision (entity level), objective J.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .corruption import CorruptedInstance
from .schema import Schema

TOL_SD = 0.1
ERR_CAP = 3.0  # error (in training-SD units) assigned to a missing or deleted value, and the cap on any error


def _equal(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=object)
    b = np.asarray(b, dtype=object)
    out = np.zeros(len(a), dtype=bool)
    for i, (x, y) in enumerate(zip(a, b)):
        if isinstance(x, float) and np.isnan(x):
            out[i] = isinstance(y, float) and np.isnan(y)
        else:
            out[i] = x == y
    return out


def evaluate(cleaned: pd.DataFrame, inst: CorruptedInstance, schema: Schema, sd: Dict[str, float],
             rows: Optional[pd.Index] = None) -> Dict[str, float]:
    """Score a cleaned table against the truth. `rows` restricts to a subset of original rows."""
    t = inst._truth
    clean, mask = t.clean, t.mask
    orig = clean.index if rows is None else rows
    cl = cleaned.loc[~cleaned.index.duplicated()]
    alive = orig.isin(cl.index)                                   # original rows still present
    got = cl.reindex(orig)
    res: Dict[str, float] = {}

    num, cat = schema.numeric, schema.categorical
    err_red = np.nan
    n_tot = c_tot = 0
    num_hits = cat_hits = 0
    errs = np.array([])
    resid = 0
    changed = total_ok = 0
    if num:
        M = mask.loc[orig, num].to_numpy()
        C = clean.loc[orig, num].to_numpy(dtype=float)
        G = got[num].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        sdv = np.array([max(sd.get(c, 1.0), 1e-9) for c in num])
        with np.errstate(invalid="ignore"):
            D = np.abs(G - C)
        live = M & alive[:, None]
        n_tot = int(M.sum())
        num_hits = int((live & (D <= TOL_SD * sdv)).sum())
        resid += int((live & np.isnan(G)).sum())
        errs = (D / sdv)[live & ~np.isnan(G)]
        # soft numeric repair: share of the damage undone (errors capped at ERR_CAP SD;
        # a missing or deleted value counts as ERR_CAP)
        Dirty = inst.dirty.loc[~inst.dirty.index.duplicated()].reindex(orig)[num].to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            e_before = np.where(np.isnan(Dirty), ERR_CAP, np.minimum(np.abs(Dirty - C) / sdv, ERR_CAP))
            e_after = np.where(np.isnan(G) | ~alive[:, None], ERR_CAP, np.minimum(D / sdv, ERR_CAP))
        eb, ea = e_before[M].sum(), e_after[M].sum()
        err_red = 1 - ea / eb if eb > 0 else np.nan
        ok = ~M & alive[:, None]
        total_ok += int(ok.sum())
        changed += int((ok & ~(D <= 1e-6 * sdv)).sum())
    if cat:
        M = mask.loc[orig, cat].to_numpy()
        C = clean.loc[orig, cat].astype(object).to_numpy()
        G = got[cat].astype(object).to_numpy()
        Cn, Gn = pd.isna(C), pd.isna(G)
        eq = (C == G) | (Cn & Gn)
        live = M & alive[:, None]
        c_tot = int(M.sum())
        cat_hits = int((live & eq).sum())
        resid += int((live & Gn).sum())
        ok = ~M & alive[:, None]
        total_ok += int(ok.sum())
        changed += int((ok & ~eq).sum())

    T_num = num_hits / n_tot if n_tot else np.nan
    A_cat = cat_hits / c_tot if c_tot else np.nan
    comps = [x for x in (T_num, A_cat) if not np.isnan(x)]
    res["T_num"] = T_num
    res["A_cat"] = A_cat
    res["error_reduction"] = err_red
    res["repair_score"] = float(np.mean(comps)) if comps else np.nan
    res["corrupted_cells"] = n_tot + c_tot
    res["mae_sd"] = float(np.mean(errs)) if len(errs) else np.nan
    res["rmse_sd"] = float(np.sqrt(np.mean(np.square(errs)))) if len(errs) else np.nan
    res["residual_missing"] = resid / max(n_tot + c_tot, 1)
    res["false_mod_rate"] = changed / max(total_ok, 1)
    res["preservation"] = 1 - res["false_mod_rate"]
    res["retention"] = float(alive.sum()) / max(len(orig), 1)

    # ---- duplicates (entity level): a pair is resolved when exactly one of the two rows remains
    pairs = t.dup_pairs
    if rows is None and pairs:
        kept = set(cleaned.index)
        resolved = sum(1 for cp, src in pairs.items() if (cp in kept) != (src in kept))
        res["dup_recall"] = resolved / len(pairs)
        removed = set(inst.dirty.index) - kept
        copies_of: Dict[int, list] = {}
        for cp, src in pairs.items():
            copies_of.setdefault(src, []).append(cp)
        good = sum(1 for r in removed if r in pairs or any(cp in kept for cp in copies_of.get(r, [])))
        res["dup_precision"] = good / len(removed) if removed else np.nan
    else:
        res["dup_recall"] = np.nan
        res["dup_precision"] = np.nan
    res["rows_removed"] = int(len(inst.dirty) - len(cleaned))

    # objective used to select sequences with truth (search baselines, oracle) and for the oracle reward
    # J: soft quality gain over applicable components (numeric error reduction, categorical exact
    # match, duplicate recall) minus damage to correct cells and lost original rows.
    comps = [v for v in (res["error_reduction"], res["A_cat"], res["dup_recall"]) if not np.isnan(v)]
    base = float(np.mean(comps)) if comps else 0.0
    res["J"] = base - 2.0 * res["false_mod_rate"] - 1.0 * max(0.0, 1 - res["retention"])
    return res


def evaluate_subgroups(cleaned, inst, schema: Schema, sd) -> pd.DataFrame:
    rows = []
    clean = inst._truth.clean
    for col in schema.subgroup_cols:
        for g, idx in clean.groupby(col).groups.items():
            if len(idx) < 20:
                continue
            r = evaluate(cleaned, inst, schema, sd, rows=pd.Index(idx))
            rows.append({"attribute": col, "group": g, "n_rows": len(idx), **r})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ downstream utility
def make_model(schema: Schema, kind: str = "lr", seed: int = 0) -> Pipeline:
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=5))])
    trans = []
    if schema.numeric:
        trans.append(("num", num, schema.numeric))
    if schema.categorical:
        trans.append(("cat", cat, schema.categorical))
    pre = ColumnTransformer(trans)
    if kind == "lr":
        clf = LogisticRegression(max_iter=300)
    else:
        clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed, min_samples_leaf=2)
    return Pipeline([("pre", pre), ("clf", clf)])


def _prep(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    X = df[schema.features].copy()
    for c in schema.numeric:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    for c in schema.categorical:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    if X[schema.numeric].isna().all().any() if schema.numeric else False:
        X[schema.numeric] = X[schema.numeric].fillna(0.0)
    return X


def downstream(train_df: pd.DataFrame, test_df: pd.DataFrame, schema: Schema, kind: str = "lr",
               seed: int = 0) -> Dict[str, float]:
    """Fit on (cleaned) training data, evaluate on the untouched test split with true labels."""
    y_tr = (train_df[schema.target] == schema.positive_label).astype(int)
    y_te = (test_df[schema.target] == schema.positive_label).astype(int)
    if y_tr.nunique() < 2:
        return {"f1": np.nan, "auc": np.nan}
    model = make_model(schema, kind, seed)
    model.fit(_prep(train_df, schema), y_tr)
    Xte = _prep(test_df, schema)
    p = model.predict_proba(Xte)[:, 1]
    return {"f1": float(f1_score(y_te, (p >= 0.5).astype(int), average="macro")),
            "auc": float(roc_auc_score(y_te, p)) if y_te.nunique() > 1 else np.nan}
