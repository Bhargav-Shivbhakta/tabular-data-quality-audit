"""Data-quality dimensions and profiling.

Each dimension has an explicit formula and granularity:
  completeness  = non-missing feature cells / all feature cells                      (attribute/dataset)
  validity      = 1 - (range + domain violating cells) / checked non-missing cells   (value)
  consistency   = 1 - rows breaking a cross-field rule / rows                         (record)
  uniqueness    = 1 - exact duplicate rows / rows                                     (record/dataset)
  plausibility  = 1 - numeric cells with robust z > 3 / non-missing numeric cells     (value, statistical)
Accuracy needs ground truth and is computed by the evaluator (repair score), not here.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from ..schema import Schema
from .rules import RuleRegistry


def _floats(df: pd.DataFrame, cols) -> np.ndarray:
    try:
        return df[cols].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def robust_z(df: pd.DataFrame, cols, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """|x - median| / (1.4826 * MAD), falling back to SD (or 1) when MAD is zero."""
    X = _floats(df, cols)
    R = X if ref is None else _floats(ref, cols)
    with np.errstate(invalid="ignore", all="ignore"):
        med = np.nanmedian(R, axis=0) if R.size else np.zeros(len(cols))
        mad = np.nanmedian(np.abs(R - med), axis=0) * 1.4826 if R.size else np.zeros(len(cols))
        sd = np.nanstd(R, axis=0) if R.size else np.zeros(len(cols))
        scale = np.where(np.isfinite(mad) & (mad > 0), mad, np.where(np.isfinite(sd) & (sd > 0), sd, 1.0))
        Z = np.abs((X - med) / scale)
    return pd.DataFrame(Z, index=df.index, columns=list(cols))


def dq_dimensions(df: pd.DataFrame, schema: Schema, rules: RuleRegistry | None = None) -> Dict[str, float]:
    rules = rules or RuleRegistry(schema)
    feats = schema.features
    n_cells = df[feats].size
    miss = int(df[feats].isna().sum().sum())
    completeness = 1 - miss / max(n_cells, 1)

    checked = int(df[feats].notna().sum().sum())
    bad = 0
    if schema.numeric:
        bad += int(rules.range_violations(df).values.sum())
    if schema.categorical:
        bad += int(rules.domain_violations(df).values.sum())
    validity = 1 - bad / max(checked, 1)

    consistency = 1 - float(rules.cross_violations(df).mean()) if len(df) else 1.0
    uniqueness = 1 - float(df.duplicated(subset=feats).mean()) if len(df) else 1.0

    if schema.numeric:
        z = robust_z(df, schema.numeric)
        nn = int(z.notna().values.sum())
        plaus = 1 - int((z > 3).values.sum()) / max(nn, 1)
    else:
        plaus = 1.0
    return {"completeness": completeness, "validity": validity, "consistency": consistency,
            "uniqueness": uniqueness, "plausibility": plaus}


def profile(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Column-level profile: type, missing rate, distinct values, basic statistics."""
    rows = []
    for c in df.columns:
        s = df[c]
        r = {"column": c, "role": ("target" if c == schema.target else
                                   "numeric" if c in schema.numeric else
                                   "categorical" if c in schema.categorical else "other"),
             "missing": int(s.isna().sum()), "missing_rate": float(s.isna().mean()),
             "distinct": int(s.nunique(dropna=True))}
        if c in schema.numeric or pd.api.types.is_numeric_dtype(s):
            v = pd.to_numeric(s, errors="coerce")
            r.update({"min": v.min(), "median": v.median(), "max": v.max(), "mean": v.mean(), "sd": v.std()})
        else:
            vc = s.value_counts(dropna=True)
            r.update({"top": vc.index[0] if len(vc) else None, "top_share": float(vc.iloc[0] / max(len(s), 1)) if len(vc) else 0.0})
        rows.append(r)
    return pd.DataFrame(rows)
