"""Frozen action catalog (13 actions, IDs 0-12) and detection-only detectors.

Every action
  * fits its statistics on the data it is cleaning (what a real cleaner would see) plus the
    documented domain knowledge in the schema -- never on hidden truth
  * uses fixed presets (no continuous parameters chosen by the agent)
  * never touches the target column
  * returns the new table; `diff_stats` audits exactly what changed

An action is masked when it has nothing to act on, does not apply to the dataset, or has
already been used twice in the episode.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import KNNImputer

from .quality.profile import robust_z
from .quality.rules import RuleRegistry
from .schema import Schema

N_ACTIONS = 13
STOP = 12
MAX_USES = 2

ACTION_NAMES = [
    "impute_median", "impute_knn", "impute_mode", "impute_groupwise",
    "clip_conservative", "clip_moderate", "iforest_to_missing", "fix_typos",
    "rule_repair_linked", "dedup_exact", "dedup_near", "drop_violating_rows", "STOP",
]
ACTION_TABLE = [
    (0, "impute_median", "Training-free: median of the column in the current data", "modifies"),
    (1, "impute_knn", "KNN (k=5) on scaled numeric columns", "modifies"),
    (2, "impute_mode", "Most frequent category in the current data", "modifies"),
    (3, "impute_groupwise", "Median/mode within the schema's group column", "modifies"),
    (4, "clip_conservative", "Clip to Q1-3*IQR .. Q3+3*IQR", "modifies"),
    (5, "clip_moderate", "Clip to Q1-1.5*IQR .. Q3+1.5*IQR", "modifies"),
    (6, "iforest_to_missing", "Isolation Forest (contamination 0.05); in flagged rows set |robust z|>3 cells to missing", "modifies"),
    (7, "fix_typos", "Out-of-vocabulary value -> nearest vocabulary value within edit distance 2", "modifies"),
    (8, "rule_repair_linked", "Make linked label/code agree (code is authority when valid)", "modifies"),
    (9, "dedup_exact", "Drop exact repeats of all feature columns (keep first)", "removes rows"),
    (10, "dedup_near", "Drop near duplicates: same categories, numeric gap <= 0.05 SD", "removes rows"),
    (11, "drop_violating_rows", "Drop rows that break any registered rule", "removes rows"),
    (12, "STOP", "End the episode", "terminal"),
]


@dataclass
class Context:
    schema: Schema
    rules: RuleRegistry
    seed: int = 0
    detector: Optional["IFDetector"] = None  # fitted once per episode on the starting data


class IFDetector:
    """Isolation Forest fitted once (per episode) on observable data; flags the top 5% scores."""

    def __init__(self, df: pd.DataFrame, schema: Schema, seed: int = 0, contamination: float = 0.05):
        self.cols = schema.numeric
        x = _num(df, self.cols)
        self.med = x.median()
        self.sd = x.std(ddof=0).replace(0, 1).fillna(1)
        X = ((x - self.med) / self.sd).fillna(0.0).to_numpy()
        self.model = IsolationForest(n_estimators=50, random_state=seed).fit(X)
        self.thr = np.quantile(self.model.score_samples(X), contamination)

    def flags(self, df: pd.DataFrame) -> pd.Series:
        if len(df) == 0:
            return pd.Series(False, index=df.index)
        X = ((_num(df, self.cols) - self.med) / self.sd).fillna(0.0).to_numpy()
        return pd.Series(self.model.score_samples(X) < self.thr, index=df.index)


# ----------------------------------------------------------------------------- utilities
@lru_cache(maxsize=200_000)
def _lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 99
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _num(df, cols):
    try:
        return pd.DataFrame(df[cols].to_numpy(dtype=float), index=df.index, columns=cols)
    except (TypeError, ValueError):
        return df[cols].apply(pd.to_numeric, errors="coerce").astype(float)


def _clip_cols(schema):
    skip = set(getattr(schema, "no_clip", []) or [])
    return [c for c in schema.numeric if c not in skip]


def _iqr_bounds(df, cols, k, schema=None):
    x = _num(df, cols)
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = (q3 - q1).replace(0, np.nan).fillna(x.std(ddof=0)).fillna(0)
    lo, hi = q1 - k * iqr, q3 + k * iqr
    for c in (getattr(schema, "zero_inflated", []) or []) if schema is not None else []:
        if c not in x:
            continue
        nz = x[c][x[c].notna() & (x[c] != 0)]
        if len(nz) < 4:
            lo[c], hi[c] = -np.inf, np.inf
            continue
        a, b = nz.quantile(0.25), nz.quantile(0.75)
        r = (b - a) if b > a else nz.std(ddof=0)
        floor = schema.ranges.get(c, (0.0, None))[0]
        lo[c], hi[c] = min(floor, 0.0), b + k * r
    return lo, hi


def _scale(df, cols):
    x = _num(df, cols)
    sd = x.std(ddof=0).replace(0, 1).fillna(1)
    return (x - x.median()) / sd, sd


def near_duplicate_rows(df: pd.DataFrame, schema: Schema, thr: float = 0.05) -> pd.Series:
    """Rows (after the first of their group) that nearly duplicate an earlier row."""
    flag = pd.Series(False, index=df.index)
    if len(df) < 2:
        return flag
    feats_c = schema.categorical
    if schema.numeric:
        z, _ = _scale(df, schema.numeric)
        Z = z.to_numpy()
    else:
        Z = np.zeros((len(df), 0))
    if feats_c:
        keys = df[feats_c].astype(object).where(df[feats_c].notna(), "__NA__").astype(str).agg("|".join, axis=1).to_numpy()
    else:
        keys = np.zeros(len(df), dtype=int)
    pos = {}
    for i, k in enumerate(keys):
        pos.setdefault(k, []).append(i)
    out = np.zeros(len(df), dtype=bool)
    for idx in pos.values():
        if len(idx) < 2:
            continue
        sub = Z[idx]
        for a in range(1, len(idx)):
            if Z.shape[1] == 0:
                out[idx[a]] = True
                continue
            d = np.nanmax(np.abs(sub[:a] - sub[a]), axis=1) if a else np.array([])
            d = np.where(np.isnan(d), 0.0, d)
            if np.any((d <= thr) & ~out[np.array(idx[:a])]):
                out[idx[a]] = True
    flag[:] = out
    return flag


# ----------------------------------------------------------------------------- actions
def a_median(df, ctx):
    cols = ctx.schema.numeric
    out = df.copy()
    x = _num(out, cols)
    out[cols] = x.fillna(x.median())
    return out


def a_knn(df, ctx):
    cols = ctx.schema.numeric
    out = df.copy()
    x = _num(out, cols)
    if not x.isna().any().any():
        return out
    med, sd = x.median(), x.std(ddof=0).replace(0, 1).fillna(1)
    z = (x - med) / sd
    allnan = z.columns[z.isna().all()]
    z[allnan] = 0.0
    imp = KNNImputer(n_neighbors=5)
    zf = pd.DataFrame(imp.fit_transform(z), index=z.index, columns=z.columns)
    filled = zf * sd + med
    for c in ctx.schema.integer_cols:
        if c in filled:
            filled[c] = filled[c].round()
    out[cols] = x.where(x.notna(), filled)
    return out


def a_mode(df, ctx):
    out = df.copy()
    for c in ctx.schema.categorical:
        m = out[c].mode(dropna=True)
        if len(m):
            out[c] = out[c].where(out[c].notna(), m.iloc[0])
    return out


def a_groupwise(df, ctx):
    s = ctx.schema
    g = s.group_col
    out = df.copy()
    key = out[g].fillna("__missing__")
    for c in s.numeric:
        x = pd.to_numeric(out[c], errors="coerce").astype(float)
        gm = x.groupby(key).transform("median")
        fill = gm.fillna(x.median())
        if c in s.integer_cols:
            fill = fill.round()
        out[c] = x.where(x.notna(), fill)
    for c in s.categorical:
        if c == g:
            continue
        def _mode(v):
            m = v.mode(dropna=True)
            return m.iloc[0] if len(m) else np.nan
        gm = out[c].groupby(key).transform(_mode)
        glob = out[c].mode(dropna=True)
        fill = gm.where(gm.notna(), glob.iloc[0] if len(glob) else np.nan)
        out[c] = out[c].where(out[c].notna(), fill)
    m = out[g].mode(dropna=True)
    if len(m):
        out[g] = out[g].where(out[g].notna(), m.iloc[0])
    return out


def _clip(df, ctx, k):
    cols = _clip_cols(ctx.schema)
    out = df.copy()
    if not cols:
        return out
    lo, hi = _iqr_bounds(out, cols, k, ctx.schema)
    x = _num(out, cols)
    clipped = x.clip(lower=lo, upper=hi, axis=1)
    for c in ctx.schema.integer_cols:
        if c in clipped:
            clipped[c] = clipped[c].round()
    out[cols] = clipped
    return out


def a_clip3(df, ctx):
    return _clip(df, ctx, 3.0)


def a_clip15(df, ctx):
    return _clip(df, ctx, 1.5)


def iforest_flags(df, schema: Schema, seed: int = 0, detector: Optional[IFDetector] = None) -> pd.Series:
    if not schema.numeric or len(df) < 20:
        return pd.Series(False, index=df.index)
    if detector is not None:
        return detector.flags(df)
    z, _ = _scale(df, schema.numeric)
    X = z.fillna(0.0).to_numpy()
    model = IsolationForest(n_estimators=100, contamination=0.05, random_state=seed)
    return pd.Series(model.fit_predict(X) == -1, index=df.index)


def a_iforest(df, ctx):
    s = ctx.schema
    out = df.copy()
    flags = iforest_flags(out, s, ctx.seed, ctx.detector)
    z = robust_z(out, s.numeric)
    target = z.gt(3).fillna(False) & flags.to_numpy()[:, None]
    x = _num(out, s.numeric)
    out[s.numeric] = x.mask(target)
    return out


def a_typos(df, ctx):
    s = ctx.schema
    out = df.copy()
    for c in s.categorical:
        vocab = s.vocab.get(c, [])
        if not vocab:
            continue
        vs = set(vocab)
        col = out[c]
        bad = col.notna() & ~col.isin(vs)
        if not bad.any():
            continue
        fix = {}
        for v in col[bad].unique():
            best, bd = None, 3
            for w in vocab:
                d = _lev(str(v), w)
                if d < bd:
                    best, bd = w, d
            if best is not None and bd <= 2:
                fix[v] = best
        out.loc[bad, c] = col[bad].map(lambda v: fix.get(v, v))
    return out


def a_rule_repair(df, ctx):
    lk = ctx.schema.linked
    out = df.copy()
    lab, code = out[lk.label_col], pd.to_numeric(out[lk.code_col], errors="coerce")
    inv = lk.inverse
    valid_codes = set(lk.mapping.values())
    mapped = lab.map(lk.mapping)
    code_ok = code.isin(valid_codes)
    # code valid -> label follows the code
    fix_lab = code_ok & (mapped.isna() | (mapped != code))
    out.loc[fix_lab, lk.label_col] = code[fix_lab].map(inv)
    # code missing/invalid but label valid -> code follows the label
    fix_code = ~code_ok & mapped.notna()
    out.loc[fix_code, lk.code_col] = mapped[fix_code]
    return out


def a_dedup_exact(df, ctx):
    return df[~df.duplicated(subset=ctx.schema.features, keep="first")].copy()


def a_dedup_near(df, ctx):
    return df[~near_duplicate_rows(df, ctx.schema)].copy()


def a_drop_violating(df, ctx):
    return df[~ctx.rules.any_violation_rows(df)].copy()


ACTIONS: List[Callable] = [a_median, a_knn, a_mode, a_groupwise, a_clip3, a_clip15, a_iforest,
                           a_typos, a_rule_repair, a_dedup_exact, a_dedup_near, a_drop_violating]


# ----------------------------------------------------------------------------- masks
def has_effect(a: int, df: pd.DataFrame, ctx: Context, cache: Dict | None = None) -> bool:
    """Observable applicability test for action `a` (no hidden truth involved)."""
    s = ctx.schema
    cache = {} if cache is None else cache
    if a == STOP:
        return True
    if a in (0, 1):
        if "miss_num" in cache:
            return bool(s.numeric) and cache["miss_num"]
        return bool(s.numeric) and bool(df[s.numeric].isna().values.any())
    if a == 2:
        if "miss_cat" in cache:
            return bool(s.categorical) and cache["miss_cat"]
        return bool(s.categorical) and bool(df[s.categorical].isna().values.any())
    if a == 3:
        if "miss_num" in cache:
            return s.group_col is not None and (cache["miss_num"] or cache["miss_cat"])
        return s.group_col is not None and bool(df[s.features].isna().values.any())
    if a in (4, 5):
        cols = _clip_cols(s)
        if not cols:
            return False
        lo, hi = _iqr_bounds(df, cols, 3.0 if a == 4 else 1.5, s)
        x = _num(df, cols)
        return bool(((x.lt(lo, axis=1)) | (x.gt(hi, axis=1))).values.any())
    if a == 6:
        if not s.numeric:
            return False
        if "iforest_z" not in cache:
            flags = iforest_flags(df, s, ctx.seed, ctx.detector)
            z = robust_z(df, s.numeric)
            cache["iforest_z"] = bool((z.gt(3).fillna(False) & flags.to_numpy()[:, None]).values.any())
        return cache["iforest_z"]
    if a == 7:
        if "domain" in cache:
            return bool(s.categorical) and cache["domain"]
        return bool(s.categorical) and bool(ctx.rules.domain_violations(df).values.any())
    if a == 8:
        return s.linked is not None and bool(_linked_fixable(df, s))
    if a == 9:
        if "exact" in cache:
            return cache["exact"]
        return bool(df.duplicated(subset=s.features).any())
    if a == 10:
        if "near" not in cache:
            cache["near"] = bool(near_duplicate_rows(df, s).any())
        return cache["near"]
    if a == 11:
        if "any_viol" in cache:
            return cache["any_viol"]
        return bool(ctx.rules.any_violation_rows(df).any())
    return False


def _linked_fixable(df, s: Schema) -> bool:
    lk = s.linked
    mapped = df[lk.label_col].map(lk.mapping)
    code = pd.to_numeric(df[lk.code_col], errors="coerce")
    valid = code.isin(set(lk.mapping.values()))
    return bool(((valid & (mapped.isna() | (mapped != code))) | (~valid & mapped.notna())).any())


def action_mask(df: pd.DataFrame, ctx: Context, uses: List[int], cache: Dict | None = None) -> np.ndarray:
    m = np.zeros(N_ACTIONS, dtype=bool)
    for a in range(N_ACTIONS):
        if a != STOP and uses[a] >= MAX_USES:
            continue
        m[a] = has_effect(a, df, ctx, cache)
    m[STOP] = True
    return m


def apply_action(a: int, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    if a == STOP:
        return df
    out = ACTIONS[a](df, ctx)
    for c in ctx.schema.categorical:
        out[c] = out[c].astype(object)
    return out


def diff_stats(before: pd.DataFrame, after: pd.DataFrame, schema: Schema,
               flagged: Optional[np.ndarray] = None) -> Dict[str, int]:
    """Audit: overwritten cells (value -> different value), filled blanks, new blanks, rows removed.
    If `flagged` (bool array aligned with before[features]) is given, also counts overwrites of
    cells that looked clean (not flagged by any observable check)."""
    common = after.index.intersection(before.index)
    b, a = before.loc[common, schema.features], after.loc[common, schema.features]
    bn, an = b.isna().to_numpy(), a.isna().to_numpy()
    neq = np.zeros(bn.shape, dtype=bool)
    for j, c in enumerate(schema.features):
        if c in schema.numeric:
            bv = pd.to_numeric(b[c], errors="coerce").to_numpy(float)
            av = pd.to_numeric(a[c], errors="coerce").to_numpy(float)
            neq[:, j] = ~np.isclose(bv, av, equal_nan=True)
        else:
            bs = b[c].astype(object).where(b[c].notna(), "__NA__").astype(str).to_numpy()
            as_ = a[c].astype(object).where(a[c].notna(), "__NA__").astype(str).to_numpy()
            neq[:, j] = bs != as_
    out = {"overwritten": int((neq & ~bn & ~an).sum()), "filled": int((bn & ~an).sum()),
           "blanked": int((~bn & an).sum()), "rows_removed": int(len(before) - len(after))}
    if flagged is not None:
        pos = before.index.get_indexer(common)
        fl = flagged[pos]
        changed = neq & ~bn          # overwritten or blanked
        out["changed_clean_looking"] = int((changed & ~fl).sum())
    return out


# ----------------------------------------------------------------------------- detectors (E2)
def detector_scores(df: pd.DataFrame, schema: Schema, seed: int = 0) -> Dict[str, pd.DataFrame]:
    """Continuous cell-level anomaly scores for numeric columns (detection only, no changes)."""
    if not schema.numeric:
        return {}
    x = _num(df, schema.numeric)
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = (q3 - q1).replace(0, np.nan).fillna(x.std(ddof=0)).fillna(1)
    iqr_score = pd.concat([((q1 - x) / iqr).clip(lower=0), ((x - q3) / iqr).clip(lower=0)]).groupby(level=0).max()
    iqr_score = iqr_score.reindex(x.index)
    mad = robust_z(df, schema.numeric)
    z, _ = _scale(df, schema.numeric)
    model = IsolationForest(n_estimators=100, random_state=seed).fit(z.fillna(0).to_numpy())
    row_score = -model.score_samples(z.fillna(0).to_numpy())
    if_cell = pd.DataFrame(np.repeat(row_score[:, None], len(schema.numeric), axis=1),
                           index=x.index, columns=schema.numeric) * (1 + mad.fillna(0) / 10)
    return {"IQR": iqr_score, "MAD": mad, "IsolationForest": if_cell}
