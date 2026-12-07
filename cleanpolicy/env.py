"""CleaningEnv: the MDP M = (S, A, P, R, gamma) with horizon H = 6.

Gymnasium-style API: reset() -> (obs, info) and step(a) -> (obs, reward, terminated, truncated, info).
`info["mask"]` holds the boolean action mask. If gymnasium is installed the class also registers as
a gymnasium.Env subclass; it works without it.

Observation (frozen, 19 features, all in [0, 1], all observable without ground truth)
   0 missing_num   1 missing_cat   2 range_viol   3 domain_viol   4 cross_viol
   5 anomaly_rate  6 iforest_rate  7 exact_dup    8 near_dup      9 rows_kept
  10 cells_changed 11 dist_shift  12 val_utility 13 last_action  14 steps_left
  15 used_impute  16 used_outlier 17 used_dedup  18 numeric_frac

Reward variants
  main     : 2.0*dQ + 1.5*dU - 2.0*L - 0.1*C          (observable, deployable -- primary)
  no_q / no_u / no_l / no_c : main with one term removed (ablations, E8)
  util_only: 1.5*dU - 0.1*C                            (accuracy-only reward, as in prior work)
  oracle   : dJ_true - 0.01                            (ORACLE ABLATION: uses hidden truth;
                                                        diagnostic upper bound, never the main policy)
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import actions as A
from .corruption import CorruptedInstance
from .evaluator import _prep, evaluate, make_model
from .quality.rules import RuleRegistry
from .schema import Schema

OBS_NAMES = ["missing_num", "missing_cat", "range_viol", "domain_viol", "cross_viol",
             "anomaly_rate", "iforest_rate", "exact_dup", "near_dup", "rows_kept",
             "cells_changed", "dist_shift", "val_utility", "last_action", "steps_left",
             "used_impute", "used_outlier", "used_dedup", "numeric_frac"]
OBS_DIM = len(OBS_NAMES)
REWARD_VARIANTS = ["main", "no_q", "no_u", "no_l", "no_c", "util_only", "oracle"]
WEIGHTS = {"q": 2.0, "u": 1.5, "l": 2.0, "c": 0.1}

try:  # optional: register as a real gymnasium.Env
    import gymnasium as _gym
    _Base = _gym.Env
except Exception:  # pragma: no cover
    _Base = object


class UtilityProbe:
    """Validation utility U = macro-F1 of a logistic regression trained on the episode's current
    data and scored on a fixed TRUSTED CLEAN validation sample (labels available).
    Assumption stated in the report: a small clean validation set exists (as in ReClean)."""

    def __init__(self, schema: Schema, val_clean: pd.DataFrame, n: int = 2000, seed: int = 0):
        self.schema = schema
        rng = np.random.default_rng(seed)
        if len(val_clean) > n:
            val_clean = val_clean.loc[np.sort(rng.choice(val_clean.index.to_numpy(), n, replace=False))]
        self.X = _prep(val_clean, schema)
        self.y = (val_clean[schema.target] == schema.positive_label).astype(int).to_numpy()

    def __call__(self, df: pd.DataFrame) -> float:
        y = (df[self.schema.target] == self.schema.positive_label).astype(int)
        if y.nunique() < 2 or len(df) < 10:
            return 0.0
        m = make_model(self.schema, "lr")
        try:
            m.fit(_prep(df, self.schema), y)
            return float(f1_score(self.y, m.predict(self.X), average="macro"))
        except Exception:
            return 0.0


class CleaningEnv(_Base):
    metadata = {"render_modes": []}

    def __init__(self, schema: Schema, utility: Optional[UtilityProbe], sd: Dict[str, float],
                 reward: str = "main", horizon: int = 6, seed: int = 0, weights: Optional[Dict[str, float]] = None):
        assert reward in REWARD_VARIANTS, reward
        self.weights = dict(WEIGHTS if weights is None else weights)
        self.schema, self.utility, self.sd = schema, utility, sd
        self.rules = RuleRegistry(schema)
        self.ctx = A.Context(schema, self.rules, seed)
        self.reward_variant, self.H = reward, horizon
        self.n_actions, self.obs_dim = A.N_ACTIONS, OBS_DIM
        self.inst: Optional[CorruptedInstance] = None
        self.use_utility = True   # sequence search scored with truth switches this off for speed

    # ------------------------------------------------------------------ API
    def reset(self, instance: CorruptedInstance, seed: Optional[int] = None, options=None):
        self.inst = instance
        self.df = instance.dirty.copy()
        self.start = self.df
        self.t = 0
        self.uses = [0] * A.N_ACTIONS
        self.history: List[int] = []
        self.cells_changed = 0
        self.n_cells0 = max(self.df[self.schema.features].size, 1)
        self.rows0 = len(self.df)
        sch = self.schema
        self._lo = np.array([sch.ranges.get(c, (-np.inf, np.inf))[0] for c in sch.numeric], dtype=float)
        self._hi = np.array([sch.ranges.get(c, (-np.inf, np.inf))[1] for c in sch.numeric], dtype=float)
        self._ref_sorted = []
        for c in sch.numeric:
            ref = np.sort(pd.to_numeric(self.start[c], errors="coerce").dropna().to_numpy(dtype=float))
            grid = np.quantile(ref, np.linspace(0, 1, 64)) if len(ref) else np.zeros(1)
            self._ref_sorted.append((ref, grid, np.searchsorted(ref, grid, side="right") / max(len(ref), 1)))
        Xs = self.start[sch.numeric].to_numpy(dtype=float) if sch.numeric else np.zeros((len(self.start), 0))
        self._zmed = np.nanmedian(Xs, axis=0) if Xs.size else np.zeros(0)
        mad = np.nanmedian(np.abs(Xs - self._zmed), axis=0) * 1.4826 if Xs.size else np.zeros(0)
        sd = np.nanstd(Xs, axis=0) if Xs.size else np.zeros(0)
        self._zmad = np.where(mad > 0, mad, np.where(sd > 0, sd, 1.0))
        self.ctx.detector = A.IFDetector(self.start, self.schema, self.ctx.seed) if (
            self.schema.numeric and len(self.start) >= 20) else None
        self._fc = None
        self.U0 = self.utility(self.df) if self.utility else 0.0
        self.U = self.U0
        self.Q0 = self._qproxy(self.df)
        self.Q = self.Q0
        self.shift = 0.0
        self.J = self._true_J() if self.reward_variant == "oracle" else None
        self._cache = self._mask_cache()
        self.mask = A.action_mask(self.df, self.ctx, self.uses, self._cache)
        return self._obs(), {"mask": self.mask.copy()}

    def step(self, a: int):
        a = int(a)
        if not self.mask[a]:
            # invalid action: documented penalty, state unchanged, diagnostic recorded
            return self._obs(), -1.0, False, False, {"mask": self.mask.copy(), "invalid": True}
        self.t += 1
        self.history.append(a)
        if a == A.STOP:
            return self._obs(), 0.0, True, False, {"mask": self.mask.copy(), "invalid": False}
        self.uses[a] += 1
        before = self.df
        self.df = A.apply_action(a, before, self.ctx)
        d = A.diff_stats(before, self.df, self.schema, self._flagged(before))
        self.cells_changed += d["overwritten"]

        Q_new = self._qproxy(self.df)
        U_new = self.utility(self.df) if (self.utility and self.use_utility and self.reward_variant not in ("no_u", "oracle")) else self.U
        shift_new = self._dist_shift()
        dQ = (Q_new - self.Q) / max(1 - self.Q0, 0.01)
        dU = float(np.clip((U_new - self.U) / 0.05, -1, 1))
        defect0 = max(1 - self.Q0, 0.01)
        # over-cleaning proxy: changes to cells that LOOKED clean, rows dropped for reasons other
        # than duplication, and distribution distortion (all observable)
        rows_pen = 0.0 if a in (9, 10) else d["rows_removed"] / max(self.rows0, 1) / defect0 * 0.5
        L = min(2.0, d["changed_clean_looking"] / self.n_cells0 / defect0 + rows_pen
                + 0.5 * max(0.0, shift_new - self.shift))
        comps = {"dQ": dQ, "dU": dU, "L": L, "C": 1.0}
        r = self._reward(comps)
        self.Q, self.U, self.shift = Q_new, U_new, shift_new
        self._cache = self._mask_cache()
        self.mask = A.action_mask(self.df, self.ctx, self.uses, self._cache)
        terminated = self.t >= self.H or not self.mask[:A.STOP].any()
        info = {"mask": self.mask.copy(), "invalid": False, "components": comps, "diff": d}
        return self._obs(), r, terminated, False, info

    # ------------------------------------------------------------------ helpers
    def _flagged(self, df: pd.DataFrame) -> np.ndarray:
        """Cells an observable check marks as suspicious: out of range, |robust z| > 3,
        out of vocabulary, or part of a broken linked pair."""
        s = self.schema
        parts = []
        if s.numeric:
            X = df[s.numeric].to_numpy(dtype=float)
            with np.errstate(invalid="ignore"):
                z = np.abs((X - self._zmed) / self._zmad)
                fn = (z > 3) | (X < self._lo) | (X > self._hi)
            parts.append(np.nan_to_num(fn, nan=0).astype(bool))
        if s.categorical:
            parts.append(self.rules.domain_violations(df)[s.categorical].to_numpy())
        F = np.hstack(parts) if parts else np.zeros((len(df), 0), dtype=bool)
        if s.linked is not None:
            cv = self.rules.cross_violations(df).to_numpy()
            for col in (s.linked.label_col, s.linked.code_col):
                j = s.features.index(col)
                F[:, j] |= cv
        return F

    def _mask_cache(self) -> Dict:
        f = self._feat(self.df)
        return {"near": f["near_dup"] > 0, "exact": f["exact_dup"] > 0, "miss_num": f["missing_num"] > 0,
                "miss_cat": f["missing_cat"] > 0, "domain": f["domain_viol"] > 0, "cross_any": f["cross_viol"] > 0,
                "any_viol": (f["range_viol"] + f["domain_viol"] + f["cross_viol"]) > 0}

    def _reward(self, c: Dict[str, float]) -> float:
        v, w = self.reward_variant, self.weights
        if v == "oracle":
            J_new = self._true_J()
            r = (J_new - self.J) * 10.0 - 0.01
            self.J = J_new
            return float(r)
        if v == "util_only":
            return float(w["u"] * c["dU"] - w["c"] * c["C"])
        r = 0.0
        if v != "no_q":
            r += w["q"] * c["dQ"]
        if v != "no_u":
            r += w["u"] * c["dU"]
        if v != "no_l":
            r -= w["l"] * c["L"]
        if v != "no_c":
            r -= w["c"] * c["C"]
        return float(r)

    def _true_J(self) -> float:
        # ORACLE ABLATION ONLY: reads hidden truth through the evaluator.
        return evaluate(self.df, self.inst, self.schema, self.sd)["J"]

    def _qproxy(self, df: pd.DataFrame) -> float:
        s, f = self.schema, self._feat(df)
        dup = min(1.0, f["exact_dup"] + f["near_dup"])
        miss = df[s.features].isna().values.mean() if len(df) else 0.0
        parts = [1 - miss, 1 - f["range_viol"], 1 - f["domain_viol"], 1 - f["cross_viol"], 1 - dup]
        return float(np.mean(parts))

    def _feat(self, df: pd.DataFrame) -> Dict[str, float]:
        if self._fc is not None and self._fc[0] is df:
            return self._fc[1]
        f = self._feat_compute(df)
        self._fc = (df, f)
        return f

    def _feat_compute(self, df: pd.DataFrame) -> Dict[str, float]:
        s = self.schema
        n = max(len(df), 1)
        f: Dict[str, float] = {}
        X = df[s.numeric].to_numpy(dtype=float) if s.numeric else np.zeros((len(df), 0))
        f["_X"] = X
        f["missing_num"] = float(np.isnan(X).mean()) if X.size else 0.0
        f["missing_cat"] = float(df[s.categorical].isna().values.mean()) if s.categorical else 0.0
        if X.size and s.ranges:
            with np.errstate(invalid="ignore"):
                rv = (X < self._lo) | (X > self._hi)
            f["range_viol"] = float(rv.mean())
        else:
            f["range_viol"] = 0.0
        f["domain_viol"] = float(self.rules.domain_violations(df).values.mean()) if s.categorical and s.vocab else 0.0
        f["cross_viol"] = float(self.rules.cross_violations(df).mean()) if (len(df) and s.linked) else 0.0
        f["exact_dup"] = float(df.duplicated(subset=s.features).sum() / n)
        f["near_dup"] = float(A.near_duplicate_rows(df, s).sum() / n)
        return f

    def _dist_shift(self) -> float:
        """Mean Kolmogorov-Smirnov distance (numeric columns) between current and episode-start data,
        evaluated on a 64-point quantile grid of the start distribution (fast, vectorised)."""
        if not self.schema.numeric:
            return 0.0
        X = self._feat(self.df)["_X"]
        ks = []
        for j in range(X.shape[1]):
            cur = np.sort(X[:, j][~np.isnan(X[:, j])])
            ref, grid, cdf_ref = self._ref_sorted[j]
            if len(cur) < 2 or len(ref) < 2:
                continue
            cdf_cur = np.searchsorted(cur, grid, side="right") / len(cur)
            ks.append(np.abs(cdf_cur - cdf_ref).max())
        return float(np.mean(ks)) if ks else 0.0

    def _obs(self) -> np.ndarray:
        s, df = self.schema, self.df
        f = self._feat(df)
        if s.numeric:
            X = f["_X"]
            with np.errstate(invalid="ignore"):
                z = np.abs((X - self._zmed) / self._zmad)
            anomaly = float(np.nansum(z > 3) / max(np.isfinite(z).sum(), 1))
            flags = A.iforest_flags(df, s, self.ctx.seed, self.ctx.detector)
            if_rate = float(flags.mean())
        else:
            anomaly = if_rate = 0.0
        last = self.history[-1] if self.history else 0
        used = lambda ids: float(any(self.uses[i] > 0 for i in ids))
        o = [f["missing_num"], f["missing_cat"], f["range_viol"], f["domain_viol"], f["cross_viol"],
             anomaly, if_rate, f["exact_dup"], f["near_dup"], len(df) / max(self.rows0, 1),
             min(1.0, self.cells_changed / self.n_cells0), self.shift,
             float(np.clip(self.U / max(self.U0, 1e-6) / 2, 0, 1)) if self.utility else 0.5,
             last / (A.N_ACTIONS - 1), (self.H - self.t) / self.H,
             used([0, 1, 2, 3, 6]), used([4, 5]), used([9, 10]),
             len(s.numeric) / max(len(s.features), 1)]
        o = np.clip(np.nan_to_num(np.asarray(o, dtype=np.float64)), 0, 1)
        o[[0, 1, 2, 3, 4, 5, 6, 7, 8]] = np.clip(o[[0, 1, 2, 3, 4, 5, 6, 7, 8]] * 4, 0, 1)  # amplify small rates
        return o

    # ------------------------------------------------------------------ utilities for baselines
    def snapshot(self):
        return (self.df, self.t, list(self.uses), list(self.history), self.cells_changed, self.Q, self.U,
                self.shift, self.J, self.mask.copy())

    def restore(self, snap):
        (self.df, self.t, uses, hist, self.cells_changed, self.Q, self.U, self.shift, self.J, mask) = snap
        self.uses, self.history, self.mask = list(uses), list(hist), mask.copy()
