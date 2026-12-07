"""Corruption laboratory: inject controlled defects and keep the truth in a hidden store.

A `CorruptedInstance` holds
  * dirty      -- what cleaners and agents see (index = row ID, never used as a signal)
  * _truth     -- the clean values, the corrupted-cell mask and duplicate lineage.
                  Only `evaluator.py` (and the oracle reward ablation) may read it.

Mechanisms
  missing : mcar (random), mar (more likely when a driver column is above its median),
            mnar (more likely for large values -- advanced tier)
  numeric : noise (Gaussian, 1 SD), spike (+-5..10 SD), shift (in-range, valid-but-wrong)
  categ.  : typo (out-of-vocabulary), wrongcat (valid-but-wrong), linkbreak (education vs code)
  rows    : dup (exact copy), neardup (copy with one numeric nudged by ~1%)

Severity = share of eligible feature cells corrupted, split equally across the cell mechanisms of
the condition. Duplicate mechanisms add severity x rows extra copies.
"""
from __future__ import annotations

import string
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .schema import Schema

CELL_MECHS = {"mcar", "mar", "mnar", "noise", "spike", "shift", "typo", "wrongcat", "linkbreak"}
ROW_MECHS = {"dup", "neardup"}

# Training conditions (single families and interacting mixtures) and held-out conditions.
CONDITIONS: Dict[str, List[str]] = {
    "missing": ["mcar"],
    "noise": ["noise", "spike"],
    "categorical": ["typo", "wrongcat", "linkbreak"],
    "duplicates": ["dup", "neardup"],
    "mixed_spike_missing": ["spike", "mcar"],            # imputing before clipping is harmful
    "mixed_cat_missing": ["typo", "mcar", "linkbreak"],  # fix typos before mode/group imputation
    "mixed_dup_noise": ["neardup", "noise", "mcar"],
    # held out -- never used for training or tuning
    "unseen_mix": ["mar", "shift", "typo", "dup"],
    "mnar_mix": ["mnar", "spike"],
}
TRAIN_CONDITIONS = ["missing", "noise", "categorical", "duplicates",
                    "mixed_spike_missing", "mixed_cat_missing", "mixed_dup_noise"]
HELDOUT_CONDITIONS = ["unseen_mix"]
TRAIN_SEVERITIES = [0.05, 0.10, 0.20]
HELDOUT_SEVERITY = 0.15


def applicable(condition: str, schema: Schema) -> List[str]:
    """Mechanisms of a condition that apply to this schema (e.g. no categorical ones for BC)."""
    out = []
    for m in CONDITIONS[condition]:
        if m in ("typo", "wrongcat") and not schema.categorical:
            continue
        if m == "linkbreak" and schema.linked is None:
            continue
        if m in ("noise", "spike", "shift", "mar", "mnar") and not schema.numeric:
            continue
        out.append(m)
    return out


def conditions_for(schema: Schema, names: List[str]) -> List[str]:
    """Conditions that apply to this schema, dropping any that collapse to an earlier one
    (e.g. on an all-numeric dataset `mixed_cat_missing` reduces to `missing`)."""
    out, seen = [], set()
    for c in names:
        key = tuple(sorted(applicable(c, schema)))
        if key and key not in seen:
            out.append(c)
            seen.add(key)
    return out


@dataclass
class Truth:
    clean: pd.DataFrame                 # clean values of original rows (features + target)
    mask: pd.DataFrame                  # True where a feature cell was corrupted
    dup_pairs: Dict[int, int] = field(default_factory=dict)  # copy rid -> source rid
    mechanism_of: Dict[str, List[tuple]] = field(default_factory=dict)  # mechanism -> cells


@dataclass
class CorruptedInstance:
    dirty: pd.DataFrame
    _truth: Truth
    condition: str
    severity: float
    seed: int
    partition: str

    def describe(self) -> dict:
        return {"condition": self.condition, "severity": self.severity, "seed": self.seed,
                "partition": self.partition, "rows": len(self.dirty),
                "corrupted_cells": int(self._truth.mask.values.sum()),
                "duplicate_copies": len(self._truth.dup_pairs)}


def _typo(word: str, rng: np.random.Generator) -> str:
    w = list(str(word))
    if len(w) < 2:
        return str(word) + rng.choice(list(string.ascii_lowercase))
    op = rng.integers(3)
    i = int(rng.integers(len(w)))
    if op == 0:                      # delete a character
        del w[i]
    elif op == 1:                    # swap neighbours
        j = min(i + 1, len(w) - 1)
        w[i], w[j] = w[j], w[i]
        if w == list(str(word)):
            w.insert(i, rng.choice(list(string.ascii_lowercase)))
    else:                            # insert a character
        w.insert(i, rng.choice(list(string.ascii_lowercase)))
    return "".join(w)


class Corruptor:
    def __init__(self, schema: Schema, train_reference: pd.DataFrame):
        """`train_reference` = clean training split; only its SD/median parameterise the noise."""
        self.schema = schema
        self.sd = {c: float(train_reference[c].std(ddof=0)) or 1.0 for c in schema.numeric}
        self.med = {c: float(train_reference[c].median()) for c in schema.numeric}

    def corrupt(self, clean: pd.DataFrame, condition: str, severity: float, seed: int,
                partition: str = "train") -> CorruptedInstance:
        s = self.schema
        rng = np.random.default_rng(seed)
        clean = clean[s.features + [s.target]].copy()
        dirty = clean.copy()
        for c in s.numeric:
            dirty[c] = dirty[c].astype(float)
        mask = pd.DataFrame(False, index=clean.index, columns=s.features)
        mechs = applicable(condition, s)
        cell_mechs = [m for m in mechs if m in CELL_MECHS]
        row_mechs = [m for m in mechs if m in ROW_MECHS]
        mech_of: Dict[str, List[tuple]] = {}
        n = len(clean)

        for m in cell_mechs:
            if m in ("typo", "wrongcat"):
                cols = list(s.categorical)
            elif m == "linkbreak":
                cols = [s.linked.label_col]
            elif m in ("mcar",):
                cols = s.features
            else:
                cols = list(s.numeric)
            if m == "linkbreak":
                budget = int(round(severity / len(cell_mechs) * n))  # rows
            else:
                budget = int(round(severity / len(cell_mechs) * n * len(cols)))
            cells = self._pick_cells(mask, cols, budget, rng, m, dirty)
            mech_of[m] = cells
            for (r, c) in cells:
                dirty.at[r, c] = self._apply(m, dirty.at[r, c], c, rng)
                mask.at[r, c] = True

        dup_pairs: Dict[int, int] = {}
        if row_mechs:
            next_id = int(clean.index.max()) + 1 + 1_000_000 * (seed % 7 + 1)
            new_rows = []
            k_each = int(round(severity * n / len(row_mechs)))
            originals = dirty.index.to_numpy()
            for m in row_mechs:
                src = rng.choice(originals, size=min(k_each, len(originals)), replace=False)
                for r in src:
                    row = dirty.loc[r].copy()
                    if m == "neardup" and s.numeric:
                        c = s.numeric[int(rng.integers(len(s.numeric)))]
                        if pd.notna(row[c]):
                            bump = max(abs(row[c]) * 0.01, 0.01 * self.sd[c])
                            row[c] = row[c] + (bump if rng.random() < 0.5 else -bump)
                            if c in s.integer_cols:
                                row[c] = float(np.round(row[c]))
                                if row[c] == dirty.at[r, c]:
                                    row[c] += 1.0
                    row.name = next_id
                    dup_pairs[next_id] = int(r)
                    new_rows.append(row)
                    next_id += 1
            if new_rows:
                dirty = pd.concat([dirty, pd.DataFrame(new_rows)])
                for c in s.numeric:
                    dirty[c] = dirty[c].astype(float)
        order = rng.permutation(len(dirty))
        dirty = dirty.iloc[order]
        dirty.index.name = "rid"
        for c in s.categorical:
            dirty[c] = dirty[c].astype(object)
        truth = Truth(clean=clean, mask=mask, dup_pairs=dup_pairs, mechanism_of=mech_of)
        return CorruptedInstance(dirty=dirty, _truth=truth, condition=condition, severity=severity,
                                 seed=seed, partition=partition)

    # ------------------------------------------------------------------ internals
    def _pick_cells(self, mask, cols, budget, rng, mech, dirty):
        s = self.schema
        if mech == "linkbreak":
            c = s.linked.label_col
            free = mask.index[~mask[c].to_numpy() & ~mask[s.linked.code_col].to_numpy() & dirty[c].notna().to_numpy()]
            k = min(budget, len(free))
            return [(r, c) for r in rng.choice(free, size=k, replace=False)]
        cand = []
        for c in cols:
            ok = ~mask[c].to_numpy() & dirty[c].notna().to_numpy()
            cand.extend((r, c) for r in mask.index[ok])
        if not cand:
            return []
        k = min(budget, len(cand))
        if mech in ("mar", "mnar"):
            w = np.ones(len(cand))
            for i, (r, c) in enumerate(cand):
                if mech == "mar":
                    drv = s.numeric[0] if s.numeric[0] != c else s.numeric[-1]
                    w[i] = 3.0 if dirty.at[r, drv] > self.med[drv] else 1.0
                else:
                    w[i] = 3.0 if dirty.at[r, c] > self.med[c] else 1.0
            w /= w.sum()
            idx = rng.choice(len(cand), size=k, replace=False, p=w)
        else:
            idx = rng.choice(len(cand), size=k, replace=False)
        return [cand[i] for i in idx]

    def _apply(self, mech, value, col, rng):
        s = self.schema
        if mech in ("mcar", "mar", "mnar"):
            return np.nan
        if mech == "noise":
            v = value + rng.normal(0, self.sd[col])
            return float(np.round(v)) if col in s.integer_cols else float(v)
        if mech == "spike":
            mag = rng.uniform(5, 10) * self.sd[col]
            v = self.med[col] + (mag if rng.random() < 0.7 else -mag)
            return float(np.round(v)) if col in s.integer_cols else float(v)
        if mech == "shift":
            lo, hi = s.ranges.get(col, (-np.inf, np.inf))
            v = value + rng.choice([-1, 1]) * rng.uniform(1.0, 2.0) * self.sd[col]
            v = float(np.clip(v, lo, hi))
            if col in s.integer_cols:
                v = float(np.round(v))
            if v == value:
                v = value + (self.sd[col] if value + self.sd[col] <= hi else -self.sd[col])
            return v
        if mech == "typo":
            return _typo(value, rng)
        if mech in ("wrongcat", "linkbreak"):
            vocab = [v for v in s.vocab.get(col, []) if v != value]
            return rng.choice(vocab) if vocab else value
        raise ValueError(mech)


def sample_rows(df: pd.DataFrame, n: Optional[int], rng: np.random.Generator) -> pd.DataFrame:
    if n is None or n >= len(df):
        return df
    return df.loc[np.sort(rng.choice(df.index.to_numpy(), size=n, replace=False))]
