"""Rule registry: every validation rule with id, reason, columns, predicate and severity.

Three rule kinds:
  * range  : numeric value inside its documented valid range
  * domain : categorical value inside its valid vocabulary
  * cross  : linked fields agree (Adult: education label matches education-num)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List

import numpy as np
import pandas as pd

from ..schema import Schema


@dataclass
class Rule:
    rule_id: str
    kind: str
    columns: List[str]
    predicate: str
    reason: str
    severity: str = "error"
    version: str = "1.0"


class RuleRegistry:
    def __init__(self, schema: Schema):
        self.schema = schema
        self.rules: List[Rule] = []
        for c, (lo, hi) in schema.ranges.items():
            self.rules.append(Rule(f"R-range-{c}", "range", [c], f"{lo} <= {c} <= {hi}", schema.range_source))
        for c, vals in schema.vocab.items():
            self.rules.append(Rule(f"R-domain-{c}", "domain", [c], f"{c} in vocabulary ({len(vals)} values)",
                                   "documented category list"))
        if schema.linked is not None:
            lk = schema.linked
            self.rules.append(Rule(f"R-cross-{lk.label_col}", "cross", [lk.label_col, lk.code_col],
                                   f"map({lk.label_col}) == {lk.code_col}", "documented label/code mapping"))
        self._vocab_sets = {c: set(v) for c, v in schema.vocab.items()}

    def catalog(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in self.rules])

    # --- cell / row level checks (missing values never count as violations) -------------
    def range_violations(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(False, index=df.index, columns=self.schema.numeric)
        for c, (lo, hi) in self.schema.ranges.items():
            v = pd.to_numeric(df[c], errors="coerce")
            out[c] = v.notna() & ((v < lo) | (v > hi))
        return out

    def domain_violations(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(False, index=df.index, columns=self.schema.categorical)
        for c, vs in self._vocab_sets.items():
            col = df[c]
            out[c] = col.notna() & ~col.isin(vs)
        return out

    def cross_violations(self, df: pd.DataFrame) -> pd.Series:
        lk = self.schema.linked
        if lk is None:
            return pd.Series(False, index=df.index)
        mapped = df[lk.label_col].map(lk.mapping)
        code = pd.to_numeric(df[lk.code_col], errors="coerce")
        both = mapped.notna() & code.notna()
        return both & (mapped != code)

    def any_violation_rows(self, df: pd.DataFrame) -> pd.Series:
        r = self.range_violations(df).any(axis=1) if self.schema.numeric else False
        d = self.domain_violations(df).any(axis=1) if self.schema.categorical else False
        return pd.Series(np.asarray(r | d | self.cross_violations(df)), index=df.index)

    def violation_counts(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        rv, dv, cv = self.range_violations(df), self.domain_violations(df), self.cross_violations(df)
        for r in self.rules:
            if r.kind == "range":
                n = int(rv[r.columns[0]].sum())
            elif r.kind == "domain":
                n = int(dv[r.columns[0]].sum())
            else:
                n = int(cv.sum())
            rows.append({"rule_id": r.rule_id, "kind": r.kind, "violations": n,
                         "rate": n / max(len(df), 1)})
        return pd.DataFrame(rows)
