"""Dataset schema: which columns are numeric / categorical, the target, and domain knowledge.

Domain knowledge (valid ranges, category vocabularies, linked-field mappings) comes from the
dataset documentation or from the trusted clean *training* split. It is the same knowledge a
data steward would write into a data dictionary, so cleaners and the agent may use it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class LinkedPair:
    """Two columns that encode the same fact, e.g. Adult `education` (label) and `education-num` (code).

    `mapping` maps label -> code. The code column is treated as the authority when both are valid.
    """
    label_col: str
    code_col: str
    mapping: Dict[str, float]

    @property
    def inverse(self) -> Dict[float, str]:
        return {v: k for k, v in self.mapping.items()}


@dataclass
class Schema:
    name: str
    numeric: List[str]
    categorical: List[str]
    target: str
    positive_label: object
    integer_cols: List[str] = field(default_factory=list)
    ranges: Dict[str, Tuple[float, float]] = field(default_factory=dict)  # documented valid ranges
    range_source: str = "documentation"
    vocab: Dict[str, List[str]] = field(default_factory=dict)  # valid categories per column
    group_col: Optional[str] = None  # used by group-wise imputation (action 3)
    linked: Optional[LinkedPair] = None  # used by rule repair (action 8)
    subgroup_cols: List[str] = field(default_factory=list)  # fairness / subgroup analysis (E12)
    no_clip: List[str] = field(default_factory=list)  # code columns that IQR clipping must not touch
    zero_inflated: List[str] = field(default_factory=list)  # mostly-zero columns: IQR from non-zero values

    @property
    def features(self) -> List[str]:
        return list(self.numeric) + list(self.categorical)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "n_numeric": len(self.numeric),
            "n_categorical": len(self.categorical),
            "target": self.target,
            "group_col": self.group_col,
            "linked_pair": None if self.linked is None else f"{self.linked.label_col} <-> {self.linked.code_col}",
            "subgroup_cols": self.subgroup_cols,
            "range_source": self.range_source,
        }
