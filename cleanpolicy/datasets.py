"""Dataset loading, documentation and leakage-safe splitting.

Supported datasets
  * adult  : UCI Adult Income (downloaded from UCI on first use, cached in data/raw/adult/)
  * bc     : UCI Breast Cancer Wisconsin (Diagnostic), bundled with scikit-learn (no download)
  * paired : any dataset given as a dirty.csv + clean.csv pair (e.g. Hospital from the
             Raha/Baran benchmark) -- used for the cross-dataset transfer study (E11)

Every loader returns a `Dataset` holding
  * raw       : the data as published (native defects intact) -- used only for profiling (E1)
  * reference : the clean reference table (native-missing rows and exact duplicates removed)
  * splits    : fixed stratified 60/20/20 train / validation / test row-ID lists, made BEFORE
                any synthetic corruption
"""
from __future__ import annotations

import hashlib
import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .schema import LinkedPair, Schema

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
]
ADULT_URLS = {
    "adult.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
    "adult.test": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test",
}
ADULT_ZIP_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"

# Documented education label -> code mapping (UCI Adult documentation).
EDUCATION_MAP = {
    "Preschool": 1, "1st-4th": 2, "5th-6th": 3, "7th-8th": 4, "9th": 5, "10th": 6,
    "11th": 7, "12th": 8, "HS-grad": 9, "Some-college": 10, "Assoc-voc": 11,
    "Assoc-acdm": 12, "Bachelors": 13, "Masters": 14, "Prof-school": 15, "Doctorate": 16,
}


@dataclass
class Dataset:
    schema: Schema
    raw: pd.DataFrame
    reference: pd.DataFrame
    splits: Dict[str, np.ndarray]
    manifest: dict = field(default_factory=dict)

    def part(self, name: str) -> pd.DataFrame:
        """train / val / test, plus two DISJOINT halves of the validation split:
        'val_probe' (clean sample used only by the reward's validation utility) and
        'val_tune' (rows used only to build the validation tables for tuning)."""
        if name in ("val_probe", "val_tune"):
            val = self.reference.loc[self.splits["val"]]
            order = val.groupby(self.schema.target, sort=True).cumcount()   # alternate within each class
            keep = (order % 2 == 0) if name == "val_probe" else (order % 2 == 1)
            return val[keep.to_numpy()].copy()
        return self.reference.loc[self.splits[name]].copy()

    def train_sd(self) -> Dict[str, float]:
        tr = self.part("train")
        return {c: float(tr[c].std(ddof=0)) for c in self.schema.numeric}


# ----------------------------------------------------------------------------- helpers
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_object(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for c in cols:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df


def stratified_splits(df: pd.DataFrame, target: str, seed: int = 0) -> Dict[str, np.ndarray]:
    """Fixed stratified 60/20/20 split of row IDs (the DataFrame index)."""
    idx = df.index.to_numpy()
    y = df[target].to_numpy()
    tr, rest = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    y_rest = df.loc[rest, target].to_numpy()
    va, te = train_test_split(rest, test_size=0.5, stratify=y_rest, random_state=seed)
    return {"train": np.sort(tr), "val": np.sort(va), "test": np.sort(te)}


def _finalize(schema: Schema, raw: pd.DataFrame, reference: pd.DataFrame, manifest: dict,
              seed: int = 0) -> Dataset:
    # Remove exact duplicates (features + target) from the reference BEFORE splitting, so no
    # entity can appear in two partitions (duplicate-leakage rule).
    n_before = len(reference)
    reference = reference.drop_duplicates(subset=schema.features + [schema.target]).copy()
    reference.index = pd.RangeIndex(len(reference), name="rid")
    manifest["reference_rows"] = len(reference)
    manifest["exact_duplicates_removed_before_split"] = n_before - len(reference)
    splits = stratified_splits(reference, schema.target, seed)
    manifest["split_sizes"] = {k: int(len(v)) for k, v in splits.items()}
    manifest["split_seed"] = seed
    return Dataset(schema=schema, raw=raw, reference=reference, splits=splits, manifest=manifest)


# ----------------------------------------------------------------------------- Adult
def _download_adult(folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    try:
        for name, url in ADULT_URLS.items():
            dest = os.path.join(folder, name)
            if not os.path.exists(dest):
                print(f"Downloading {url} ...")
                urllib.request.urlretrieve(url, dest)
        return
    except Exception as exc:  # fall back to the newer UCI zip
        print(f"  direct download failed ({exc}); trying {ADULT_ZIP_URL}")
    with urllib.request.urlopen(ADULT_ZIP_URL) as resp:
        z = zipfile.ZipFile(io.BytesIO(resp.read()))
    for name in ADULT_URLS:
        with z.open(name) as src, open(os.path.join(folder, name), "wb") as dst:
            dst.write(src.read())


def _read_adult_file(path: str, is_test: bool) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=ADULT_COLUMNS, skipinitialspace=True,
                     na_values=["?"], skiprows=1 if is_test else 0, dtype=str,
                     keep_default_na=False, skip_blank_lines=True)
    df = df.dropna(how="all")
    df = df[df["age"].astype(str).str.strip() != ""]
    for c in df.columns:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
        df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
        df[c] = df[c].replace({"?": np.nan, "": np.nan})
    # adult.test writes the label as ">50K." / "<=50K." -- reconcile punctuation
    df.attrs["label_format_inconsistencies"] = int(df["income"].map(lambda v: isinstance(v, str) and v.endswith(".")).sum())
    df["income"] = df["income"].map(lambda v: v.rstrip(".") if isinstance(v, str) else v)
    return df


def load_adult(data_dir: str = "data", seed: int = 0) -> Dataset:
    folder = os.path.join(data_dir, "raw", "adult")
    if not all(os.path.exists(os.path.join(folder, n)) for n in ADULT_URLS):
        try:
            _download_adult(folder)
        except Exception as exc:
            raise FileNotFoundError(
                "Could not download the Adult dataset. Download adult.data and adult.test from "
                "https://archive.ics.uci.edu/dataset/2/adult and put them in "
                f"{os.path.abspath(folder)}  (error: {exc})") from exc
    parts = []
    manifest = {"dataset": "UCI Adult Income", "source": "https://archive.ics.uci.edu/dataset/2/adult",
                "license": "CC BY 4.0 (stated on the UCI dataset page)", "doi": "10.24432/C5XW20",
                "unit_of_observation": "one person (adult) from the census extract",
                "population_and_period": "1994 US Census Bureau database extract (Becker and Kohavi)",
                "privacy": "anonymised public extract; no direct identifiers", "files": {}}
    for name in ADULT_URLS:
        p = os.path.join(folder, name)
        manifest["files"][name] = {"sha256": _sha256(p), "bytes": os.path.getsize(p)}
        parts.append(_read_adult_file(p, is_test=(name == "adult.test")))
    manifest["native_label_format_inconsistencies"] = int(sum(d.attrs.get("label_format_inconsistencies", 0) for d in parts))
    raw = pd.concat(parts, ignore_index=True)
    numeric = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    for c in numeric + ["fnlwgt"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    manifest["raw_rows"] = len(raw)

    categorical = ["workclass", "education", "marital-status", "occupation", "relationship",
                   "race", "sex", "native-country"]
    # fnlwgt is a census sampling weight, not a measurement of the person: profiled in E1,
    # excluded from the cleaning features.
    reference = raw.dropna(subset=numeric + categorical + ["income"]).drop(columns=["fnlwgt"]).copy()
    manifest["rows_with_native_missing_removed"] = int(len(raw) - len(reference))
    reference = _to_object(reference, categorical)
    vocab = {c: sorted(reference[c].unique().tolist()) for c in categorical}
    schema = Schema(
        name="adult", numeric=numeric, categorical=categorical, target="income",
        positive_label=">50K", integer_cols=list(numeric),
        ranges={"age": (17, 90), "education-num": (1, 16), "capital-gain": (0, 99999),
                "capital-loss": (0, 4356), "hours-per-week": (1, 99)},
        range_source="UCI documentation / observed census bounds",
        vocab=vocab, group_col="occupation",
        linked=LinkedPair("education", "education-num", {k: float(v) for k, v in EDUCATION_MAP.items()}),
        subgroup_cols=["sex", "race"],
        no_clip=["education-num"], zero_inflated=["capital-gain", "capital-loss"],
    )
    return _finalize(schema, raw, reference, manifest, seed)


# ----------------------------------------------------------------------------- Breast Cancer
def load_breast_cancer_wdbc(seed: int = 0) -> Dataset:
    from sklearn.datasets import load_breast_cancer

    b = load_breast_cancer(as_frame=True)
    df = b.frame.copy()
    df = df.rename(columns={"target": "diagnosis"})
    df["diagnosis"] = np.where(df["diagnosis"] == 0, "malignant", "benign")
    df.columns = [c.replace(" ", "_") for c in df.columns]
    numeric = [c for c in df.columns if c != "diagnosis"]
    raw = df.copy()
    manifest = {"dataset": "UCI Breast Cancer Wisconsin (Diagnostic)",
                "source": "https://archive.ics.uci.edu/dataset/17 (scikit-learn bundled copy)",
                "license": "CC BY 4.0 (stated on the UCI dataset page)", "doi": "10.24432/C5DW2B",
                "unit_of_observation": "one breast-mass fine needle aspirate image (one patient sample)",
                "population_and_period": "University of Wisconsin Hospitals, Madison; donated 1995",
                "privacy": "anonymised public data; the ID column is not used", "raw_rows": len(raw),
                "note": "Source is clean; all defects in experiments are synthetic."}
    schema = Schema(name="bc", numeric=numeric, categorical=[], target="diagnosis",
                    positive_label="malignant", integer_cols=[], ranges={}, vocab={},
                    group_col=None, linked=None, subgroup_cols=[])
    ds = _finalize(schema, raw, df.copy(), manifest, seed)
    # Plausibility bounds: measurements are non-negative; upper bound = 1.5 x the maximum of the
    # trusted training split (reference-derived, labelled as such in the rule catalog).
    tr = ds.part("train")
    ds.schema.ranges = {c: (0.0, float(1.5 * tr[c].max())) for c in numeric}
    ds.schema.range_source = "non-negative measurement; upper = 1.5 x training maximum"
    return ds


# ----------------------------------------------------------------------------- paired dirty/clean
def load_paired(dirty_csv: str, clean_csv: str, target: Optional[str] = None, seed: int = 0,
                name: str = "paired") -> Dataset:
    """Load a benchmark given as dirty + clean CSVs with identical shape (e.g. Hospital).

    The clean file is the reference. The dirty file's real errors are exposed through
    `Dataset.manifest['native_dirty']` and used by the transfer study (E11).
    If there is no natural prediction target, a constant pseudo-target is used for splitting and
    downstream utility is skipped.
    """
    clean = pd.read_csv(clean_csv, dtype=str, keep_default_na=False).replace({"": np.nan})
    dirty = pd.read_csv(dirty_csv, dtype=str, keep_default_na=False).replace({"": np.nan})
    clean.columns = [c.strip() for c in clean.columns]
    dirty.columns = clean.columns
    numeric, categorical = [], []
    for c in clean.columns:
        if c == target:
            continue
        conv = pd.to_numeric(clean[c], errors="coerce")
        if conv.notna().mean() > 0.95 and clean[c].nunique() > 20:
            numeric.append(c)
            clean[c] = conv
            dirty[c] = pd.to_numeric(dirty[c], errors="coerce")
        else:
            categorical.append(c)
    if target is None:
        target = "_pseudo_target"
        clean[target] = "x"
        dirty[target] = "x"
    clean = _to_object(clean, categorical)
    dirty = _to_object(dirty, categorical)
    vocab = {c: sorted(clean[c].dropna().unique().tolist()) for c in categorical}
    ranges = {c: (float(clean[c].min()), float(clean[c].max())) for c in numeric}
    schema = Schema(name=name, numeric=numeric, categorical=categorical, target=target,
                    positive_label=clean[target].iloc[0], ranges=ranges,
                    range_source="clean reference min/max", vocab=vocab)
    manifest = {"dataset": name, "dirty_csv": dirty_csv, "clean_csv": clean_csv,
                "sha256_dirty": _sha256(dirty_csv), "sha256_clean": _sha256(clean_csv)}
    clean.index = pd.RangeIndex(len(clean), name="rid")
    dirty.index = clean.index
    splits = {"train": clean.index.to_numpy(), "val": clean.index.to_numpy(), "test": clean.index.to_numpy()}
    if clean[target].nunique() > 1:
        splits = stratified_splits(clean, target, seed)
    ds = Dataset(schema=schema, raw=dirty, reference=clean, splits=splits, manifest=manifest)
    ds.manifest["native_dirty"] = True
    return ds


def load_dataset(name: str, data_dir: str = "data", seed: int = 0, **kw) -> Dataset:
    if name == "adult":
        return load_adult(data_dir, seed)
    if name == "bc":
        return load_breast_cancer_wdbc(seed)
    if name == "paired":
        return load_paired(kw["dirty_csv"], kw["clean_csv"], kw.get("target"), seed)
    raise ValueError(f"unknown dataset {name!r} (use adult, bc or paired)")
