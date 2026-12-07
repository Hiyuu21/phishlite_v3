"""
load.py - shared data loading: reads the dataset, cleans and deduplicates it, drops F7/F8 and ID
columns, and makes the stratified train / validation / test split. Also holds the config and
helpers (seeds, worker count, *_quick folder names) that every other file imports.

Run:      python load.py        (sanity check only: prints the dedup report and X shape)
          Otherwise imported by the other files; it is not a pipeline stage.
Requires: requirements.txt; extra: pyyaml, openpyxl (the dataset is .xlsx)
Outputs:  none (reads config.yaml and data/data.xlsx)
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import yaml
import os

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    cfg_path = Path(path)
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file not found: {cfg_path.resolve()}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in '{cfg_path.resolve()}': {exc}") from exc

    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration file '{cfg_path.resolve()}' must contain a top-level mapping.")
    return cfg


CFG = load_config()
FULL_FILE = CFG["paths"]["dataset"]
RANDOM_SEED = int(CFG["reproducibility"]["master_seed"])
DEFAULT_LABEL = CFG["data"]["label_col"]
ID_COLS = list(CFG["data"].get("id_cols", ["serial_number", "url"]))

# Columns removed from X before any model sees them (see config.yaml -> data.drop_cols).
# F7 `url_more_than_mean` and F8 `domain_more_than_mean` are dropped on purpose:
# per Data_Dictionary.xlsx their cut-off is the mean length of the PHISHING urls/domains,
# computed over the WHOLE dataset. The threshold therefore uses labels of rows that later
# land in our validation/test splits (a small target leak), and each flag is only the
# binary shadow of url_length / domain_length, so it adds no information a model could not
# already learn from the raw length. Dropping them is cost-free; explained in the report.
DROP_COLS = list(CFG["data"].get("drop_cols", []))

# Remove duplicate feature vectors (same 70 features, different url/serial_number) so the
# same sample cannot sit in both the train and the test split.
DEDUP_FEATURES = bool(CFG["data"].get("dedup_feature_vectors", True))

# String labels -> binary (1 = phishing, 0 = legitimate).
_LABEL_MAP = {
    "phishing": 1, "phish": 1, "malicious": 1, "bad": 1,
    "spam": 1, "true": 1, "1": 1,
    "legitimate": 0, "legit": 0, "benign": 0, "good": 0,
    "ham": 0, "safe": 0, "false": 0, "0": 0,
}


def _read_file(path: Path) -> pd.DataFrame:
    """Read a supported tabular file."""
    suffix = path.suffix.lower()
    try:
        if suffix in {".csv", ".txt"}:
            return pd.read_csv(path)
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix in {".json", ".jsonl"}:
            return pd.read_json(path, lines=(suffix == ".jsonl"))
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read dataset '{path.resolve()}' ({suffix}): {exc}") from exc

    raise ValueError(f"Unsupported file type: {suffix}")


def normalize_labels(series: pd.Series) -> pd.Series:
    """Map string labels to 0/1; pass numeric labels through unchanged."""
    if pd.api.types.is_numeric_dtype(series):
        try:
            numeric = pd.to_numeric(series, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Failed to parse numeric target labels: {exc}") from exc
        values = set(numeric.dropna().unique().tolist())
        if not values.issubset({0, 1}):
            raise ValueError(
                "The target column must contain only 0 and 1 after missing target rows "
                f"are removed. Found target values: {sorted(values, key=str)}"
            )
        return numeric.astype("int64")

    cleaned = series.astype(str).str.strip().str.lower()
    mapped = cleaned.map(_LABEL_MAP)
    unknown = sorted(cleaned[mapped.isna()].unique())
    if unknown:
        raise ValueError(f"Unrecognised label values: {unknown}. Update _LABEL_MAP in load.py.")
    return mapped.astype("int64")


def dedup_feature_vectors(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Drop rows whose feature vector (everything except label and id columns) repeats.

    - Identical vectors with the SAME label: keep the first, drop the rest.
    - Identical vectors with CONFLICTING labels: the label is ambiguous for that vector,
      so every row of the group is removed.
    Pure row filtering (no statistics are learned), so it is safe to run before the split.
    """
    feat_cols = [c for c in df.columns if c != label_col and c not in ID_COLS]
    n_before = len(df)
    group = df.groupby(feat_cols, sort=False, dropna=False).ngroup()
    conflict = df.groupby(group)[label_col].transform("nunique") > 1
    n_conflict = int(conflict.sum())

    df = df.loc[~conflict]
    keep = ~group.loc[df.index].duplicated(keep="first")
    n_dup = int((~keep).sum())
    out = df.loc[keep].reset_index(drop=True)
    out.attrs["dedup_report"] = {
        "rows_before": n_before, "dropped_duplicates": n_dup,
        "dropped_conflicting_label_rows": n_conflict, "rows_after": len(out),
    }
    return out


def load_dataset(
    path: str | Path | None = None,
    label_col: str = DEFAULT_LABEL,
    clean: bool = True,
    dedup_urls: bool = True,
    dedup_features: bool = DEDUP_FEATURES,
) -> pd.DataFrame:
    """Load dataset from disk and apply light, leakage-safe cleaning."""
    path = Path(FULL_FILE if path is None else path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")

    df = _read_file(path)

    if clean:
        df.columns = [str(c).strip() for c in df.columns]
        df = df.dropna(how="all")

        if label_col not in df.columns:
            raise KeyError(f"Label column '{label_col}' not in columns: {list(df.columns)}")

        df = df.dropna(subset=[label_col]).reset_index(drop=True)
        df[label_col] = normalize_labels(df[label_col])

        # Ignore row-unique serial_number when deduplicating feature/URL rows
        dedup_subset = [c for c in df.columns if c != "serial_number"]
        df = df.drop_duplicates(subset=dedup_subset).reset_index(drop=True)

        # Prevent identical URLs with slightly re-crawled HTML counts from splitting across train/test
        if dedup_urls and "url" in df.columns:
            df = df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)

        # Same features under a different url (e.g. many pages on one free-hosting service)
        if dedup_features:
            df = dedup_feature_vectors(df, label_col)

    return df


def split_xy(
    df: pd.DataFrame,
    label_col: str = DEFAULT_LABEL,
    drop_ids: bool = True,
    drop_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into feature matrix X and target vector y.

    drop_cols=None uses config data.drop_cols (F7/F8 leakage-prone flags);
    pass drop_cols=[] to keep every feature (e.g. for a with-F7/F8 ablation).
    """
    if label_col not in df.columns:
        raise KeyError(f"Label column '{label_col}' not in columns: {list(df.columns)}")

    cols_to_drop = [label_col]
    if drop_ids:
        cols_to_drop.extend([c for c in ID_COLS if c in df.columns])
    extra = DROP_COLS if drop_cols is None else drop_cols
    cols_to_drop.extend([c for c in extra if c in df.columns and c not in cols_to_drop])

    return df.drop(columns=cols_to_drop), df[label_col]


def train_val_test(
    df: pd.DataFrame,
    label_col: str = DEFAULT_LABEL,
    val_size: float = CFG["data"]["val_size"],
    test_size: float = CFG["data"]["test_size"],
    seed: int = RANDOM_SEED,
    drop_cols: list[str] | None = None,
):
    """Stratified train/val/test split. Sizes are fractions of the WHOLE dataset."""
    if not (0 < val_size < 1 and 0 < test_size < 1):
        raise ValueError("val_size and test_size must both be between 0 and 1.")

    if val_size + test_size >= 1:
        raise ValueError("val_size + test_size must be less than 1.")

    X, y = split_xy(df, label_col=label_col, drop_ids=True, drop_cols=drop_cols)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_size / (1 - test_size), stratify=y_tmp, random_state=seed
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def make_seeds(n: int | None = None, master: int = RANDOM_SEED) -> list[int]:
    """Return reproducible seeds from config.yaml (derives extra deterministically if n exceeds the list)."""
    configured = [int(s) for s in CFG["reproducibility"].get("cv_seeds", [master])]
    if n is None:
        return configured
    if n <= len(configured):
        return configured[:n]
    extra = np.random.default_rng(master).choice(
        2**31 - 1, size=n - len(configured), replace=False
    ).tolist()
    return configured + [int(s) for s in extra]


RUN = CFG.get("run", {}) or {}

def get_jobs() -> int:
    """Workers: env PHISH_JOBS (set by main.py) > config run.jobs > cores - 2."""
    env = os.environ.get("PHISH_JOBS")
    val = int(env) if env else RUN.get("jobs")
    return int(val) if val else max(1, (os.cpu_count() or 2) - 2)

def get_seeds(quick: bool) -> list[int]:
    return make_seeds(1 if quick else None)

def stage_dir(key: str, quick: bool) -> Path:
    """Folder for a stage; quick runs go to '<folder>_quick'."""
    base = Path(CFG["paths"][key])
    return base.with_name(base.name + "_quick") if quick else base

def selected_models(all_names: list[str]) -> list[str]:
    wanted = RUN.get("models")
    return [m for m in all_names if not wanted or m in wanted]


if __name__ == "__main__":
    try:
        df = load_dataset()
        print("Dedup report:", df.attrs.get("dedup_report", "n/a"))
        X, y = split_xy(df)
        print(f"Dropped from X (config data.drop_cols): {DROP_COLS}")
        print(f"Loaded {len(df):,} rows | X shape: {X.shape} | Positive rate: {y.mean():.3f}")
    except Exception as exc:
        print(f"[error] Failed to load dataset ({type(exc).__name__}: {exc})")
        raise SystemExit(1) from exc