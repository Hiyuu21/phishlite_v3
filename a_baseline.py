"""
a_baseline.py - Part A: untuned baseline models, stratified CV, generalization gap
(Train vs. Validation BCE), error analysis, and per-family shortlist.

DEFAULT = RAW baseline: no scaling, no imputation, no feature selection. The only data
preparation is what load.py does (feature-vector deduplication, F7/F8 dropped, ids removed).
Baseline cross-validation uses the TRAINING split only; validation and test are never used.
Pure library defaults (seeds + execution flags only), no tuning, zero imports from Part B.

Parallelism: every (model, seed, fold) is an independent job run by joblib (loky processes).
Inner n_jobs / BLAS / torch threads are pinned to 1 inside workers to avoid oversubscription.

Usage:
    python a_baseline.py                              # raw, all models, all seeds, auto jobs
    python a_baseline.py --quick                      # quick smoke test
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from load import CFG, RANDOM_SEED, load_dataset, make_seeds, train_val_test, stage_dir, get_jobs, get_seeds, selected_models, RUN

# --------------------------------------------------------------------------- #
# Config-driven settings
# --------------------------------------------------------------------------- #
BASELINE_DIR = Path(CFG["paths"]["baseline_dir"])
CV_FOLDS = int(CFG["cv"]["baseline_folds"])
SEEDS = make_seeds()
CPU_JOBS = max(1, (os.cpu_count() or 2) - 2)

# Probe size for measuring training-fold BCE (keeps k-NN scoring fast)
_baseline_cfg = CFG.get("baseline", {})
TRAIN_PROBE_ROWS = int(
    _baseline_cfg.get("train_probe_rows", _baseline_cfg.get("curve_probe_rows", 8000))
)

SLICES = {
    "URL has no query params": lambda X: X["num_query_params"] == 0,
    "URL has query params": lambda X: X["num_query_params"] > 0,
    "short URL (below median length)": lambda X: X["url_length"] < X["url_length"].median(),
    "long URL (median length or more)": lambda X: X["url_length"] >= X["url_length"].median(),
    "brand-jacking signal present": lambda X: (
        (X["brand_subdomain"] == 1)
        | (X["brand_substring_domain"] == 1)
        | (X["brand_typo_dom"] == 1)
        | (X["fake_tld"] == 1)
        | (X["brand_in_path_query"] == 1)
    ),
    "external HTML form action": lambda X: X["form_action_external"] == 1,
}

# Shortlist families (fixed before looking at results).
FAMILIES = {
    "Linear / probabilistic": ["Logistic Regression", "Linear SVM"],
    "Distance / geometric": ["k-NN", "SVM"],
    "Tree-based": ["Extra Trees", "CatBoost", "LightGBM"],
    "Neural network": ["MLP", "TabNet"],
}
FAMILY_COLORS = {
    "Linear / probabilistic": "#4c78a8",
    "Distance / geometric": "#f58518",
    "Tree-based": "#54a24b",
    "Neural network": "#b279a2",
}
# 3 = easiest to interpret (justified in the report).
INTERPRETABILITY = {
    "Logistic Regression": 3, "Linear SVM": 3,
    "Extra Trees": 2, "CatBoost": 2, "LightGBM": 2, "k-NN": 2,
    "SVM": 1, "MLP": 1, "TabNet": 1,
}

ALL_MODEL_NAMES = [
    "Logistic Regression", "Linear SVM",           # Linear / probabilistic
    "k-NN", "SVM",                                 # Distance / geometric
    "Extra Trees", "CatBoost", "LightGBM",         # Tree-based
    "MLP", "TabNet",                               # Neural network
]
METRIC_COLS = [
    "Accuracy", "Precision", "Recall", "F1", "FPR",
    "ROC_AUC", "MCC", "PR_AUC", "LogLoss",
]
TUNE_METRIC = "LogLoss"  
warnings.filterwarnings("ignore", category=ConvergenceWarning)

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    from pytorch_tabnet.tab_model import TabNetClassifier
    HAS_TABNET = True
except ImportError:
    HAS_TABNET = False


# --------------------------------------------------------------------------- #
# Model registry -- pure library defaults (seeds + execution flags only)
# --------------------------------------------------------------------------- #
def build_models(preprocess: str = "none", inner_jobs: int = 1, verbose: bool = False) -> dict:
    """Build baseline models with pure library defaults (seeds + execution flags only).

    preprocess="none"     -> RAW features, nothing between the data and the estimator.
    preprocess="standard" -> StandardScaler wrapped in a Pipeline for the scale-sensitive models
                             (LR, LDA, k-NN, SVM, MLP; refitted inside every training fold).
    CatBoost/LightGBM are scale-invariant and never scaled. TabNet is built inside fit_predict.
    verbose prints the 'not installed' notices (off in workers). inner_jobs is the n_jobs of the estimators themselves; workers pass 1 (joblib parallelises
    across jobs instead, so cores are not oversubscribed).
    """
    if preprocess not in {"none", "standard"}:
        raise ValueError(f"preprocess must be 'none' or 'standard', got {preprocess!r}")

    def wrap(estimator):
        return make_pipeline(StandardScaler(), estimator) if preprocess == "standard" else estimator

    models = {
        "Logistic Regression": wrap(LogisticRegression(random_state=RANDOM_SEED)),
        "Linear SVM": CalibratedClassifierCV(LinearSVC(random_state=RANDOM_SEED)),
        "Extra Trees": ExtraTreesClassifier(random_state=RANDOM_SEED, n_jobs=inner_jobs),
        "k-NN": wrap(KNeighborsClassifier(n_jobs=inner_jobs)),
        "SVM": wrap(SVC(random_state=RANDOM_SEED, probability=True)),
        "MLP": wrap(MLPClassifier(random_state=RANDOM_SEED)),
    }
    if HAS_CATBOOST:
        # Keep CatBoost on CPU in this joblib-based baseline; outer joblib handles parallelism.
        models["CatBoost"] = CatBoostClassifier(
            random_seed=RANDOM_SEED,
            verbose=False,
            thread_count=inner_jobs,
            allow_writing_files=False,
        )
    elif verbose:
        print("[skip] CatBoost not installed (`pip install catboost`) -- skipping.")

    if HAS_LGBM:
        models["LightGBM"] = LGBMClassifier(
            random_state=RANDOM_SEED, verbosity=-1, n_jobs=inner_jobs
        )
    elif verbose:
        print("[skip] LightGBM not installed (`pip install lightgbm`) -- skipping.")
    if HAS_TABNET:
        models["TabNet"] = None  # built fresh inside fit_predict (not sklearn-clonable)
    elif verbose:
        print("[skip] pytorch-tabnet not installed (`pip install pytorch-tabnet torch`) -- skipping.")
    return models


def _free_gpu() -> None:
    """Release cached GPU memory (no-op when torch/CUDA is unavailable)."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def fit_predict(name: str, model, X_train, y_train, X_eval, seed: int = RANDOM_SEED,
                preprocess: str = "none", tabnet_device: str = "auto"):
    """Fit one model on (X_train, y_train) and predict X_eval.

    Returns (y_pred, y_score, is_proba, fit_seconds).
    """
    if name == "TabNet":
        if preprocess == "standard":
            scaler = StandardScaler().fit(X_train)
            X_fit_array = scaler.transform(X_train).astype(np.float32)
            X_eval_array = scaler.transform(X_eval).astype(np.float32)
        else:  # raw
            X_fit_array = X_train.to_numpy(dtype=np.float32)
            X_eval_array = X_eval.to_numpy(dtype=np.float32)
        y_fit_array = y_train.to_numpy(dtype=np.int64)

        def _fit_on(device: str):
            clf = TabNetClassifier(seed=seed, verbose=0, device_name=device)
            start = time.time()
            clf.fit(X_fit_array, y_fit_array)
            fit_sec = time.time() - start
            out = (clf.predict(X_eval_array), clf.predict_proba(X_eval_array)[:, 1], True, fit_sec)
            del clf
            _free_gpu()          # release this job's GPU memory before the worker takes the next job
            return out

        try:
            return _fit_on(tabnet_device)
        except Exception as exc:
            if tabnet_device != "cpu" and "out of memory" in str(exc).lower():
                _free_gpu()
                return _fit_on("cpu")   # GPU full: rerun this job on CPU instead of losing it
            raise

    clf = model
    start = time.time()
    clf.fit(X_train, y_train)
    fit_sec = time.time() - start

    y_pred = clf.predict(X_eval)
    if hasattr(clf, "predict_proba"):
        probabilities = clf.predict_proba(X_eval)
        y_score = probabilities[:, list(clf.classes_).index(1)]
        is_proba = True
    elif hasattr(clf, "decision_function"):
        y_score = clf.decision_function(X_eval)
        is_proba = False
    else:
        y_score = None
        is_proba = False
    return y_pred, y_score, is_proba, fit_sec


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _safe_bce(y_true, y_score, is_proba: bool) -> float:
    if not is_proba or y_score is None:
        return float("nan")
    return float(log_loss(y_true, np.clip(np.asarray(y_score, dtype=float), 1e-7, 1.0 - 1e-7)))


def compute_metrics(y_true, y_pred, y_score, is_proba: bool = False) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    try:
        roc_auc = roc_auc_score(y_true, y_score) if y_score is not None else float("nan")
    except ValueError:
        roc_auc = float("nan")
    pr_auc = average_precision_score(y_true, y_score) if y_score is not None else float("nan")

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "FPR": fpr,
        "ROC_AUC": roc_auc,
        "MCC": matthews_corrcoef(y_true, y_pred),
        "PR_AUC": pr_auc,
        "LogLoss": _safe_bce(y_true, y_score, is_proba),
    }


# --------------------------------------------------------------------------- #
# Cross-validation: one independent job per (model, seed, fold), run in parallel
# --------------------------------------------------------------------------- #
def run_fold_job(name: str, seed: int, fold: int, train_idx, test_idx,
                 X: pd.DataFrame, y: pd.Series, preprocess: str, n_splits: int,
                 tabnet_device: str = "auto") -> dict:
    """Worker: fit ONE model on ONE fold and return validation metrics + out-of-fold scores.

    Runs inside a joblib worker process. BLAS/OpenMP threads and the estimators' own n_jobs
    are pinned to 1 so that parallelism comes only from joblib running many jobs at once.
    """
    with threadpool_limits(limits=1):
        try:
            import torch
            torch.set_num_threads(1)
        except ImportError:
            pass
        warnings.filterwarnings("ignore", category=ConvergenceWarning)

        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        n_te = len(X_te)

        # Score a probe of the training fold in the same pass to measure Train BCE
        probe = X_tr.iloc[: min(len(X_tr), TRAIN_PROBE_ROWS)]
        y_probe = y_tr.iloc[: len(probe)]
        X_eval = pd.concat([X_te, probe])

        model = build_models(preprocess, inner_jobs=1)[name]
        if model is not None:
            seed_params = {
                k: seed for k in model.get_params()
                if k.endswith("random_state") or k.endswith("random_seed")
            }
            if seed_params:
                model.set_params(**seed_params)
        try:
            y_pred, y_score, is_proba, fit_sec = fit_predict(
                name, model, X_tr, y_tr, X_eval, seed=seed, preprocess=preprocess,
                tabnet_device=tabnet_device,
            )
        except Exception as exc:  # keep one failing fold from killing the whole pool
            return {"name": name, "seed": seed, "fold": fold, "error": f"{type(exc).__name__}: {exc}"}

        y_pred = np.asarray(y_pred)
        y_score = None if y_score is None else np.asarray(y_score)
        va_pred = y_pred[:n_te]
        va_score = None if y_score is None else y_score[:n_te]
        tr_score = None if y_score is None else y_score[n_te:]

        metrics = compute_metrics(y_te, va_pred, va_score, is_proba=is_proba)
        metrics["Train_LogLoss"] = _safe_bce(y_probe, tr_score, is_proba)
        metrics.update({"Seed": seed, "Fold": fold, "Time_Sec": round(fit_sec, 2)})
        return {"name": name, "seed": seed, "fold": fold, "metrics": metrics,
                "test_idx": test_idx, "va_pred": va_pred, "va_score": va_score}


def cross_validate_all(names: list[str], X: pd.DataFrame, y: pd.Series, seeds: list[int],
                       n_splits: int, preprocess: str, n_jobs: int,
                       tabnet_jobs: int = 1, tabnet_device: str = "auto"):
    """Run every (model, seed, fold) job in parallel and regroup the results per model.

    CPU models share a pool of n_jobs workers. TabNet jobs run in their OWN, smaller pool
    (tabnet_jobs workers, default 1) AFTER the CPU pool has finished: every worker process opens
    its own CUDA context and copy of the data, so many parallel TabNet workers exhaust GPU memory.

    Returns (fold_results, oof): fold_results[name] is a DataFrame of per-fold metrics over all
    seeds; oof[name] = (pred, score) out-of-fold predictions of the FIRST seed (for diagnostics).
    """
    jobs = []
    for seed in seeds:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
            for name in names:
                jobs.append((name, seed, fold, tr, te))
    # Slowest CPU families first -> better load balancing across workers
    cost = {"SVM": 0, "MLP": 1, "k-NN": 2, "CatBoost": 3, "Extra Trees": 4, "LightGBM": 5}
    jobs.sort(key=lambda j: (cost.get(j[0], 9), j[1], j[2]))
    cpu_jobs = [j for j in jobs if j[0] != "TabNet"]
    gpu_jobs = [j for j in jobs if j[0] == "TabNet"]

    def dispatch(pool_jobs, workers, desc):
        print(f"Dispatching {len(pool_jobs)} {desc} jobs on {workers} worker(s)...")
        gen = Parallel(n_jobs=workers, return_as="generator_unordered")(
            delayed(run_fold_job)(name, seed, fold, tr, te, X, y, preprocess, n_splits, tabnet_device)
            for name, seed, fold, tr, te in pool_jobs
        )
        yield from (tqdm(gen, total=len(pool_jobs), desc=desc) if HAS_TQDM else gen)

    def all_results():
        if cpu_jobs:
            yield from dispatch(cpu_jobs, max(1, min(n_jobs, len(cpu_jobs))), "CPU")
        if gpu_jobs:
            yield from dispatch(gpu_jobs, max(1, min(tabnet_jobs, len(gpu_jobs))), "TabNet")

    iterator = all_results()

    rows: dict[str, list] = {n: [] for n in names}
    oof_pred = {n: pd.Series(np.nan, index=X.index, dtype=float) for n in names}
    oof_score = {n: pd.Series(np.nan, index=X.index, dtype=float) for n in names}
    errors: dict[str, str] = {}
    for res in iterator:
        name = res["name"]
        if "error" in res:
            errors[name] = res["error"]
            continue
        rows[name].append(res["metrics"])
        if res["seed"] == seeds[0]:
            oof_pred[name].iloc[res["test_idx"]] = res["va_pred"]
            if res["va_score"] is not None:
                oof_score[name].iloc[res["test_idx"]] = res["va_score"]

    fold_results, oof = {}, {}
    for name in names:
        if name in errors:
            print(f"  [error] {name} failed: {errors[name]}")
            continue
        df = pd.DataFrame(rows[name]).sort_values(["Seed", "Fold"]).reset_index(drop=True)
        fold_results[name] = df
        oof[name] = (oof_pred[name].astype(int), oof_score[name])
        print(f"  {name:<20s} PR-AUC = {df['PR_AUC'].mean():.4f} ± {df['PR_AUC'].std(ddof=1):.4f} | "
              f"F1 = {df['F1'].mean():.4f} ± {df['F1'].std(ddof=1):.4f} | "
              f"mean fit {df['Time_Sec'].mean():.1f}s")
    return fold_results, oof


def summarise_cv(fold_results: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse per-fold metrics into mean/std tables (numeric + report-friendly)."""
    numeric_rows = []
    for name, fold_df in fold_results.items():
        row = {
            "Model": name,
            "Mean_Fold_Time_Sec": fold_df["Time_Sec"].mean(),
            "Train_LogLoss_mean": fold_df["Train_LogLoss"].mean(),
            "Train_LogLoss_std": fold_df["Train_LogLoss"].std(ddof=1),
        }
        for col in METRIC_COLS:
            row[f"{col}_mean"] = fold_df[col].mean()
            row[f"{col}_std"] = fold_df[col].std(ddof=1)
        row["BCE_Gap"] = row["LogLoss_mean"] - row["Train_LogLoss_mean"]
        numeric_rows.append(row)

    numeric = (
        pd.DataFrame(numeric_rows)
        .sort_values("PR_AUC_mean", ascending=False)
        .reset_index(drop=True)
    )

    pretty = numeric[["Model"]].copy()
    for col in METRIC_COLS:
        pretty[col] = [
            "N/A" if pd.isna(m) else f"{m:.4f} ± {s:.4f}"
            for m, s in zip(numeric[f"{col}_mean"], numeric[f"{col}_std"])
        ]
    pretty["Mean_Fold_Time_Sec"] = numeric["Mean_Fold_Time_Sec"].round(2)
    return numeric, pretty


# --------------------------------------------------------------------------- #
# Generalization gap plot (Train BCE vs. Validation BCE — Distance to Ideal)
# --------------------------------------------------------------------------- #
def plot_generalization_gap(numeric: pd.DataFrame, out_dir: Path, n_features: int = 70) -> None:
    """Plot Validation BCE vs. Training BCE with (0, 0) as the Ideal Target.

    - Closer to (0, 0)      = stronger overall calibration & accuracy
    - Below the y = x line  = overfitting (validation loss > training loss)
    - Upper-right near y=x  = underfitting / high bias (both losses high)
    """
    valid = numeric.dropna(subset=["LogLoss_mean", "Train_LogLoss_mean"]).copy()
    omitted = numeric[numeric["LogLoss_mean"].isna()]["Model"].tolist()
    if valid.empty:
        return

    family_of = {m: f for f, members in FAMILIES.items() for m in members}
    fig, ax = plt.subplots(figsize=(7.4, 5.8))

    max_val = float(
        max(
            (valid["LogLoss_mean"] + valid["LogLoss_std"].fillna(0)).max(),
            (valid["Train_LogLoss_mean"] + valid["Train_LogLoss_std"].fillna(0)).max(),
        )
    )
    lim = max(0.35, max_val * 1.15)
    pad = lim * 0.04

    # Zero-overfitting diagonal (Train BCE = Val BCE) + subtle zone shading
    ax.plot([0, lim], [0, lim], ls="--", color="#888888", lw=1.2, label="Zero gap (Train = Val)", zorder=1)
    ax.fill_between([0, lim], [0, 0], [0, lim], color="#e45756", alpha=0.05, zorder=0)
    ax.text(
        lim * 0.96, lim * 0.12, "Overfitting zone\n(Val BCE > Train BCE)",
        ha="right", va="bottom", fontsize=8, color="#b03a39", alpha=0.85,
    )
    ax.text(
        lim * 0.68, lim * 0.78, "Underfitting / high bias\n(both losses high)",
        ha="center", va="bottom", fontsize=8, color="#555555", alpha=0.85,
    )

    # Ideal target pentagon at (0, 0)
    ax.scatter(
        [0.0], [0.0], marker="p", s=190, color="#6d7f91", edgecolor="white",
        linewidth=1.0, zorder=5, label="Ideal target (0, 0)",
    )

    # Plot each probabilistic baseline model colored by family
    seen_families = set()
    for _, row in valid.iterrows():
        name = row["Model"]
        fam = family_of.get(name, "Other")
        color = FAMILY_COLORS.get(fam, "#333333")
        x, y = float(row["LogLoss_mean"]), float(row["Train_LogLoss_mean"])
        xerr = float(row["LogLoss_std"]) if pd.notna(row["LogLoss_std"]) else 0.0
        yerr = float(row["Train_LogLoss_std"]) if pd.notna(row["Train_LogLoss_std"]) else 0.0

        lbl = fam if fam not in seen_families else None
        seen_families.add(fam)

        ax.errorbar(
            x, y, xerr=xerr, yerr=yerr, fmt="o", color=color, ecolor=color,
            elinewidth=1.1, capsize=3, markersize=8, markeredgecolor="white",
            markeredgewidth=0.9, label=lbl, zorder=4,
        )
        offsets = {
            "LightGBM": (-10, 10),
            "MLP": (8, -14),
            "CatBoost": (8, -4),
            "TabNet": (8, 6),
        }
        dx, dy = offsets.get(name, (6, 5))
        ha = "right" if dx < 0 else "left"
        ax.annotate(
            f"{name}\n(gap={x - y:+.3f})",
            xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            ha=ha, fontsize=7.8, color="#222222", zorder=6,
        )

    if omitted:
        note = "Excluded (no probabilities):\n" + ", ".join(f"{m} (default probability=False)" for m in omitted)
        ax.text(
            0.02, 0.98, note, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.5, color="#444444",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9),
        )

    ax.set_xlim(-pad, lim)
    ax.set_ylim(-pad, lim)
    ax.set_xlabel("Validation Binary Cross-Entropy (Log-Loss)  [← closer to ideal]", fontsize=9.5)
    ax.set_ylabel("Training Binary Cross-Entropy (Log-Loss)  [↓ closer to ideal]", fontsize=9.5)
    ax.set_title( f"Part A — Baseline Generalization Gap (Distance to Ideal Target, {n_features} Features)",fontsize=11,)    
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left" if not omitted else "center left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_dir / "generalization_gap_bce.png", dpi=150)
    plt.close(fig)


def first_fold(X: pd.DataFrame, y: pd.Series, n_splits: int = CV_FOLDS):
    """Fold-1 split of the same CV used in the baseline: (X_fit, y_fit, X_held, y_held)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    tr, te = next(iter(cv.split(X, y)))
    return X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]


# --------------------------------------------------------------------------- #
# Run log: everything printed to the console is also written to a .log file
# --------------------------------------------------------------------------- #
class _Tee:
    """File-like object that writes to several streams (console + log file)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for st in self.streams:
            st.write(text)
        return len(text)

    def flush(self):
        for st in self.streams:
            st.flush()


@contextmanager
def run_log(out_dir: Path, prefix: str = "baseline_run"):
    """Mirror stdout into <out_dir>/<prefix>_<timestamp>.log (same idea as the EDA log)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.log"
    original = sys.stdout
    with open(log_path, "w", encoding="utf-8") as fh:
        sys.stdout = _Tee(original, fh)
        try:
            print(f"Run timestamp : {datetime.now():%Y-%m-%d %H:%M:%S}")
            print(f"Command       : {' '.join(sys.argv)}")
            yield log_path
        finally:
            sys.stdout = original
    print(f"Log saved to  : {log_path.resolve()}")


# --------------------------------------------------------------------------- #
# Main baseline runner
# --------------------------------------------------------------------------- #
def run_baseline(quick: bool = False) -> None:
    out_dir = stage_dir("baseline_dir", quick)
    with run_log(out_dir):
        _run_baseline(quick, "none", get_jobs(), CV_FOLDS, selected_models(ALL_MODEL_NAMES),
                      out_dir, True, int(RUN.get("tabnet_jobs", 1)), "auto")


def _run_baseline(single_seed, preprocess, n_jobs, folds, model_names, out_dir, plots,
                  tabnet_jobs, tabnet_device) -> None:

    df = load_dataset()
    if "dedup_report" in df.attrs:
        print(f"Dedup report: {df.attrs['dedup_report']}")
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test(df)

    non_numeric = X_train.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise TypeError(
            "Baseline models require numeric features. "
            f"Non-numeric columns found: {non_numeric[:20]}. "
            "Handle encoding in the separately documented preprocessing stage."
        )
    if X_train.isna().any().any():
        raise ValueError("NaNs in X_train: the raw baseline does no imputation by design.")

    seeds_to_run = SEEDS[:1] if single_seed else SEEDS
    print(
        f"Train: {len(X_train):,} | Validation: {len(X_val):,} "
        f"| Held-out test: {len(X_test):,} | Features: {X_train.shape[1]}"
    )
    print(
        f"Preprocessing: {'NONE (raw features)' if preprocess == 'none' else 'StandardScaler (scale-sensitive models)'}"
    )
    print(
        f"{folds}-fold stratified CV x {len(seeds_to_run)} seed(s) {seeds_to_run} "
        "on the training split only (validation and test splits are not used in Part A)."
    )

    available = build_models(preprocess, verbose=True)
    runnable_names = [n for n in ALL_MODEL_NAMES if n in available and (not model_names or n in model_names)]
    if not runnable_names:
        print("No runnable models selected.")
        return

    t0 = time.time()
    fold_results, oof = cross_validate_all(
        runnable_names, X_train, y_train, seeds_to_run, folds, preprocess, n_jobs,
        tabnet_jobs=tabnet_jobs, tabnet_device=tabnet_device,
    )
    print(f"CV finished in {time.time() - t0:.1f}s")

    if not fold_results:
        print("No models produced results.")
        return

    # Report table + numeric table (used by b_compare_plots.py); per-fold scores and the rest live in the run log.
    numeric, pretty = summarise_cv(fold_results)
    pretty.to_csv(out_dir / "baseline_results.csv", index=False)
    # numeric means/stds (incl. Train_LogLoss) - read by b_compare_plots.py
    numeric.to_csv(out_dir / "baseline_results_numeric.csv", index=False)

    print(f"\n{'=' * 70}\nBASELINE CV RESULTS (saved to {out_dir.resolve()})\n{'=' * 70}")
    print(pretty.to_string(index=False))

    print(f"\n{'=' * 70}\nPER-FOLD SCORES (every model x seed x fold)\n{'=' * 70}")
    fold_table = pd.concat([d.assign(Model=n) for n, d in fold_results.items()])
    print(fold_table[["Model", "Seed", "Fold", "PR_AUC", "F1", "FPR", "MCC", "ROC_AUC",
                      "LogLoss", "Train_LogLoss", "Time_Sec"]].round(4).to_string(index=False))

    def step(label, fn):
        try:
            fn()
        except Exception as exc:
            print(f"\n[error] {label} failed: {type(exc).__name__}: {exc}")

    oof_arrays = {
        n: (p.to_numpy(), s_.to_numpy() if s_.notna().all() else None)
        for n, (p, s_) in oof.items()
    }
    if plots:
        n_feat = X_train.shape[1]
        step("generalization-gap plot", lambda: plot_generalization_gap(numeric, out_dir, n_features=n_feat))
        step("error analysis", lambda: run_evaluation(X_train, y_train, oof_arrays, out_dir))
    step("influencing factors", lambda: influencing_factors(X_train, y_train))
    step("slice checks", lambda: check_slices(X_train))
    step("robustness by condition", lambda: robustness_by_slice(X_train, y_train, oof_arrays))

    # Shortlist: best model per family by mean CV PR-AUC
    family_of = {m: f for f, members in FAMILIES.items() for m in members}
    shortlist = (
        numeric.assign(
            Family=numeric["Model"].map(family_of),
            Interpretability=numeric["Model"].map(INTERPRETABILITY),
        )
        .sort_values("PR_AUC_mean", ascending=False)
        .groupby("Family")
        .head(1)
    )
    print("\nSHORTLIST: best model of each family (by PR-AUC)")
    print(
        shortlist[[
            "Family", "Model", "PR_AUC_mean", "PR_AUC_std",
            "F1_mean", "FPR_mean", "Mean_Fold_Time_Sec", "Interpretability",
        ]].round(4).to_string(index=False)
    )
    print(f"\nBaseline outputs saved to {out_dir.resolve()}")


# --------------------------------------------------------------------------- #
# Error analysis & diagnostics
# --------------------------------------------------------------------------- #
def error_analysis(preds: dict, y_true, out_dir: Path) -> pd.DataFrame:
    """Confusion matrices + ROC / PR / DET curves + FP/FN table for all models."""
    y_true = np.asarray(y_true)
    names = list(preds)

    ncols = 4
    nrows = (len(names) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.4 * nrows), squeeze=False)
    axes = axes.ravel()
    rows = []
    for ax, name in zip(axes, names):
        y_pred = np.asarray(preds[name][0])
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, labels=[0, 1], display_labels=["legit", "phish"],
            normalize="true", values_format=".3f", cmap="Blues", ax=ax, colorbar=False,
        )
        ax.set_title(name, fontsize=9)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append({
            "Model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "FPR": fp / (fp + tn), "FNR": fn / (fn + tp),
        })
    for ax in axes[len(names):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices, out-of-fold predictions (row-normalised)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    errors = pd.DataFrame(rows).sort_values("FPR").reset_index(drop=True)
    print("\nERROR COUNTS (out-of-fold, training split)")
    print(errors.round(4).to_string(index=False))

    fig, (ax_roc, ax_pr, ax_det) = plt.subplots(1, 3, figsize=(16, 4.6))
    for name in names:
        score = preds[name][1]
        if score is None:
            continue
        score = np.asarray(score)
        fpr, tpr, _ = roc_curve(y_true, score)
        prec, rec, _ = precision_recall_curve(y_true, score)
        ax_roc.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_true, score):.4f})")
        ax_pr.plot(rec, prec, label=f"{name} ({average_precision_score(y_true, score):.4f})")
        ax_det.plot(np.clip(fpr, 1e-4, 1), np.clip(1 - tpr, 1e-4, 1), label=name)
    ax_roc.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax_roc.set(title="ROC (AUC)", xlabel="False positive rate", ylabel="True positive rate")
    ax_pr.set(title="Precision-Recall (AP)", xlabel="Recall", ylabel="Precision", ylim=(0.5, 1.01))
    ax_det.set(
        title="DET: lower-left is better", xlabel="False positive rate (log)",
        ylabel="False negative rate (log)", xscale="log", yscale="log",
    )
    for ax in (ax_roc, ax_pr, ax_det):
        ax.grid(alpha=0.25)
    ax_pr.legend(fontsize=7, loc="lower left")
    ax_roc.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_det.png", dpi=150)
    plt.close(fig)
    return errors


def misclassification_profile(name: str, y_true, y_pred, X: pd.DataFrame, out_dir: Path, top_k: int = 10) -> None:
    """Compare feature distributions between errors and correctly classified rows."""
    y_true = pd.Series(np.asarray(y_true), index=X.index)
    y_pred = pd.Series(np.asarray(y_pred), index=X.index)
    std = X.std().replace(0, np.nan)
    pairs = {
        "FP_vs_TN": ((y_pred == 1) & (y_true == 0), (y_pred == 0) & (y_true == 0)),
        "FN_vs_TP": ((y_pred == 0) & (y_true == 1), (y_pred == 1) & (y_true == 1)),
    }
    print(f"\nMISCLASSIFICATION PROFILE: {name}")
    for key, (err_mask, ref_mask) in pairs.items():
        if err_mask.sum() == 0 or ref_mask.sum() == 0:
            print(f"  {key}: no rows in one of the groups")
            continue
        effect = ((X[err_mask].mean() - X[ref_mask].mean()) / std).dropna()
        top = effect.reindex(effect.abs().sort_values(ascending=False).index).head(top_k)
        print(f"  {key}: {int(err_mask.sum())} error rows vs {int(ref_mask.sum())} reference rows")
        print(top.round(3).to_string())


def influencing_factors(X_train, y_train, top_k: int = 10) -> None:
    """Identify top influencing features on CV fold 1."""
    X_fit, y_fit, X_held, y_held = first_fold(X_train, y_train)

    if HAS_CATBOOST:
        tree_model = CatBoostClassifier(
            random_seed=RANDOM_SEED, verbose=False, thread_count=1,
            allow_writing_files=False,
        ).fit(X_fit, y_fit)
        perm = permutation_importance(
            tree_model, X_held, y_held, scoring="f1", n_repeats=5,
            random_state=RANDOM_SEED, n_jobs=CPU_JOBS,
        )
        tree_top = pd.Series(perm.importances_mean, index=X_train.columns).nlargest(top_k)
        print(f"\nINFLUENCING FACTORS: CatBoost, F1 drop when shuffled (top {top_k})")
        print(tree_top.round(4).to_string())
    else:
        print("\n[skip] CatBoost feature-importance diagnostic: install catboost to enable it.")

    # Diagnostic only (not a baseline model): standardise so coefficients are comparable.
    lr = make_pipeline(StandardScaler(), LogisticRegression(random_state=RANDOM_SEED))
    lr.fit(X_fit, y_fit)
    coef = pd.Series(lr[-1].coef_[0], index=X_train.columns)
    print(f"\nINFLUENCING FACTORS: Logistic Regression, standardised coefficient (top {top_k})")
    print(coef.reindex(coef.abs().nlargest(top_k).index).round(3).to_string())
    print("\nNote: correlated features share the credit, so one of a near-identical group can look weak.")


def check_slices(X: pd.DataFrame) -> None:
    """Validate CompPhish slice definitions on X_train."""
    has_q = X["no_of_questionmark"].gt(0).map({True: "'?' in URL", False: "no '?' in URL"})
    has_params = X["num_query_params"].gt(0).map({True: "num_query_params > 0", False: "num_query_params == 0"})
    print("1. Row shares: num_query_params vs '?' in the URL")
    print(pd.crosstab(has_params, has_q, normalize="index").round(3).to_string())

    print(
        f"\n2. url_length: min = {X['url_length'].min()}, median = {X['url_length'].median()}, "
        f"rows <= 0: {int((X['url_length'] <= 0).sum())}"
    )

    brand_cols = [
        "brand_subdomain", "brand_substring_domain", "brand_typo_dom",
        "fake_tld", "brand_in_path_query",
    ]
    any_brand = (X[brand_cols].sum(axis=1) > 0).mean()
    print(f"\n3. Brand-jacking prevalence: {any_brand:.1%} of rows trigger at least one brand feature")
    print(X[brand_cols].mean().round(3).to_string())

    html_flags = [
        "form_action_external", "Script_loaded_from_ext_domain",
        "suspicious_inline_js", "hidden_elements_html", "title_mismatch_with_domain",
    ]
    print("\n4. Key HTML content flag prevalence:")
    print(X[html_flags].mean().round(3).to_string())


def robustness_by_slice(X_train, y_train, preds: dict) -> None:
    """Out-of-fold F1 and FPR per URL / lookup condition."""
    y_true = pd.Series(np.asarray(y_train), index=X_train.index)
    f1_rows, fpr_rows = {}, {}
    for label, make_mask in SLICES.items():
        try:
            mask = make_mask(X_train)
        except KeyError:
            continue
        if mask.sum() < 50 or y_true[mask].nunique() < 2:
            continue
        key = f"{label} (n={int(mask.sum()):,}, {y_true[mask].mean():.0%} phishing)"
        f1_rows[key], fpr_rows[key] = {}, {}
        for name, (y_pred, _) in preds.items():
            y_pred_s = pd.Series(np.asarray(y_pred), index=X_train.index)
            f1_rows[key][name] = f1_score(y_true[mask], y_pred_s[mask], zero_division=0)
            tn, fp, fn, tp = confusion_matrix(y_true[mask], y_pred_s[mask], labels=[0, 1]).ravel()
            fpr_rows[key][name] = fp / (fp + tn) if (fp + tn) else float("nan")
    print("\nROBUSTNESS BY CONDITION (out-of-fold F1)")
    print(pd.DataFrame(f1_rows).T.round(3).to_string())
    print("\nROBUSTNESS BY CONDITION (out-of-fold FPR)")
    print(pd.DataFrame(fpr_rows).T.round(3).to_string())


def run_evaluation(X_train, y_train, preds: dict, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if preds:
        errors = error_analysis(preds, y_train, out_dir)
        candidates = errors[errors["FNR"] <= 0.10]
        pick = (candidates if not candidates.empty else errors).iloc[0]["Model"]
        misclassification_profile(pick, y_train, preds[pick][0], X_train, out_dir)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Part A: baseline models (all features, library defaults).")
    p.add_argument("--quick", action="store_true", help="one seed; results in <baseline_dir>_quick")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_baseline(parse_args().quick)