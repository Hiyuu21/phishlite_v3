"""
b_bias_variance.py - Fast Standalone Bias-Variance Curve Generator
(Part A Raw 70-Feature Baseline vs. Part B Preprocessed 60-Feature Tuned).

Speed optimizations:
  1. Incremental cache: reuses existing (Model, param) rows in bv_sweeps.csv unless --force is passed.
  2. Pre-transformed folds: fits Part B preprocessing once per CV fold instead of per grid point.
  3. Parallel CPU sweeps: runs all (param_value, fold) jobs across CPU_JOBS workers via joblib.

Usage:
    python b_bias_variance.py                  # reuses cached models; only runs changed x-axes
    python b_bias_variance.py --force          # recomputes all 8 models from scratch
    python b_bias_variance.py --quick          # uses *_quick directories
"""
from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from a_baseline import ALL_MODEL_NAMES, build_models
from b_tuning import (
    TORCH_DEVICE,
    TabNetSklearn,
    make_search_subsample,
    params_from_text,
    pipeline_for,
)
from load import CFG, RANDOM_SEED, RUN, load_dataset, stage_dir, train_val_test

warnings.filterwarnings("ignore", category=ConvergenceWarning)

CPU_JOBS = max(1, (os.cpu_count() or 2) - 2)
GPU_MODELS = {"MLP", "TabNet"}

# (swept_param, values, log_scale_x, invert_x) -> left to right is always low to high complexity
COMPLEXITY_SPECS = {
    "Logistic Regression": ("C", [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6], True, False),
    "Linear SVM":          ("estimator__C", [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0], True, False),
    "k-NN":                ("n_neighbors", [3, 5, 9, 15, 25, 35, 50, 75, 100, 150, 200], False, True),
    "SVM":                 ("C", [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4], True, False),
    "Extra Trees":         ("min_samples_leaf", [1, 2, 3, 5, 8, 12, 20, 35, 60, 100], False, True),
    "CatBoost":            ("depth", [4, 5, 6, 7, 8, 9, 10], False, False),
    "LightGBM":            ("min_child_samples", [2, 5, 10, 20, 35, 50, 75, 100, 150], False, True),
    "MLP":                 ("alpha", [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0], True, True),
    "TabNet":              ("n_steps", [1, 2, 3, 4, 5, 6, 8], False, False),
}


def _build_raw_baseline_estimator(name: str, inner_jobs: int = 1):
    """Retrieve the exact Part A unpreprocessed estimator from a_baseline.py."""
    if name == "TabNet":
        return TabNetSklearn(seed=RANDOM_SEED)
    raw_models = build_models(preprocess="none", inner_jobs=inner_jobs, verbose=False)
    return raw_models[name]


def _build_tuned_estimator(name: str, best_params_json: str, swept_param: str, use_pr: bool, inner_jobs: int = 1):
    """Retrieve the Part B final estimator (without pipeline wrapper; folds are pre-transformed)."""
    tuned_p = params_from_text(best_params_json)
    tuned_p.pop(swept_param, None)

    if name == "SVM" and not use_pr:
        tuned_p["probability"] = True
    if name in {"k-NN", "Extra Trees", "LightGBM"}:
        tuned_p["n_jobs"] = inner_jobs
    if name == "CatBoost":
        tuned_p["thread_count"] = inner_jobs
    if name == "TabNet":
        tuned_p["max_epochs"] = 150
        tuned_p["patience"] = 20

    pipe = pipeline_for(name, tuned_p)
    return pipe[-1]


def _score_pair(estimator, param: str, val, X_tr, y_tr, X_va, y_va, use_pr: bool) -> tuple[float, float]:
    """Fit one estimator on one pre-transformed fold and return (train_err, val_err)."""
    with threadpool_limits(limits=1):
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        clf = clone(estimator)
        target_param = (
            f"estimator__{param}"
            if param not in clf.get_params() and f"estimator__{param}" in clf.get_params()
            else param
        )
        clf.set_params(**{target_param: val})
        clf.fit(X_tr, y_tr)

        if hasattr(clf, "predict_proba"):
            p_tr = clf.predict_proba(X_tr)[:, 1]
            p_va = clf.predict_proba(X_va)[:, 1]
            if use_pr:
                return 1.0 - float(average_precision_score(y_tr, p_tr)), 1.0 - float(average_precision_score(y_va, p_va))
            tr_ll = float(log_loss(y_tr, np.clip(p_tr, 1e-7, 1.0 - 1e-7)))
            va_ll = float(log_loss(y_va, np.clip(p_va, 1e-7, 1.0 - 1e-7)))
            return tr_ll, va_ll

        s_tr = clf.decision_function(X_tr)
        s_va = clf.decision_function(X_va)
        return 1.0 - float(average_precision_score(y_tr, s_tr)), 1.0 - float(average_precision_score(y_va, s_va))


def _sweep_model(
    name: str,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    final_cols: list[str],
    best_params_json: str,
    quick: bool,
    use_pr: bool,
) -> list[dict]:
    """Compute both baseline and tuned complexity curves for a single model."""
    t0 = time.time()
    param, values, _, _ = COMPLEXITY_SPECS[name]
    print(f"[bias-variance] {name}: sweeping {param} ...")

    X_sub_raw, y_sub = make_search_subsample(name, X_train_raw, y_train, quick=quick)
    X_sub_final = X_sub_raw[final_cols]
    y_arr = np.asarray(y_sub)
    cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    splits = list(cv3.split(X_sub_raw, y_arr))

    # Pre-transform Part B folds once instead of refitting StandardScaler on every grid point
    pre_template = pipeline_for(name)[:-1]
    raw_folds, tuned_folds = [], []
    for tr_idx, va_idx in splits:
        raw_folds.append((X_sub_raw.iloc[tr_idx], y_arr[tr_idx], X_sub_raw.iloc[va_idx], y_arr[va_idx]))
        pre = clone(pre_template)
        X_tr_t = pre.fit_transform(X_sub_final.iloc[tr_idx], y_arr[tr_idx])
        X_va_t = pre.transform(X_sub_final.iloc[va_idx])
        tuned_folds.append((X_tr_t, y_arr[tr_idx], X_va_t, y_arr[va_idx]))

    is_gpu = (TORCH_DEVICE == "cuda") and (name in GPU_MODELS)
    inner_jobs = CPU_JOBS if is_gpu else 1
    base_est = _build_raw_baseline_estimator(name, inner_jobs=inner_jobs)
    tuned_est = _build_tuned_estimator(name, best_params_json, param, use_pr, inner_jobs=inner_jobs)

    rows: list[dict] = []
    for arm, est, folds in (("baseline", base_est, raw_folds), ("tuned", tuned_est, tuned_folds)):
        tasks = [(v_idx, f_idx, val, fold) for v_idx, val in enumerate(values) for f_idx, fold in enumerate(folds)]
        if is_gpu:
            results = [_score_pair(est, param, val, *fold, use_pr) for _, _, val, fold in tasks]
        else:
            results = Parallel(n_jobs=min(CPU_JOBS, len(tasks)))(
                delayed(_score_pair)(est, param, val, *fold, use_pr) for _, _, val, fold in tasks
            )

        tr_mat = np.zeros((len(values), len(folds)))
        va_mat = np.zeros((len(values), len(folds)))
        for (v_idx, f_idx, _, _), (tr_e, va_e) in zip(tasks, results):
            tr_mat[v_idx, f_idx] = tr_e
            va_mat[v_idx, f_idx] = va_e

        for v_idx, val in enumerate(values):
            xi = val[0] if isinstance(val, tuple) else val
            rows.append({
                "Model": name,
                "arm": arm,
                "param": param,
                "x": xi,
                "train_mean": float(tr_mat[v_idx].mean()),
                "train_std": float(tr_mat[v_idx].std()),
                "val_mean": float(va_mat[v_idx].mean()),
                "val_std": float(va_mat[v_idx].std()),
            })

    print(f"  -> {name} finished in {time.time() - t0:.1f}s")
    return rows


def generate_bias_variance_curves(
    baseline_csv: Path,
    tuning_csv: Path,
    features_file: Path,
    out_dir: Path,
    models: list[str] | None = None,
    quick: bool = False,
    metric: str = "logloss",
    force: bool = False,
) -> pd.DataFrame:
    if not baseline_csv.exists():
        raise FileNotFoundError(f"Baseline results not found: {baseline_csv}")
    if not tuning_csv.exists():
        raise FileNotFoundError(f"Tuning results not found: {tuning_csv}")
    if not features_file.exists():
        raise FileNotFoundError(f"Final features file not found: {features_file}")

    base_df = pd.read_csv(baseline_csv).set_index("Model")
    tune_df = pd.read_csv(tuning_csv).set_index("Model")
    final_cols = features_file.read_text().split()

    requested = models or (RUN.get("models") or ALL_MODEL_NAMES)
    run_list = [
        m for m in requested
        if m in COMPLEXITY_SPECS and m in base_df.index and m in tune_df.index
    ]
    if not run_list:
        raise ValueError("No overlapping models found across baseline CSV, tuning CSV, and specs.")

    use_pr = metric.lower() == "pr_auc"
    ylabel = "1 - PR-AUC (Lower is Better)" if use_pr else "Binary Cross-Entropy (Log-Loss)"

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "bv_sweeps.csv"
    metric_tag = "pr_auc" if use_pr else "logloss"
    needed_cols = {"metric", "params", "n_raw", "n_final"}
    cached_df = pd.read_csv(csv_path) if (csv_path.exists() and not force) else pd.DataFrame()
    if not cached_df.empty and not needed_cols <= set(cached_df.columns):
        print(f"[cache] {csv_path.name} is in the old format (no metric/params columns) -> recomputing")
        cached_df = pd.DataFrame()

    # Determine which models actually need computing vs. reusing from bv_sweeps.csv
    to_compute = []
    for name in run_list:
        expected_param = COMPLEXITY_SPECS[name][0]
        if not cached_df.empty:
            hit = cached_df[
                (cached_df["Model"] == name)
                & (cached_df["param"] == expected_param)
                & (cached_df["metric"] == metric_tag)
                & (cached_df["params"] == tune_df.loc[name, "Best_params"])
            ]
            if len(hit) == 2 * len(COMPLEXITY_SPECS[name][1]):
                print(f"[cache] Reusing {name} ({expected_param}) from {csv_path.name}")
                continue
        to_compute.append(name)

    X_train_raw = None
    if to_compute:
        df = load_dataset()
        X_train_raw, _, _, y_train, _, _ = train_val_test(df, seed=RANDOM_SEED)
        new_rows: list[dict] = []
        for name in to_compute:
            new_rows.extend(
                _sweep_model(name, X_train_raw, y_train, final_cols, tune_df.loc[name, "Best_params"], quick, use_pr)
            )
        new_df = pd.DataFrame(new_rows)
        new_df["metric"] = metric_tag
        new_df["params"] = new_df["Model"].map(tune_df["Best_params"])
        new_df["n_raw"] = int(X_train_raw.shape[1])
        new_df["n_final"] = len(final_cols)
        if not cached_df.empty:
            # drop only this metric's stale rows for the recomputed models; keep the other metric's rows
            stale = cached_df["Model"].isin(to_compute) & (cached_df["metric"] == metric_tag)
            cached_df = cached_df[~stale]
            sweeps_df = pd.concat([cached_df, new_df], ignore_index=True)
        else:
            sweeps_df = new_df
        sweeps_df.to_csv(csv_path, index=False)
    else:
        sweeps_df = cached_df

    # Render figure directly from sweeps_df + saved 5-fold CSV metrics
    ncols = min(4, len(run_list))
    nrows = (len(run_list) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.1 * nrows), squeeze=False)
    axes = axes.ravel()

    for ax, name in zip(axes, run_list):
        param, _, log_x, invert_x = COMPLEXITY_SPECS[name]
        sub = sweeps_df[
            (sweeps_df["Model"] == name) & (sweeps_df["param"] == param) & (sweeps_df["metric"] == metric_tag)
        ]

        arms = [
            ("baseline", "#4c78a8", dict(tr_lw=1.7, va_lw=2.2, ms=4.8, marker="o", va_ls="--")),
            ("tuned",    "#e45756", dict(tr_lw=1.6, va_lw=2.1, ms=4.5, marker="D", va_ls="-")),
        ]
        for arm, color, st in arms:
            arm_df = sub[sub["arm"] == arm]
            x_plot = arm_df["x"].to_numpy()
            tr_m = arm_df["train_mean"].to_numpy()
            va_m = arm_df["val_mean"].to_numpy()
            va_s = arm_df["val_std"].to_numpy()

            ax.plot(x_plot, va_m, linestyle=st["va_ls"], marker=st["marker"], color=color,
                    lw=st["va_lw"], ms=st["ms"], alpha=0.95, zorder=3, label=f"{arm} val")
            ax.fill_between(x_plot, va_m - va_s, va_m + va_s, color=color, alpha=0.10, zorder=1)
            ax.plot(x_plot, tr_m, linestyle=":", marker=st["marker"], color=color,
                    markerfacecolor="white", markeredgewidth=1.4, lw=st["tr_lw"],
                    ms=st["ms"] + 1.5, alpha=0.95, zorder=4, label=f"{arm} train")

        if log_x:
            ax.set_xscale("log")
        if invert_x:
            ax.invert_xaxis()

        # 1. Mark the sweep-curve validation minimum (star) on both baseline and tuned arms
        for arm, star_color in (("baseline", "#1f4e78"), ("tuned", "#b22222")):
            arm_df = sub[sub["arm"] == arm]
            best_row = arm_df.loc[arm_df["val_mean"].idxmin()]
            ax.scatter(
                [best_row["x"]], [best_row["val_mean"]],
                marker="*", s=135, color=star_color, edgecolors="white", linewidths=0.7,
                zorder=6, label=f"{arm} curve min" if name == run_list[0] else None,
            )

        # 2. Mark Optuna's selected hyperparameter value (vertical line for 1D scalar params)
        opt_raw = params_from_text(tune_df.loc[name, "Best_params"]).get(param)
        opt_pos = {
            "Logistic Regression": (0.97, 0.56, "right", "top"),
        }.get(name, (0.03, 0.96, "left", "top"))

        if isinstance(opt_raw, (int, float)) and not isinstance(opt_raw, bool):
            ax.axvline(
                opt_raw, color="#2ca02c", linestyle="-.", linewidth=1.2, alpha=0.85, zorder=2,
                label="Optuna selected" if name == run_list[0] else None,
            )
            opt_lbl = f"Optuna: {opt_raw:g}" if isinstance(opt_raw, int) or opt_raw >= 0.01 else f"Optuna: {opt_raw:.1e}"
            ax.text(
                opt_pos[0], opt_pos[1], opt_lbl, transform=ax.transAxes, ha=opt_pos[2], va=opt_pos[3],
                fontsize=7, color="#1e7e1e",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#b7dfb7", alpha=0.9),
            )
        elif isinstance(opt_raw, tuple):
            ax.text(
                opt_pos[0], opt_pos[1], f"Optuna: {list(opt_raw)}", transform=ax.transAxes, ha=opt_pos[2], va=opt_pos[3],
                fontsize=7, color="#1e7e1e",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#b7dfb7", alpha=0.9),
            )

        if use_pr:
            b_val, t_val = base_df.loc[name, "PR_AUC_mean"], tune_df.loc[name, "Tuned_PR_AUC"]
            stat_line = f"5-fold PR-AUC: {b_val:.4f} → {t_val:.4f}"
        else:
            b_val, t_val = base_df.loc[name, "LogLoss_mean"], tune_df.loc[name, "Tuned_LogLoss"]
            stat_line = f"5-fold BCE: {b_val:.4f} → {t_val:.4f}"

        ax.set_title(f"{name}\n{stat_line}", fontsize=9)
        ax.set_xlabel(f"{param} (→ higher complexity)", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(alpha=0.25)

    for ax in axes[len(run_list):]:
        ax.axis("off")

    n_raw_feats = int(sweeps_df.loc[sweeps_df["metric"] == metric_tag, "n_raw"].iloc[0])
    axes[0].legend(fontsize=7.5, loc="best")
    fig.suptitle(
        f"Part A Raw Baseline ({n_raw_feats} Features) vs. "
        f"Part B Tuned ({len(final_cols)} Features) — Bias-Variance Curves",
        fontsize=11,
    )
    fig.tight_layout()

    png_path = out_dir / "bias_variance_curves.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved curve figure -> {png_path.resolve()}")
    print(f"Saved sweep table  -> {csv_path.resolve()}")
    return sweeps_df


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Plot Part A Baseline vs. Part B Tuned bias-variance curves.")
    p.add_argument("--quick", action="store_true", help="use <baseline_dir>_quick and <tuning_dir>_quick")
    p.add_argument("--force", action="store_true", help="ignore bv_sweeps.csv cache and recompute all models")
    p.add_argument("--baseline", default=None, help="override path to baseline_results_numeric.csv")
    p.add_argument("--tuning", default=None, help="override path to tuning_results.csv")
    p.add_argument("--out-dir", default=None, help="override output directory")
    p.add_argument("--metric", choices=["logloss", "pr_auc"], default="logloss", help="y-axis error metric")
    p.add_argument("--models", nargs="+", default=None, help="optional subset of model names")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    base_dir = stage_dir("baseline_dir", args.quick)
    tune_dir = stage_dir("tuning_dir", args.quick)

    baseline_csv = Path(args.baseline) if args.baseline else (base_dir / "baseline_results_numeric.csv")
    tuning_csv = Path(args.tuning) if args.tuning else (tune_dir / "tuning_results.csv")
    out_dir = Path(args.out_dir) if args.out_dir else tune_dir
    features_file = Path(CFG["paths"]["features_final"])

    generate_bias_variance_curves(
        baseline_csv=baseline_csv,
        tuning_csv=tuning_csv,
        features_file=features_file,
        out_dir=out_dir,
        models=args.models,
        quick=args.quick,
        metric=args.metric,
        force=args.force,
    )


if __name__ == "__main__":
    main()