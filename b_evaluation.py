"""
b_evaluation.py - Part B Steps 11-13: single locked test evaluation, generalization gap plot,
paired comparison of the ensemble vs the tuned single model vs the baselines, robustness &
stress tests, error analysis, interpretability (grouped permutation importance + SHAP), and
multi-sheet Excel reporting (<final_dir>/final_results.xlsx).

Models compared on the locked test set (same rows, same metrics):
    Raw Part A (X)  - a_baseline.py library defaults, raw features, all columns kept by load.py (F7/F8 dropped)   (skipped if X cannot be rebuilt)
    Baseline (X)    - library defaults inside the Part B pipeline (scaled, final features)
    Tuned (X)       - Optuna winner of the same pipeline, with its tuned threshold
    Ensemble (m)    - winning ensemble from b_ensemble.py
where X is the best single model by Tuned_PR_AUC.
An apples-to-apples block then repeats Raw / Default / Tuned / Ensemble on the FULL final feature set and on the
URL-only subset (sheets FeatureSet_Comparison / FeatureSet_Paired, plot feature_set_comparison.png); skip it with --no-feature-sets. "Tuned vs Baseline" therefore isolates the tuning effect.

Usage (run after b_ensemble.py):
    python b_evaluation.py            # reads <artifacts_dir>/models.joblib
    python b_evaluation.py --quick    # reads/writes the *_quick folders
    python b_evaluation.py --all-models   # also compares raw / default / tuned for EVERY tuned model (slower)

Every run writes a log to <final_dir>/logs/ holding EVERY table and diagnostic. Only the headline results are also
saved as files (KEEP_SHEETS / KEEP_PLOTS below); the rest stay in the log only.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score, log_loss, roc_curve,
)
from sklearn.model_selection import cross_val_predict

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from a_baseline import CPU_JOBS, SLICES, misclassification_profile  # noqa: E402
from b_ensemble import (  # noqa: E402
    EnsembleModel, _to_logit, fit_blend_weights, make_meta_learner, prob_pipeline, tune_threshold,
)
from b_bias_variance import _build_raw_baseline_estimator  # noqa: E402  (single source for the Part A raw baselines)
from b_experiments import all_metrics, make_cv  # noqa: E402
from b_tuning import params_from_text  # noqa: E402
from eda import feature_group  # noqa: E402
from load import CFG, DEFAULT_LABEL, RANDOM_SEED, load_dataset, stage_dir, train_val_test  # noqa: E402
from runlog import run_log  # noqa: E402

# Paths depend on --quick: set_paths() rebinds them (same convention as b_ensemble.py).
OUT_DIR = Path(CFG["paths"]["final_dir"])
ARTIFACT_DIR = Path(CFG["paths"]["artifacts_dir"])
N_BOOTSTRAP = 1000
N_SHAP_SAMPLES = 500
INCLUDE_PART_A_RAW = True                      # add the raw Part A baseline as the first row of the comparison
URL_SIDE_GROUPS = {"URL-based", "Brand-jacking"}   # feature groups computable without fetching the page

# --- Output policy -------------------------------------------------------------------------------------------------
# Everything is printed, so it is all in the run log. Only the items below are ALSO saved as files; edit to keep more.
# app.py reads the FeatureSet_Comparison sheet and calibration_and_det.png, so keep those two.
KEEP_SHEETS = ("Test_Results", "Paired_Deltas", "McNemar", "Robustness", "FeatureSet_Comparison", "All_Models_Test")
KEEP_PLOTS = (
    "calibration_and_det", "final_generalization_gap_bce", "feature_set_comparison",
    "grouped_permutation_importance", "shap_summary", "all_models_test_comparison",
    "confusion_matrix",
)
# Log-only by default: sheets FeatureSet_Paired, Ensemble_vs_Members, All_Models_Deltas, Ensemble_CV (= ensemble_results.csv);
# plots shap_waterfall_tp_phishing / shap_waterfall_misclassified (their top contributions are printed instead).


def keep_plot(name: str) -> bool:
    return name in KEEP_PLOTS


def set_paths(quick: bool) -> None:
    global OUT_DIR, ARTIFACT_DIR
    OUT_DIR = stage_dir("final_dir", quick)
    ARTIFACT_DIR = stage_dir("artifacts_dir", quick)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_artifacts():
    bundle_path = ARTIFACT_DIR / "models.joblib"
    if not bundle_path.exists():
        sys.exit(f"{bundle_path} not found. Run b_ensemble.py first.")
    bundle = joblib.load(bundle_path)
    return bundle, bundle["meta"], bundle["baseline"], bundle["tuned"], bundle["ensemble"]


def _bce(y_true: np.ndarray, proba: np.ndarray) -> float:
    return float(log_loss(y_true, np.clip(np.asarray(proba, dtype=float), 1e-7, 1.0 - 1e-7)))


def _tpr_at_fpr(y: np.ndarray, proba: np.ndarray, fpr: float = 0.01) -> float:
    """Recall at a fixed false-positive rate (threshold-free: every model is read at the same FPR budget)."""
    neg, pos = proba[y == 0], proba[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    return float((pos > np.quantile(neg, 1.0 - fpr)).mean())


def _eval_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    """All 5 standard metrics plus Binary Cross-Entropy (LogLoss) and recall at 1% FPR."""
    m = all_metrics(y_true, proba, threshold)
    m["LogLoss"] = _bce(y_true, proba)
    m["TPR_at_1pct_FPR"] = _tpr_at_fpr(y_true, proba, 0.01)
    return m


def bootstrap_ci(y_true: np.ndarray, proba: np.ndarray, threshold: float, n_boot: int = N_BOOTSTRAP) -> dict:
    """95% bootstrap confidence intervals for all 7 metrics (5 standard + LogLoss + TPR_at_1pct_FPR)."""
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(y_true)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        samples.append(_eval_metrics(yt, proba[idx], threshold))
    df = pd.DataFrame(samples)
    out = {}
    for col in df.columns:
        lo, hi = np.percentile(df[col], [2.5, 97.5])
        out[f"{col}_CI_low"] = round(float(lo), 4)
        out[f"{col}_CI_high"] = round(float(hi), 4)
    return out


CORE_METRICS = ("PR_AUC", "LogLoss", "F1", "FPR", "TPR_at_1pct_FPR")
THRESHOLD_FREE = ("PR_AUC", "LogLoss", "TPR_at_1pct_FPR")   # fair when models use different thresholds
HIGHER_IS_BETTER = {"PR_AUC": True, "LogLoss": False, "F1": True, "FPR": False, "TPR_at_1pct_FPR": True}


def _core_metrics(y: np.ndarray, proba: np.ndarray, thr: float) -> dict:
    pred = (proba >= thr).astype(int)
    neg = max(int((y == 0).sum()), 1)
    return {
        "PR_AUC": float(average_precision_score(y, proba)),
        "LogLoss": _bce(y, proba),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "FPR": float(((pred == 1) & (y == 0)).sum() / neg),
        "TPR_at_1pct_FPR": _tpr_at_fpr(y, proba, 0.01),
    }


def paired_bootstrap(
    y_true: np.ndarray, probas: dict, thresholds: dict, pairs: list[tuple[str, str]],
    n_boot: int = N_BOOTSTRAP, metrics: tuple[str, ...] = CORE_METRICS,
) -> pd.DataFrame:
    """95% bootstrap CI of the DIFFERENCE (challenger - reference), resampling the SAME test rows for every model.

    P_challenger_better = share of resamples in which the challenger wins that metric.
    CI_excludes_0 = the 95% interval of the difference does not contain 0.
    Use metrics=THRESHOLD_FREE when the models are read at different thresholds (F1/FPR then depend on the threshold).
    """
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(y_true)
    draws = {label: {m: [] for m in metrics} for label in probas}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        for label, p in probas.items():
            vals = _core_metrics(yt, p[idx], thresholds[label])
            for m in metrics:
                draws[label][m].append(vals[m])

    rows = []
    for challenger, reference in pairs:
        for m in metrics:
            d = np.asarray(draws[challenger][m]) - np.asarray(draws[reference][m])
            lo, hi = np.percentile(d, [2.5, 97.5])
            better = (d > 0) if HIGHER_IS_BETTER[m] else (d < 0)
            rows.append({
                "Comparison": f"{challenger} vs {reference}",
                "Metric": m,
                "Delta_mean": round(float(d.mean()), 5),
                "CI_low": round(float(lo), 5),
                "CI_high": round(float(hi), 5),
                "P_challenger_better": round(float(better.mean()), 3),
                "CI_excludes_0": bool(lo > 0 or hi < 0),
            })
    return pd.DataFrame(rows)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, label_a: str, label_b: str) -> dict:
    """Compare two classifiers on the exact same test rows via their disagreements."""
    right_a = pred_a == y_true
    right_b = pred_b == y_true
    b = int(np.sum(right_a & ~right_b))     # A right, B wrong
    c = int(np.sum(~right_a & right_b))     # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        stat, p_val = 0.0, 1.0
    elif n_disc < 25:
        stat = float("nan")
        p_val = float(binomtest(min(b, c), n_disc, 0.5).pvalue)
    else:
        stat = float((abs(b - c) - 1) ** 2 / n_disc)
        p_val = float(chi2.sf(stat, df=1))
    return {
        "Comparison": f"{label_b} vs {label_a}",
        "A_only_correct": b,
        "B_only_correct": c,
        "Statistic": round(stat, 4) if not np.isnan(stat) else None,
        "p_value": round(p_val, 6),
        "Significant_0.05": p_val < 0.05,
    }


def export_final_workbook(
    test_df: pd.DataFrame,
    mc_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    robust_df: pd.DataFrame,
    out_dir: Path,
    extra_sheets: dict[str, pd.DataFrame] | None = None,
) -> None:
    """Consolidate all reporting tables into one multi-sheet Excel workbook."""
    xlsx_path = out_dir / "final_results.xlsx"
    sheets: dict[str, pd.DataFrame] = {
        "Test_Results": test_df,
        "Paired_Deltas": paired_df,
        "McNemar": mc_df,
        "Robustness": robust_df.round(4),
        **(extra_sheets or {}),
    }
    ens_csv = out_dir / "ensemble_results.csv"
    if ens_csv.exists():
        sheets["Ensemble_CV"] = pd.read_csv(ens_csv).round(4)
    log_only = [s for s in sheets if s not in KEEP_SHEETS]
    sheets = {s: df for s, df in sheets.items() if s in KEEP_SHEETS}
    if log_only:
        print(f"Sheets kept in the run log only (not in the workbook): {log_only}")

    try:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            for sheet_name, df in sheets.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"Saved consolidated Excel report -> {xlsx_path.resolve()} (sheets: {list(sheets)})")
    except ImportError:
        print("[warn] openpyxl not installed (`pip install openpyxl`) -- falling back to CSV exports.")
        test_df.to_csv(out_dir / "test_results.csv", index=False)
        paired_df.to_csv(out_dir / "paired_deltas.csv", index=False)
        mc_df.to_csv(out_dir / "mcnemar_results.csv", index=False)
        robust_df.to_csv(out_dir / "robustness_summary.csv", index=False)


# --------------------------------------------------------------------------- #
# Single locked test evaluation + 3-stage generalization gap plot
# --------------------------------------------------------------------------- #
def test_evaluation(
    models: dict, X_test_full: pd.DataFrame, y_test: pd.Series, pairs: list[tuple[str, str]]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """models: label -> {"model", "thresh", "cols"}; pairs: (challenger, reference) labels to compare."""
    print(f"\n{'=' * 70}\nSINGLE LOCKED TEST EVALUATION (n={len(X_test_full):,})\n{'=' * 70}")
    y_arr = np.asarray(y_test)
    rows = []
    probas, preds, thresholds = {}, {}, {}

    for label, spec in models.items():
        model, thresh, cols = spec["model"], spec["thresh"], spec["cols"]
        proba = model.predict_proba(X_test_full[cols])[:, 1]
        pred = (proba >= thresh).astype(int)
        probas[label], preds[label], thresholds[label] = proba, pred, thresh

        m = _eval_metrics(y_arr, proba, thresh)
        ci = bootstrap_ci(y_arr, proba, thresh)
        brier = brier_score_loss(y_arr, proba)
        row = {"Model": label, "Features": len(cols), "Threshold": thresh, "Brier": round(float(brier), 5)}
        for k, v in m.items():
            row[k] = round(float(v), 4)
        row.update(ci)
        rows.append(row)

    results = pd.DataFrame(rows)
    show_cols = [
        "Model", "Features", "Threshold", "PR_AUC", "PR_AUC_CI_low", "PR_AUC_CI_high",
        "LogLoss", "TPR_at_1pct_FPR", "F1", "FPR", "MCC", "ROC_AUC", "Brier",
    ]
    print(results[show_cols].to_string(index=False))

    # Paired bootstrap of the differences (same resampled rows for every model)
    paired_df = paired_bootstrap(y_arr, probas, thresholds, pairs)
    print("\nPAIRED BOOTSTRAP OF DIFFERENCES (challenger - reference; LogLoss/FPR: negative = challenger better):")
    print(paired_df.to_string(index=False))

    # McNemar's pairwise tests on the same pairs
    mc_rows = [mcnemar_test(y_arr, preds[ref], preds[ch], ref, ch) for ch, ref in pairs]
    mc_df = pd.DataFrame(mc_rows)
    print("\nMCNEMAR'S TEST (locked test set; A = reference, B = challenger):")
    print(mc_df.to_string(index=False))

    # Calibration curve + DET curve
    fig, (ax_cal, ax_det) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for label, proba in probas.items():
        frac_pos, mean_pred = calibration_curve(y_arr, proba, n_bins=10, strategy="uniform")
        brier = brier_score_loss(y_arr, proba)
        ax_cal.plot(mean_pred, frac_pos, "o-", label=f"{label} (Brier={brier:.4f})")

        fpr, tpr, _ = roc_curve(y_arr, proba)
        ax_det.plot(np.clip(fpr, 1e-4, 1.0), np.clip(1.0 - tpr, 1e-4, 1.0), label=label)

    ax_cal.plot([0, 1], [0, 1], "k:", lw=0.9, label="Perfect calibration")
    ax_cal.set(title="Calibration curve (test set)", xlabel="Mean predicted probability", ylabel="Fraction of phishing")
    ax_cal.legend(fontsize=8)
    ax_cal.grid(alpha=0.25)

    ax_det.set(
        title="DET curve (lower-left is better)",
        xlabel="False positive rate (log)",
        ylabel="False negative rate (log)",
        xscale="log",
        yscale="log",
    )
    ax_det.legend(fontsize=8)
    ax_det.grid(alpha=0.25)

    fig.tight_layout()
    if keep_plot("calibration_and_det"):
        fig.savefig(OUT_DIR / "calibration_and_det.png", dpi=150)
        print(f"Saved calibration & DET plot -> {OUT_DIR / 'calibration_and_det.png'}")
    plt.close(fig)
    return results, mc_df, paired_df, {"probas": probas, "preds": preds}


def plot_final_generalization_gap(
    models: dict,
    X_train_full: pd.DataFrame,
    y_train: pd.Series,
    test_probas: dict[str, np.ndarray],
    y_test: pd.Series,
    out_dir: Path,
) -> None:
    """Plot Test BCE vs. Train BCE for each stage, with arrows along the progression toward the (0, 0) ideal."""
    y_tr_arr = np.asarray(y_train)
    y_te_arr = np.asarray(y_test)

    points = []
    for label, spec in models.items():
        tr_bce = _bce(y_tr_arr, spec["model"].predict_proba(X_train_full[spec["cols"]])[:, 1])
        te_bce = _bce(y_te_arr, test_probas[label])
        points.append((label, te_bce, tr_bce))

    print("\nGENERALIZATION GAP (Binary Cross-Entropy; gap = Test - Train):")
    print(pd.DataFrame([{"Model": lb, "Train_BCE": round(tr, 4), "Test_BCE": round(te, 4), "Gap": round(te - tr, 4)}
                        for lb, te, tr in points]).to_string(index=False))
    if not keep_plot("final_generalization_gap_bce"):
        return

    lim = max(0.14, max(max(x, y) for _, x, y in points) * 1.28)
    pad = lim * 0.05

    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    ax.plot([0, lim], [0, lim], ls="--", color="#888888", lw=1.2, label="Zero gap (Train = Test)", zorder=1)
    ax.fill_between([0, lim], [0, 0], [0, lim], color="#e45756", alpha=0.05, zorder=0)
    ax.text(
        lim * 0.96, lim * 0.05, "Overfitting zone\n(Test BCE > Train BCE)",
        ha="right", va="bottom", fontsize=8, color="#b03a39", alpha=0.85,
    )

    # Ideal target pentagon at (0, 0)
    ax.scatter(
        [0.0], [0.0], marker="p", s=190, color="#6d7f91", edgecolor="white",
        linewidth=1.0, zorder=5, label="Ideal target (0, 0)",
    )

    colors = ["#999999", "#4c78a8", "#f58518", "#54a24b"]
    offsets = [(12, 16), (-14, 20), (16, -26), (-16, 24)]  # keep close labels separated
    if len(points) == 3:   # no raw Part A row: keep the original three-colour scheme
        colors, offsets = colors[1:], [(10, 14), (16, -24), (-16, 22)]

    for idx, (label, x, y) in enumerate(points):
        c = colors[idx % len(colors)]
        ax.scatter([x], [y], s=105, color=c, edgecolor="white", linewidth=1.1, zorder=4, label=label)
        dx, dy = offsets[idx % len(offsets)]
        ha = "right" if dx < 0 else "left"
        ax.annotate(
            f"{label}\n(Test={x:.4f}, gap={x - y:+.4f})",
            xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            ha=ha, fontsize=8, color="#222222", zorder=6,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7, shrinkA=0, shrinkB=5),
        )

    # Trajectory arrows along the stage order
    for i in range(len(points) - 1):
        _, x0, y0 = points[i]
        _, x1, y1 = points[i + 1]
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="->", color="#444444", lw=1.4, shrinkA=7, shrinkB=7),
            zorder=3,
        )

    stages = " → ".join(label.split(" (")[0] for label, _, _ in points)
    ax.set_xlim(-pad, lim)
    ax.set_ylim(-pad, lim)
    ax.set_xlabel("Locked Test Binary Cross-Entropy (Log-Loss)  [← closer to ideal]", fontsize=9.5)
    ax.set_ylabel("Training Binary Cross-Entropy (Log-Loss)  [↓ closer to ideal]", fontsize=9.5)
    ax.set_title(f"Part B — Generalization Gap Progression\n({stages})", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.92)
    fig.tight_layout()
    out_path = out_dir / "final_generalization_gap_bce.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved generalization gap plot -> {out_path}")


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, model_label: str, threshold: float, out_dir: Path
) -> None:
    """Print and plot the locked test-set confusion matrix (counts + row-normalized %) for the winning model."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

    print(f"\nCONFUSION MATRIX — {model_label} (locked test set, threshold={threshold:.4f}):")
    cm_df = pd.DataFrame(
        cm,
        index=["Actual: Legitimate (0)", "Actual: Phishing (1)"],
        columns=["Pred: Legitimate (0)", "Pred: Phishing (1)"],
    )
    print(cm_df.to_string())
    print(
        f"TN={tn:,} | FP={fp:,} (FPR={fp / (fp + tn):.4f}) | "
        f"FN={fn:,} (FNR={fn / (fn + tp):.4f}) | TP={tp:,} (Recall={tp / (fn + tp):.4f})"
    )

    if not keep_plot("confusion_matrix"):
        return

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Legitimate (0)", "Phishing (1)"]
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=classes, yticklabels=classes,
        xlabel="Predicted label", ylabel="True label",
        title=f"Confusion Matrix — {model_label}\n(locked test set, thr={threshold:.3f})",
    )
    cutoff = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]:,}\n({cm_pct[i, j]:.2f}%)",
                ha="center", va="center", fontsize=10.5, fontweight="bold",
                color="white" if cm[i, j] > cutoff else "#111111",
            )

    fig.tight_layout()
    out_path = out_dir / "confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix plot -> {out_path}")

# --------------------------------------------------------------------------- #
# Robustness, stress testing & error analysis
# --------------------------------------------------------------------------- #
def robustness(
    meta: dict,
    ensemble: EnsembleModel,
    X_train_full: pd.DataFrame,
    y_train: pd.Series,
    X_test_full: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[object, dict, pd.DataFrame]:
    print(f"\n{'=' * 70}\nROBUSTNESS, STRESS TESTS & ERROR ANALYSIS\n{'=' * 70}")
    feat_cols = meta["feature_names"]
    X_test = X_test_full[feat_cols]
    y_arr = np.asarray(y_test)
    ens_thresh = meta["ensemble_threshold"]
    robust_rows = []

    # 12a. Full vs URL-only deployable model.
    # URL-based + Brand-jacking features come from the URL string alone; Content-based features need the HTML.
    groups = {c: feature_group(c) for c in feat_cols}
    url_cols = [c for c in feat_cols if groups[c] in URL_SIDE_GROUPS]
    content_cols = [c for c in feat_cols if groups[c] == "Content-based"]
    other_cols = [c for c in feat_cols if c not in url_cols and c not in content_cols]
    print(
        f"Feature split: {len(url_cols)} URL-side (URL-based + Brand-jacking) | "
        f"{len(content_cols)} content-based (needs an HTML fetch)"
        + (f" | {len(other_cols)} unassigned, excluded from URL-only: {other_cols}" if other_cols else "")
    )

    full_proba = ensemble.predict_proba(X_test)[:, 1]
    robust_rows.append({"Condition": f"Full ensemble ({len(feat_cols)} features)",
                        **_eval_metrics(y_arr, full_proba, ens_thresh)})

    # Retrain best single model on URL-side features only for instant, fetch-free GUI deployment
    best_name = meta["best_single_model"]
    best_params = meta["best_single_params"]
    print(f"Training URL-only deployable model ({best_name}) on {len(url_cols)} lexical features ...")
    url_pipe = prob_pipeline(best_name, best_params)
    url_oof = cross_val_predict(url_pipe, X_train_full[url_cols], y_train, cv=make_cv(), method="predict_proba")[:, 1]
    url_thresh = tune_threshold(y_train, url_oof)
    url_model = prob_pipeline(best_name, best_params).fit(X_train_full[url_cols], y_train)

    url_proba = url_model.predict_proba(X_test_full[url_cols])[:, 1]
    url_m = _eval_metrics(y_arr, url_proba, url_thresh)
    robust_rows.append({"Condition": f"URL-only {best_name} ({len(url_cols)} features)", **url_m})

    url_meta = {
        "model_name": best_name,
        "feature_names": url_cols,
        "threshold": url_thresh,
        "test_metrics": {k: round(float(v), 4) for k, v in url_m.items()},
    }

    # 12b. HTML-fetch failure stress test: an unfetchable page behaves like an empty page (all content counts/flags = 0)
    rng = np.random.default_rng(RANDOM_SEED)
    if content_cols:
        for rate in (0.25, 0.50, 1.00):
            X_stress = X_test.copy()
            mask = rng.random(len(X_stress)) < rate
            X_stress.loc[mask, content_cols] = 0
            p_stress = ensemble.predict_proba(X_stress)[:, 1]
            robust_rows.append({"Condition": f"HTML fetch failure ({int(rate * 100)}% of pages -> empty content)",
                                **_eval_metrics(y_arr, p_stress, ens_thresh)})

    # 12c. Feature drift / adversarial noise stress test (jitter the non-binary URL-side count / length columns)
    drift_cols = [c for c in url_cols if X_train_full[c].nunique() > 2]
    for noise_std in (0.10, 0.25):
        X_noisy = X_test.copy().astype(float)
        for c in drift_cols:
            col_std = float(X_train_full[c].std())
            if col_std > 0:
                jitter = rng.normal(0.0, noise_std * col_std, size=len(X_noisy))
                X_noisy[c] = np.maximum(0.0, X_noisy[c] + jitter)
        p_noisy = ensemble.predict_proba(X_noisy)[:, 1]
        robust_rows.append({"Condition": f"URL drift noise (sigma={noise_std:.2f} std)",
                            **_eval_metrics(y_arr, p_noisy, ens_thresh)})

    robust_df = pd.DataFrame(robust_rows)
    print("\nROBUSTNESS & STRESS TEST SUMMARY (locked test set):")
    print(robust_df.round(4).to_string(index=False))

    # 12d. Subgroup slices on test set
    ens_pred = (full_proba >= ens_thresh).astype(int)
    slice_rows = []
    for label, make_mask in SLICES.items():
        try:
            mask = make_mask(X_test_full)
        except KeyError:
            continue
        if mask.sum() < 50 or y_test[mask].nunique() < 2:
            continue
        tn, fp, fn, tp = confusion_matrix(y_arr[mask], ens_pred[mask], labels=[0, 1]).ravel()
        slice_rows.append({
            "Slice": label,
            "n": int(mask.sum()),
            "Phish_pct": round(float(y_arr[mask].mean()), 3),
            "F1": round(float(f1_score(y_arr[mask], ens_pred[mask], zero_division=0)), 4),
            "FPR": round(float(fp / (fp + tn)) if (fp + tn) else float("nan"), 4),
            "FNR": round(float(fn / (fn + tp)) if (fn + tp) else float("nan"), 4),
        })
    if slice_rows:
        print("\nSUBGROUP SLICE PERFORMANCE (winning ensemble on test set):")
        print(pd.DataFrame(slice_rows).to_string(index=False))

    # 12e. Misclassification profile on test set
    misclassification_profile("Winning Ensemble (Test)", y_test, ens_pred, X_test, OUT_DIR)
    return url_model, url_meta, robust_df


# --------------------------------------------------------------------------- #
# Step 13: Interpretability (Grouped Permutation Importance + SHAP)
# --------------------------------------------------------------------------- #
def grouped_permutation_importance(
    ensemble: EnsembleModel, X_test: pd.DataFrame, y_test: pd.Series, n_repeats: int = 5
) -> None:
    """Shuffle each entire feature group (URL-based, Brand-jacking, Content-based) together to measure the F1 drop without collinearity bias."""
    y_arr = np.asarray(y_test)
    base_f1 = f1_score(y_arr, ensemble.predict(X_test))
    groups: dict[str, list[str]] = {}
    for col in X_test.columns:
        groups.setdefault(feature_group(col), []).append(col)

    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for grp, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            X_perm = X_test.copy()
            perm_idx = rng.permutation(len(X_test))
            X_perm[cols] = X_test[cols].to_numpy()[perm_idx]
            drops.append(base_f1 - f1_score(y_arr, ensemble.predict(X_perm)))
        rows.append({
            "Group": grp,
            "n_features": len(cols),
            "F1_drop_mean": float(np.mean(drops)),
            "F1_drop_std": float(np.std(drops, ddof=1)),
        })

    df = pd.DataFrame(rows).sort_values("F1_drop_mean", ascending=False).reset_index(drop=True)
    print("\nGROUPED PERMUTATION IMPORTANCE (test set F1 drop):")
    print(df.round(4).to_string(index=False))

    if not keep_plot("grouped_permutation_importance"):
        return
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    order = df.iloc[::-1]
    ax.barh(order["Group"], order["F1_drop_mean"], xerr=order["F1_drop_std"], color="#4c78a8", alpha=0.85)
    ax.set(title="Grouped permutation importance (F1 drop on test set)", xlabel="Mean F1 drop when group is shuffled")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "grouped_permutation_importance.png", dpi=150)
    plt.close(fig)
    print(f"Saved grouped importance plot -> {OUT_DIR / 'grouped_permutation_importance.png'}")


def _extract_tree_pipeline(ensemble: EnsembleModel, tuned_model):
    """Find the fitted tree pipeline (LightGBM or CatBoost) inside the ensemble for fast TreeExplainer."""
    for name, model in zip(ensemble.base_names, ensemble.base_models):
        if name in {"LightGBM", "CatBoost"}:
            return name, model
    return "Tuned Model", tuned_model


def shap_analysis(ensemble: EnsembleModel, tuned_model, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    try:
        import shap
    except ImportError:
        print("[skip] shap not installed (`pip install shap`) -- skipping SHAP plots.")
        return

    name, pipe = _extract_tree_pipeline(ensemble, tuned_model)
    if not hasattr(pipe, "steps"):
        print(f"[skip] {name} is not a standard pipeline -- skipping TreeExplainer.")
        return

    estimator = pipe.steps[-1][1]
    sample_n = min(N_SHAP_SAMPLES, len(X_test))
    X_sub = X_test.iloc[:sample_n]
    y_sub = np.asarray(y_test.iloc[:sample_n])

    X_trans = pipe[:-1].transform(X_sub) if len(pipe.steps) > 1 else X_sub.to_numpy()
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    if X_trans.shape[1] == X_sub.shape[1]:
        feat_names = list(X_sub.columns)
    elif hasattr(pipe[:-1], "get_feature_names_out"):
        feat_names = list(pipe[:-1].get_feature_names_out(X_sub.columns))
    else:
        feat_names = [f"f{i}" for i in range(X_trans.shape[1])]
    X_disp = pd.DataFrame(X_trans, columns=feat_names)

    try:
        explainer = shap.TreeExplainer(estimator)
        sv = explainer(X_disp)
    except Exception as exc:
        print(f"[skip] SHAP TreeExplainer failed on {name}: {exc}")
        return

    sv_pos = sv[:, :, 1] if sv.values.ndim == 3 else sv

    # Global importance: always logged; the beeswarm image is saved only if kept
    mean_abs = pd.Series(np.abs(sv_pos.values).mean(axis=0), index=X_disp.columns).nlargest(15)
    print(f"\nSHAP GLOBAL IMPORTANCE ({name}, n={sample_n}): mean |SHAP value|, top 15")
    print(mean_abs.round(4).to_string())
    if keep_plot("shap_summary"):
        plt.figure(figsize=(8.5, 5.5))
        shap.plots.beeswarm(sv_pos, max_display=15, show=False)
        plt.title(f"SHAP global feature impact ({name}, n={sample_n})")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved SHAP summary -> {OUT_DIR / 'shap_summary.png'}")

    # Local waterfall plots: 1 correctly caught phishing (TP) + 1 error (FP or FN)
    preds = pipe.predict(X_sub)
    tp_idx = np.where((preds == 1) & (y_sub == 1))[0]
    err_idx = np.where(preds != y_sub)[0]

    for tag, idxs in [("tp_phishing", tp_idx), ("misclassified", err_idx)]:
        if len(idxs) == 0:
            continue
        i = int(idxs[0])
        contrib = sv_pos.values[i]
        print(f"\nSHAP LOCAL EXPLANATION: {tag} (true={y_sub[i]}, pred={preds[i]}); top 8 contributions (log-odds)")
        for j in np.argsort(-np.abs(contrib))[:8]:
            print(f"  {X_disp.columns[j]:<32s} value={X_disp.iloc[i, j]:>10.4g}  SHAP={contrib[j]:+.3f}")
        if keep_plot(f"shap_waterfall_{tag}"):
            plt.figure(figsize=(8.5, 4.8))
            shap.plots.waterfall(sv_pos[i], max_display=12, show=False)
            plt.title(f"SHAP local explanation: {tag} (true={y_sub[i]}, pred={preds[i]})")
            plt.tight_layout()
            plt.savefig(OUT_DIR / f"shap_waterfall_{tag}.png", dpi=150, bbox_inches="tight")
            plt.close()
            print(f"Saved SHAP waterfall -> {OUT_DIR / f'shap_waterfall_{tag}.png'}")


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def fit_part_a_raw(name: str, X_train_full: pd.DataFrame, y_train: pd.Series):
    """Part A baseline of a model: raw features, library defaults. Same builder the bias-variance curves use."""
    try:
        est = _build_raw_baseline_estimator(name, inner_jobs=CPU_JOBS)
        print(f"Fitting Part A raw baseline ({name}) on {X_train_full.shape[1]} raw features ...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return est.fit(X_train_full, y_train)
    except Exception as exc:
        print(f"[warn] Part A raw baseline for {name} skipped: {type(exc).__name__}: {exc}")
        return None


def all_models_comparison(
    quick: bool, feat_cols: list[str], X_train_full: pd.DataFrame, y_train: pd.Series,
    X_test_full: pd.DataFrame, y_test: pd.Series, ens_label: str, ens_proba: np.ndarray, ens_thr: float,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Raw Part A vs Part B default vs Tuned for EVERY tuned model on the locked test set (+ the ensemble).

    Nothing here changes which model was selected (that was decided on train CV); it only checks that the
    tuning / pipeline gains and the ensemble's advantage hold across models, not just for one.
    Differences use threshold-free metrics because raw/default are read at 0.5 and tuned at its tuned threshold.
    """
    res_path = stage_dir("tuning_dir", quick) / "tuning_results.csv"
    if not res_path.exists():
        print(f"[warn] {res_path} not found -- skipping all-model comparison.")
        return None, None
    tune = pd.read_csv(res_path)
    y_arr = np.asarray(y_test)
    probas, thresholds, rows, pairs = {}, {}, [], []

    for _, r in tune.iterrows():
        name = r["Model"]
        params = params_from_text(r["Best_params"])
        thr_t = 0.5 if pd.isna(r["Threshold"]) else float(r["Threshold"])
        print(f"\n[all-models] {name}: fitting raw / default / tuned on the train split ...")
        try:
            raw = fit_part_a_raw(name, X_train_full, y_train)
            default = prob_pipeline(name, None).fit(X_train_full[feat_cols], y_train)
            tuned_m = prob_pipeline(name, params).fit(X_train_full[feat_cols], y_train)
        except Exception as exc:
            print(f"[warn] {name} skipped in the all-model comparison: {type(exc).__name__}: {exc}")
            continue
        stages = {"default": (default, feat_cols, 0.5), "tuned": (tuned_m, feat_cols, thr_t)}
        if raw is not None:
            stages = {"raw": (raw, list(X_train_full.columns), 0.5), **stages}
        labels = {st: f"{name} | {st}" for st in stages}
        for st, (model, cols, thr) in stages.items():
            p = model.predict_proba(X_test_full[cols])[:, 1]
            probas[labels[st]], thresholds[labels[st]] = p, thr
            rows.append({"Model": name, "Stage": st, "Threshold": thr,
                         **{k: round(v, 4) for k, v in _core_metrics(y_arr, p, thr).items()}})
        pairs.append((labels["tuned"], labels["default"]))
        if "raw" in labels:
            pairs.append((labels["default"], labels["raw"]))

    if not rows:
        return None, None
    probas[ens_label], thresholds[ens_label] = ens_proba, ens_thr
    rows.append({"Model": "Ensemble", "Stage": "ensemble", "Threshold": ens_thr,
                 **{k: round(v, 4) for k, v in _core_metrics(y_arr, ens_proba, ens_thr).items()}})
    table = pd.DataFrame(rows)
    deltas = paired_bootstrap(y_arr, probas, thresholds, pairs, metrics=THRESHOLD_FREE)
    print("\nALL-MODEL COMPARISON ON THE LOCKED TEST SET (raw = Part A, default = Part B pipeline, tuned = Optuna):")
    print(table.to_string(index=False))
    print("\nPAIRED DELTAS PER MODEL (tuned vs default, default vs raw; threshold-free metrics):")
    print(deltas.to_string(index=False))
    plot_all_models(table, OUT_DIR)
    return table, deltas


def plot_all_models(table: pd.DataFrame, out_dir: Path) -> None:
    """Dumbbell per model: raw Part A -> Part B default -> tuned, with the ensemble as a reference line."""
    if not keep_plot("all_models_test_comparison"):
        return
    ens = table[table["Stage"] == "ensemble"].iloc[0]
    body = table[table["Stage"] != "ensemble"]
    order = (body[body["Stage"] == "tuned"].sort_values("LogLoss", ascending=False)["Model"]).tolist()
    y = np.arange(len(order))
    style = {"raw": ("#4c78a8", "o", -0.24, "Part A raw"), "default": ("#f58518", "s", 0.0, "Part B default"),
             "tuned": ("#e45756", "D", 0.24, "Part B tuned")}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.75 * len(order) + 2.4), sharey=True)
    for ax, metric, xlabel in ((axes[0], "LogLoss", "Test log-loss (lower is better)"),
                               (axes[1], "PR_AUC", "Test PR-AUC (higher is better)")):
        for yi, name in enumerate(order):
            vals = []
            for st, (color, marker, off, _) in style.items():
                sub = body[(body["Model"] == name) & (body["Stage"] == st)]
                if sub.empty:
                    continue
                v = float(sub[metric].iloc[0])
                vals.append((off, v))
                ax.scatter([v], [yi + off], s=60, color=color, marker=marker, zorder=3)
            if len(vals) > 1:
                ax.plot([v for _, v in vals], [yi + o for o, _ in vals], color="#9a9a9a", lw=1.1, zorder=1)
        ax.axvline(float(ens[metric]), color="#2ca02c", ls="--", lw=1.4, zorder=2)
        ax.set_yticks(y)
        ax.set_yticklabels(order)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(axis="x", alpha=0.3)
    handles = [plt.Line2D([], [], color=c, marker=m, ls="", label=l) for c, m, _, l in style.values()]
    handles.append(plt.Line2D([], [], color="#2ca02c", ls="--", label="Ensemble"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Locked test set — every model: raw Part A → Part B default → tuned (ensemble as reference)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    out_path = out_dir / "all_models_test_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved all-model comparison plot -> {out_path}")


# --------------------------------------------------------------------------- #
# Apples-to-apples: every stage on the SAME feature set (full vs URL-only)
# --------------------------------------------------------------------------- #
STAGE_ORDER = ["Part A raw", "Default", "Tuned", "Ensemble"]


def refit_ensemble_on(cols: list[str], meta: dict, tune_df: pd.DataFrame,
                      X_train_full: pd.DataFrame, y_train: pd.Series) -> EnsembleModel:
    """Rebuild the WINNING ensemble recipe of b_ensemble.py (same method, same base models, same tuned
    hyper-parameters) on a different column set. Train split only; the threshold comes from train OOF scores,
    exactly as in b_ensemble.py."""
    method, names = meta["ensemble_method"], list(meta["ensemble_models"])
    params = {r["Model"]: params_from_text(r["Best_params"]) for _, r in tune_df.iterrows()}
    X, y = X_train_full[cols], np.asarray(y_train)
    splits = list(make_cv().split(X, y))
    print(f"  refitting {method} ensemble of {names} on {len(cols)} features (train OOF + final fit) ...")
    P = np.column_stack([
        cross_val_predict(prob_pipeline(n, params.get(n)), X, y_train, cv=make_cv(), method="predict_proba")[:, 1]
        for n in names
    ])
    weights = meta_model = None
    if method == "hard":
        oof = (P >= 0.5).mean(axis=1)
    elif method == "soft":
        oof = P.mean(axis=1)
    elif method == "weighted":
        weights = fit_blend_weights(P, y)
        oof = np.zeros(len(y))
        for tr, te in splits:
            oof[te] = P[te] @ fit_blend_weights(P[tr], y[tr])
    elif method == "stacking":
        meta_model = make_meta_learner().fit(_to_logit(P), y)
        oof = cross_val_predict(make_meta_learner(), _to_logit(P), y, cv=make_cv(), method="predict_proba")[:, 1]
    else:
        raise ValueError(f"Unknown ensemble method: {method}")
    thr = 0.5 if method == "hard" else float(tune_threshold(y_train, oof))
    bases = [prob_pipeline(n, params.get(n)).fit(X, y_train) for n in names]

    if weights is not None:
        print("  URL-only blend weights:", {n: round(float(w), 4) for n, w in zip(names, weights)})
    if meta_model is not None:
        print("  URL-only stacking coefs:", {n: round(float(c), 4) for n, c in zip(names, meta_model.coef_[0])})

    return EnsembleModel(method, names, bases, list(cols), thr, weights, meta_model)


def plot_feature_set_comparison(table: pd.DataFrame, out_dir: Path) -> None:
    sets = list(dict.fromkeys(table["Feature_set"]))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, metric, title in ((axes[0], "PR_AUC", "PR-AUC (higher is better)"),
                              (axes[1], "LogLoss", "Log-loss (lower is better)")):
        width = 0.8 / len(sets)
        for i, sname in enumerate(sets):
            sub = table[table["Feature_set"] == sname].set_index("Stage").reindex(STAGE_ORDER)
            ax.bar(np.arange(len(STAGE_ORDER)) + i * width, sub[metric], width, label=sname)
        ax.set_xticks(np.arange(len(STAGE_ORDER)) + width * (len(sets) - 1) / 2, STAGE_ORDER, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        lo, hi = float(table[metric].min()), float(table[metric].max())
        ax.set_ylim(max(0.0, lo - 0.35 * (hi - lo + 1e-9)), hi + 0.15 * (hi - lo + 1e-9))
    axes[0].legend(fontsize=8)
    fig.suptitle("Same split, same metrics: Part A raw -> default -> tuned -> ensemble, per feature set", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_set_comparison.png", dpi=150)
    plt.close(fig)


def feature_set_comparison(
    quick: bool, meta: dict, baseline, tuned, ensemble: EnsembleModel, url_model, url_meta: dict,
    X_train_full: pd.DataFrame, y_train: pd.Series, X_test_full: pd.DataFrame, y_test: pd.Series,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, EnsembleModel | None]:
    """Part A raw vs default vs tuned vs winning ensemble, on the FULL final feature set and on the URL-only subset.

    Within a feature set only the model changes (same columns, same train rows, same locked test rows, same
    paired-bootstrap resamples). Across feature sets only the columns change. Differences use threshold-free
    metrics because raw/default are read at 0.5 and tuned/ensemble at their own train-OOF thresholds.
    Reused as-is for the full set: the bundle's baseline / tuned / ensemble. Refitted for both sets: Part A raw.
    Refitted for URL-only: default, ensemble (the tuned URL-only model comes from robustness()).
    """
    print(f"\n{'=' * 70}\nAPPLES-TO-APPLES: FULL vs URL-ONLY FEATURE SET\n{'=' * 70}")
    res_path = stage_dir("tuning_dir", quick) / "tuning_results.csv"
    if not res_path.exists():
        print(f"[warn] {res_path} not found -- skipping the feature-set comparison.")
        return None, None, None
    tune_df = pd.read_csv(res_path)
    best = meta["best_single_model"]
    full_cols, url_cols = list(meta["feature_names"]), list(url_meta["feature_names"])
    full_name, url_name = f"Full {len(full_cols)}", f"URL-only {len(url_cols)}"
    y_arr = np.asarray(y_test)

    print(f"Fitting Part A raw ({best}) and Part B default on the URL-only columns ...")
    url_default = prob_pipeline(best, None).fit(X_train_full[url_cols], y_train)
    url_ens = refit_ensemble_on(url_cols, meta, tune_df, X_train_full, y_train)

    specs = {  # (feature set, stage) -> (model or None for raw, threshold, columns)
        (full_name, "Part A raw"): (None, 0.5, full_cols),
        (full_name, "Default"): (baseline, 0.5, full_cols),
        (full_name, "Tuned"): (tuned, meta["best_single_threshold"], full_cols),
        (full_name, "Ensemble"): (ensemble, meta["ensemble_threshold"], full_cols),
        (url_name, "Part A raw"): (None, 0.5, url_cols),
        (url_name, "Default"): (url_default, 0.5, url_cols),
        (url_name, "Tuned"): (url_model, url_meta["threshold"], url_cols),
        (url_name, "Ensemble"): (url_ens, url_ens.threshold, url_cols),
    }
    probas, thresholds, rows = {}, {}, []
    for (sname, stage), (model, thr, cols) in specs.items():
        if model is None:
            model = fit_part_a_raw(best, X_train_full[cols], y_train)
            if model is None:
                continue
        label = f"{stage} [{sname}]"
        p = model.predict_proba(X_test_full[cols])[:, 1]
        probas[label], thresholds[label] = p, float(thr)
        m = _eval_metrics(y_arr, p, float(thr))
        rows.append({"Feature_set": sname, "Stage": stage, "Features": len(cols), "Threshold": round(float(thr), 4),
                     "Brier": round(float(brier_score_loss(y_arr, p)), 5), **{k: round(float(v), 4) for k, v in m.items()}})
    table = pd.DataFrame(rows)

    pairs = []
    for sname in (full_name, url_name):
        for ch, ref in (("Default", "Part A raw"), ("Tuned", "Default"), ("Ensemble", "Tuned"),
                        ("Ensemble", "Default"), ("Ensemble", "Part A raw")):
            a, b = f"{ch} [{sname}]", f"{ref} [{sname}]"
            if a in probas and b in probas:
                pairs.append((a, b))
    for stage in ("Ensemble", "Tuned"):        # cost of dropping the page-content features
        a, b = f"{stage} [{url_name}]", f"{stage} [{full_name}]"
        if a in probas and b in probas:
            pairs.append((a, b))
    paired = paired_bootstrap(y_arr, probas, thresholds, pairs, metrics=THRESHOLD_FREE)

    print("\nLOCKED TEST SET, SAME ROWS FOR EVERY MODEL:")
    print(table.to_string(index=False))
    print("\nPAIRED BOOTSTRAP (challenger - reference; LogLoss: negative = challenger better):")
    print(paired.to_string(index=False))

    print("\nIS THE ENSEMBLE BETTER THAN THE TUNED SINGLE MODEL? (threshold-free metrics, 95% paired CI)")
    for sname in (full_name, url_name):
        sub = paired[paired["Comparison"] == f"Ensemble [{sname}] vs Tuned [{sname}]"]
        for _, r in sub.iterrows():
            better_dir = r["Delta_mean"] > 0 if HIGHER_IS_BETTER[r["Metric"]] else r["Delta_mean"] < 0
            verdict = ("not distinguishable from the tuned single model" if not r["CI_excludes_0"]
                       else ("significantly BETTER" if better_dir else "significantly WORSE"))
            print(f"  {sname:<14} {r['Metric']:<16} delta={r['Delta_mean']:+.5f} "
                  f"[{r['CI_low']:+.5f}, {r['CI_high']:+.5f}] -> {verdict}")
    if keep_plot("feature_set_comparison"):
        plot_feature_set_comparison(table, OUT_DIR)
        print(f"Saved feature-set comparison plot -> {OUT_DIR / 'feature_set_comparison.png'}")
    return table, paired, url_ens


def run_eval(quick: bool = False, all_models: bool = False, feature_sets: bool = True) -> None:
    set_paths(quick)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle, meta, baseline, tuned, ensemble = load_artifacts()
    feat_cols = meta["feature_names"]
    best = meta["best_single_model"]

    df = load_dataset()
    X_train_full, _X_val_full, X_test_full, y_train, _y_val, y_test = train_val_test(df, seed=RANDOM_SEED)
    X_test = X_test_full[feat_cols]

    # Save a lightweight 100-row stratified test sample for the Streamlit GUI (Tab 2)
    sample_idx = (
        pd.concat([
            y_test[y_test == 0].head(50),
            y_test[y_test == 1].head(50),
        ]).index
    )
    sample_df = X_test_full.loc[sample_idx, feat_cols].copy()
    sample_df[DEFAULT_LABEL] = y_test.loc[sample_idx].to_numpy()

    # Stage order = progression: Raw Part A -> Baseline (Part B default) -> Tuned -> Ensemble
    base_label, tuned_label = f"Baseline ({best})", f"Tuned ({best})"
    ens_label = f"Ensemble ({meta['ensemble_method']})"
    models: dict[str, dict] = {}
    raw_label = None
    if INCLUDE_PART_A_RAW:
        raw_model = fit_part_a_raw(best, X_train_full, y_train)
        if raw_model is not None:
            raw_label = f"Raw Part A ({best})"
            models[raw_label] = {"model": raw_model, "thresh": 0.5, "cols": list(X_train_full.columns)}
    models[base_label] = {"model": baseline, "thresh": 0.5, "cols": feat_cols}
    models[tuned_label] = {"model": tuned, "thresh": meta["best_single_threshold"], "cols": feat_cols}
    models[ens_label] = {"model": ensemble, "thresh": meta["ensemble_threshold"], "cols": feat_cols}

    # (challenger, reference): tuned-vs-baseline isolates tuning; ensemble-vs-tuned isolates ensembling
    pairs = [(tuned_label, base_label), (ens_label, tuned_label), (ens_label, base_label)]
    if raw_label:
        pairs.append((base_label, raw_label))

    test_df, mc_df, paired_df, test_out = test_evaluation(models, X_test_full, y_test, pairs)
    plot_confusion_matrix(
        np.asarray(y_test), test_out["preds"][ens_label], ens_label, meta["ensemble_threshold"], OUT_DIR
    )
    plot_final_generalization_gap(models, X_train_full, y_train, test_out["probas"], y_test, OUT_DIR)
    url_model, url_meta, robust_df = robustness(meta, ensemble, X_train_full, y_train, X_test_full, y_test)

    # Ensemble vs EACH of its base models (threshold-free): is the gain real against every member, not only the best one?
    member_p = ensemble.individual_probas(X_test)
    mem_probas = {ens_label: test_out["probas"][ens_label], **{f"Member: {n}": p for n, p in member_p.items()}}
    members_df = paired_bootstrap(
        np.asarray(y_test), mem_probas, {k: 0.5 for k in mem_probas},
        [(ens_label, k) for k in mem_probas if k != ens_label], metrics=THRESHOLD_FREE,
    )
    print("\nENSEMBLE vs EACH BASE MODEL (paired bootstrap, threshold-free metrics):")
    print(members_df.to_string(index=False))
    extra_sheets = {"Ensemble_vs_Members": members_df}

    url_ens = None
    if feature_sets:
        fs_table, fs_paired, url_ens = feature_set_comparison(
            quick, meta, baseline, tuned, ensemble, url_model, url_meta,
            X_train_full, y_train, X_test_full, y_test,
        )
        if fs_table is not None:
            extra_sheets["FeatureSet_Comparison"] = fs_table
            extra_sheets["FeatureSet_Paired"] = fs_paired

    if all_models:
        all_df, all_deltas = all_models_comparison(
            quick, feat_cols, X_train_full, y_train, X_test_full, y_test,
            ens_label, test_out["probas"][ens_label], meta["ensemble_threshold"],
        )
        if all_df is not None:
            extra_sheets["All_Models_Test"] = all_df
            extra_sheets["All_Models_Deltas"] = all_deltas

    export_final_workbook(test_df, mc_df, paired_df, robust_df, OUT_DIR, extra_sheets)

    meta["url_only_meta"] = url_meta
    # The GUI reads these rows: keep the three Part B models only (the raw Part A row stays in the workbook).
    gui_rows = test_df[~test_df["Model"].str.startswith("Raw Part A")]
    meta["test_metrics"] = gui_rows[["Model", "PR_AUC", "LogLoss", "F1", "FPR", "MCC", "Brier"]].to_dict(orient="records")
    bundle["meta"] = meta
    bundle["url_only_model"] = url_model
    bundle["url_only_meta"] = url_meta
    bundle["test_sample"] = sample_df
    if url_ens is not None:   # app.py scores typed URLs with this URL-only ensemble (it is a required key of the bundle)
        bundle["url_only_ensemble"] = url_ens
        meta["url_only_ensemble_meta"] = {"method": url_ens.method, "models": url_ens.base_names,
                                          "threshold": float(url_ens.threshold), "feature_names": url_meta["feature_names"]}

    joblib.dump(bundle, ARTIFACT_DIR / "models.joblib")
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Updated single bundle -> {(ARTIFACT_DIR / 'models.joblib').resolve()}")
    print(f"Updated metadata      -> {(ARTIFACT_DIR / 'metadata.json').resolve()}")

    print(f"\n{'=' * 70}\nINTERPRETABILITY\n{'=' * 70}")
    grouped_permutation_importance(ensemble, X_test, y_test)
    shap_analysis(ensemble, tuned, X_test, y_test)

    print(f"\nSaved to {OUT_DIR.resolve()}: final_results.xlsx (sheets {list(KEEP_SHEETS)}) and plots {list(KEEP_PLOTS)}; "
          "every other table and diagnostic is in the run log (logs/).")


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Locked test evaluation, robustness and interpretability.")
    p.add_argument("--quick", action="store_true", help="read/write the *_quick folders")
    p.add_argument("--all-models", action="store_true",
                   help="also compare raw / default / tuned for every tuned model on the test set (24 extra fits)")
    p.add_argument("--no-feature-sets", action="store_true",
                   help="skip the full-vs-URL-only apples-to-apples comparison (it refits the ensemble on URL-only columns)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_paths(args.quick)            # run_eval() calls it again (idempotent) so it also works when imported
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with run_log(OUT_DIR / "logs", "evaluation_run"):
        print(f"Artifacts: {ARTIFACT_DIR} | outputs: {OUT_DIR} | part A raw row: {INCLUDE_PART_A_RAW} | all models: {args.all_models} | quick: {args.quick}")
        try:
            run_eval(quick=args.quick, all_models=args.all_models, feature_sets=not args.no_feature_sets)
        except SystemExit as exc:    # e.g. missing models.joblib: keep the reason in the log
            print(f"\n[error] {exc}")
            raise
        except Exception as exc:
            print(f"\n[error] evaluation failed: {type(exc).__name__}: {exc}")
            raise
        print(f"\nDone. Outputs in {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()