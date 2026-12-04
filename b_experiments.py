"""
b_experiments.py - Part B feature & preprocessing experiments on CompPhish (70 features).

Every step is a CV experiment on the TRAINING split only (validation/test are never touched).
All (model, setting, seed, fold) combinations are independent jobs run in parallel by joblib;
the same seeds and folds are used for every setting, so settings are compared PAIRED.

    python b_experiments.py scaling        # which scaler / skew transform helps which model?
    python b_experiments.py collinearity   # all vs one-per-cluster vs + F7/F8 (leakage audit)
                                           #   -> saves features_cluster.txt
    python b_experiments.py groups         # URL-only / URL+Brand / Content-only / Combined
    python b_experiments.py grouped        # random CV vs domain-grouped CV (shortcut check)
    python b_experiments.py reduction      # in-fold 3-ranker reduction + 1-SE majority vote
                                           #   -> saves features_final.txt
    python b_experiments.py all

Common flags: --single-seed  --jobs N  --folds N  --models NAME [NAME ...]  --no-plots
Outputs per step (reports/experiments/<step>/): ONE results table (csv), figures (png) and
a run log with every other table/diagnostic.

Significance: each setting is compared with a reference setting using the Nadeau-Bengio
corrected resampled t-test on the paired fold scores (plain t-tests are over-confident
because CV training sets overlap).
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer, QuantileTransformer, RobustScaler, StandardScaler,
)
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from load import CFG, RANDOM_SEED, stage_dir ,load_dataset, get_jobs, get_seeds, RUN, train_val_test
from runlog import run_log

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

warnings.filterwarnings("ignore", category=ConvergenceWarning)

FEATURES_FINAL = Path(CFG["paths"]["features_final"])
FEATURES_CLUSTER = FEATURES_FINAL.parent / "features_cluster.txt"
EXPERIMENTS_DIR = Path(CFG["paths"].get("experiments_dir", "./reports/experiments"))
CV_FOLDS = int(CFG["cv"]["confirm_folds"])
CPU_JOBS = max(1, (os.cpu_count() or 2) - 2)

# Scaler used by build() when no scaler is given (b_tuning / b_ensemble import build()).
SCALER_CHOICE = "log1p_standard"   # chosen from Step 1 (best for LR/MLP/k-NN); options: "standard" | "robust" | "quantile" | "log1p_standard" | "none"

# F7 / F8: dataset-level thresholds from the PHISHING mean length (label-derived). They are
# removed from X by load.py (config data.drop_cols); the `collinearity` step adds them back
# as an explicit "with F7/F8" arm so the effect of dropping them is measured, not assumed.
LEAKAGE_CANDIDATES = ["url_more_than_mean", "domain_more_than_mean"]

# CompPhish 3-category taxonomy (Goenka, Chawla, & Tiwari, 2026)
BRAND_FEATURES = [
    "brand_subdomain", "brand_substring_domain", "brand_typo_dom",
    "fake_tld", "brand_in_path_query",
]
URL_FEATURES = [
    "dots_path", "url_more_than_mean", "domain_more_than_mean", "gibberish",
    "domain_length", "url_length", "url_contains_ip", "presence_of_url_shortner",
    "special_characters_count", "no_of_at", "no_of_comma", "no_of_dollar",
    "no_of_semicolon", "no_of_space", "no_of_ampersand", "no_of_dots",
    "no_of_equal", "no_of_percent", "no_of_underscore", "no_of_hyphen",
    "no_of_questionmark", "no_of_colon", "no_of_slashes_inpath", "has_asterisk",
    "has_or", "has_embedded_url", "uses_https", "num_query_params",
    "numeric_proportion", "url_entropy", "hostname_digit_ratio",
    "has_redirections", "has_punycode", "count_www", "count_com",
    "url_has_high_risk_extension", "has_explicit_port", "total_words_url",
    "average_length_of_words", "longest_word_length", "shortest_word_length",
    "presence_of_free_hosting",
]
CONTENT_FEATURES = [
    "no_of_forms", "no_of_Images", "no_of_hyperlinks", "no_of_external_links",
    "no_of_internal_links", "no_of_null_links", "no_of_selfreference_links",
    "no_of_empty_links", "EmptyToExternalLinksRatio", "Risky_extensions_In_Html",
    "presence_of_shorten_url_html", "hidden_elements_html",
    "Script_loaded_from_ext_domain", "suspicious_inline_js",
    "is_footer_mismatch", "is_header_mismatch", "is_copyright_mismatch",
    "is_socials_mismatch", "is_favicon_mismatch", "has_missing_title",
    "title_mismatch_with_domain", "has_inline_event_handlers",
    "form_action_external",
]


# --------------------------------------------------------------------------- #
# Shared helpers (b_tuning.py / b_ensemble.py / b_evaluation.py import some of these)
# --------------------------------------------------------------------------- #
def get_train(drop_cols=None, with_urls: bool = False):
    """Load CompPhish and return ONLY the training split.

    drop_cols=None -> config data.drop_cols (F7/F8 removed); [] keeps every feature.
    with_urls=True additionally returns the training urls (needed for domain-grouped CV).
    """
    df = load_dataset()
    X_train, _, _, y_train, _, _ = train_val_test(df, seed=RANDOM_SEED, drop_cols=drop_cols)
    print(f"Training rows: {len(X_train):,} | features: {X_train.shape[1]}")
    if with_urls:
        return X_train, y_train, df.loc[X_train.index, "url"]
    return X_train, y_train


def false_positive_rate(y_true, y_pred):
    """FPR = legit sites wrongly flagged as phishing / all legit sites."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return fp / (fp + tn)


def log_plus_one(X):
    """log(1 + x) compresses heavy right-skewed URL/HTML counts safely."""
    return np.log1p(np.clip(X, 0, None))


def scaler_step(choice: str | None = None):
    """Return a fresh scaler/transform step (fitted inside each CV fold only)."""
    key = SCALER_CHOICE if choice is None else choice
    if key == "none":
        return "passthrough"
    if key == "standard":
        return StandardScaler()
    if key == "robust":
        return RobustScaler()
    if key == "quantile":
        return QuantileTransformer(output_distribution="normal", random_state=RANDOM_SEED)
    if key == "log1p_standard":
        return make_pipeline(FunctionTransformer(log_plus_one), StandardScaler())
    raise ValueError(f"Unknown scaler choice: {key}")


def build(model, scaler=None):
    """Chain: scaler -> model inside one Pipeline so statistics never leak across folds."""
    step = scaler_step() if scaler is None else (scaler_step(scaler) if isinstance(scaler, str) else scaler)
    return make_pipeline(step, model)


def make_cv():
    """Shared 5-fold stratified CV used across Part B."""
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)


def all_metrics(y_true, proba, threshold=0.5):
    """Five metrics from predicted probabilities at the given threshold."""
    pred = (proba >= threshold).astype(int)
    return {
        "F1": f1_score(y_true, pred),
        "FPR": false_positive_rate(y_true, pred),
        "MCC": matthews_corrcoef(y_true, pred),
        "ROC_AUC": roc_auc_score(y_true, proba),
        "PR_AUC": average_precision_score(y_true, proba),
    }


# --------------------------------------------------------------------------- #
# Models (library defaults; max_iter raised only so LR/MLP converge in every arm)
# --------------------------------------------------------------------------- #
DEFAULT_MODELS = ["Logistic Regression", "Linear SVM", "k-NN", "SVM", "CatBoost", "LightGBM", "MLP"]
SCALE_INVARIANT = {"CatBoost", "LightGBM"}   # unchanged by any monotone / affine scaling

def make_estimator(name: str, inner_jobs: int = 1):
    """Fresh, seeded estimator. inner_jobs=1 inside workers (joblib parallelises across jobs)."""
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    if name == "Linear SVM":
        return CalibratedClassifierCV(LinearSVC(random_state=RANDOM_SEED))
    if name == "k-NN":
        return KNeighborsClassifier(n_jobs=inner_jobs)
    if name == "SVM":
        return SVC(random_state=RANDOM_SEED)          # decision_function scores (no slow Platt CV)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_seed=RANDOM_SEED, verbose=0, thread_count=inner_jobs,
                                allow_writing_files=False)
    if name == "LightGBM":
        if not HAS_LGBM:
            raise ImportError("LightGBM not installed (`pip install lightgbm`).")
        return LGBMClassifier(random_state=RANDOM_SEED, verbosity=-1, n_jobs=inner_jobs)
    if name == "MLP":
        return MLPClassifier(max_iter=300, random_state=RANDOM_SEED)
    raise ValueError(f"Unknown model: {name}")


ALL_MODELS = ["Logistic Regression", "Linear SVM", "k-NN", "SVM", "CatBoost", "LightGBM", "MLP"]

def models(selected: list[str] | None = None) -> dict:
    """Fresh copies of the selected models (default: one representative per family)."""
    names = selected or DEFAULT_MODELS
    return {n: make_estimator(n) for n in names if n != "LightGBM" or HAS_LGBM}


def _scores(est, X):
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X)[:, 1]
    return est.decision_function(X)


# --------------------------------------------------------------------------- #
# Parallel CV engine
# --------------------------------------------------------------------------- #
def fold_job(model: str, setting: str, cols: list[str], scaler: str, seed: int, fold: int,
             tr, te, X: pd.DataFrame, y: pd.Series) -> dict:
    """Worker: fit one (model, setting) on one fold and score the held-out part."""
    with threadpool_limits(limits=1):
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        pipe = build(make_estimator(model), scaler=scaler)
        pipe.fit(X.iloc[tr][cols], y.iloc[tr])
        Xte, yte = X.iloc[te][cols], y.iloc[te]
        score = _scores(pipe, Xte)
        pred = pipe.predict(Xte)
        return {
            "model": model, "setting": setting, "seed": seed, "fold": fold,
            "F1": f1_score(yte, pred), "FPR": false_positive_rate(yte, pred),
            "MCC": matthews_corrcoef(yte, pred),
            "ROC_AUC": roc_auc_score(yte, score), "PR_AUC": average_precision_score(yte, score),
        }


def make_splits(X, y, seeds, folds, groups=None):
    """[(seed, fold, train_idx, test_idx)] - identical for every setting -> paired comparison."""
    out = []
    for seed in seeds:
        if groups is None:
            cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            it = cv.split(X, y)
        else:
            cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
            it = cv.split(X, y, groups)
        out += [(seed, f, tr, te) for f, (tr, te) in enumerate(it, start=1)]
    return out


def run_grid(cells, X, y, seeds, folds, n_jobs, groups=None, desc="CV jobs") -> pd.DataFrame:
    """cells = [(model, setting, columns, scaler_key)] -> long DataFrame of fold scores."""
    splits = make_splits(X, y, seeds, folds, groups)
    jobs = [(m, s, c, sc, seed, f, tr, te) for (m, s, c, sc) in cells for (seed, f, tr, te) in splits]
    slow = {"SVM": 0, "MLP": 1, "CatBoost": 2, "k-NN": 3}
    jobs.sort(key=lambda j: slow.get(j[0], 9))
    print(f"Dispatching {len(jobs)} jobs ({len(cells)} cells x {len(seeds)} seed(s) x {folds} folds) "
          f"on {n_jobs} worker(s)...")
    gen = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
        delayed(fold_job)(m, s, c, sc, seed, f, tr, te, X, y) for m, s, c, sc, seed, f, tr, te in jobs
    )
    rows = list(tqdm(gen, total=len(jobs), desc=desc) if HAS_TQDM else gen)
    return pd.DataFrame(rows).sort_values(["model", "setting", "seed", "fold"]).reset_index(drop=True)


def corrected_paired_ttest(diff: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau-Bengio corrected resampled t-test on paired fold differences.

    Variance is inflated by (1/n + n_test/n_train) because the CV training sets overlap.
    Returns (mean_diff, two-sided p-value).
    """
    n = len(diff)
    if n < 2 or np.allclose(diff.std(ddof=1), 0):
        return float(diff.mean()), float("nan")
    var = (1.0 / n + n_test / n_train) * diff.var(ddof=1)
    t = diff.mean() / np.sqrt(var)
    return float(diff.mean()), float(2 * stats.t.sf(abs(t), df=n - 1))


METRICS = ["PR_AUC", "F1", "FPR", "MCC", "ROC_AUC"]


def summarise(scores: pd.DataFrame, reference: str | None, n_train: int, n_test: int,
              paired: bool = True) -> pd.DataFrame:
    """One row per (model, setting): mean ± std of every metric, plus delta-PR_AUC vs reference."""
    rows = []
    for (model, setting), part in scores.groupby(["model", "setting"], sort=False):
        row = {"Model": model, "Setting": setting}
        for m in METRICS:
            row[m] = f"{part[m].mean():.4f} ± {part[m].std(ddof=1):.4f}"
        row["_pr"] = part["PR_AUC"].mean()
        if reference is not None:
            ref = scores[(scores["model"] == model) & (scores["setting"] == reference)]
            if setting == reference:
                row["dPR_AUC_vs_ref"], row["p_value"] = "ref", ""
            elif paired and len(ref) == len(part):
                key = ["seed", "fold"]
                a = part.sort_values(key)["PR_AUC"].to_numpy()
                b = ref.sort_values(key)["PR_AUC"].to_numpy()
                d, p = corrected_paired_ttest(a - b, n_train, n_test)
                row["dPR_AUC_vs_ref"], row["p_value"] = f"{d:+.4f}", f"{p:.3f}"
            else:
                row["dPR_AUC_vs_ref"] = f"{part['PR_AUC'].mean() - ref['PR_AUC'].mean():+.4f}"
                row["p_value"] = "n/a (different splits)"
        rows.append(row)
    return pd.DataFrame(rows)


def plot_pr_auc(scores: pd.DataFrame, title: str, path: Path) -> None:
    """Grouped bars: mean PR-AUC per setting for each model (error bar = std over folds x seeds)."""
    g = scores.groupby(["model", "setting"], sort=False)["PR_AUC"].agg(["mean", "std"]).reset_index()
    model_names = list(dict.fromkeys(g["model"]))
    settings = list(dict.fromkeys(g["setting"]))
    width = 0.8 / len(settings)
    fig, ax = plt.subplots(figsize=(max(8, 1.9 * len(model_names)), 5))
    for i, s in enumerate(settings):
        sub = g[g["setting"] == s].set_index("model").reindex(model_names)
        ax.bar(np.arange(len(model_names)) + i * width, sub["mean"], width * 0.95,
               yerr=sub["std"], capsize=2, label=s)
    ax.set_xticks(np.arange(len(model_names)) + width * (len(settings) - 1) / 2, model_names)
    lo = g["mean"].min() - 3 * max(g["std"].max(), 0.002)
    ax.set_ylim(max(0.0, lo), 1.0)
    ax.set_ylabel("PR-AUC (mean ± std over folds x seeds)")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def finish(step: str, out_dir: Path, scores: pd.DataFrame, reference: str | None, n_train: int,
           n_test: int, title: str, plots: bool, paired: bool = True) -> None:
    """Save the ONE results table (+ figure); the per-fold detail goes to the log."""
    table = summarise(scores, reference, n_train, n_test, paired).drop(columns="_pr")
    table.to_csv(out_dir / f"{step}_results.csv", index=False)
    print(f"\n{'=' * 70}\n{title.upper()}\n{'=' * 70}")
    print(table.to_string(index=False))
    if reference is not None:
        print("\n(dPR_AUC_vs_ref / p_value: paired over matching seed+fold, Nadeau-Bengio corrected; "
              "p < 0.05 = difference unlikely to be CV noise)")
    print(f"\n{'=' * 70}\nPER-FOLD SCORES\n{'=' * 70}")
    print(scores.round(4).to_string(index=False))
    if plots:
        plot_pr_auc(scores, title, out_dir / f"{step}_pr_auc.png")
    print(f"\nSaved to {out_dir.resolve()}")


# --------------------------------------------------------------------------- #
# Step 1: Scaling & skewness transformation
# --------------------------------------------------------------------------- #
def run_scaling(a, out_dir):
    X, y = get_train()
    scalers = {
        "none (raw)": "none",
        "standard (z-score)": "standard",
        "robust (median/IQR)": "robust",
        "log1p + standard": "log1p_standard",
        "quantile -> normal": "quantile",
    }
    names = [m for m in (a.models or DEFAULT_MODELS) if m not in SCALE_INVARIANT]
    skipped = [m for m in (a.models or DEFAULT_MODELS) if m in SCALE_INVARIANT]
    if skipped:
        print(f"Skipping scale-invariant models (scaling cannot change them): {skipped}")
    cols = list(X.columns)
    cells = [(m, label, cols, key) for m in names for label, key in scalers.items()]
    scores = run_grid(cells, X, y, a.seeds, a.folds, a.jobs)
    n_te = len(X) // a.folds
    finish("scaling", out_dir, scores, "none (raw)", len(X) - n_te, n_te,
           "Step 1 - scaling & skewness transforms", a.plots)


# --------------------------------------------------------------------------- #
# Step 2: Collinearity clustering + F7/F8 leakage audit
# --------------------------------------------------------------------------- #
def diagnose(X):
    """Spearman redundancy pairs, VIF and condition number."""
    corr = X.corr(method="spearman").abs().to_numpy()
    n_pairs = int((np.triu(corr, k=1) >= 0.9).sum())
    pearson = np.corrcoef(X.to_numpy(), rowvar=False)
    vif = np.diag(np.linalg.pinv(pearson))
    cond = np.linalg.cond(StandardScaler().fit_transform(X))
    return {
        "features": X.shape[1], "pairs_rho>=0.9": n_pairs, "features_VIF>10": int((vif > 10).sum()),
        "max_VIF": round(float(vif.max()), 1), "condition_number": round(float(cond), 1),
    }, pd.Series(vif, index=X.columns)


def one_per_cluster(X, threshold=0.9, show_clusters=True):
    """Cluster features with Spearman |rho| >= threshold and keep ONE representative per cluster."""
    corr = X.corr(method="spearman").abs()
    distance = (1 - corr).clip(lower=0).to_numpy()
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance, checks=False), method="average")
    cluster_id = pd.Series(fcluster(tree, t=1.0 - threshold, criterion="distance"), index=X.columns)

    keep = []
    if show_clusters:
        print(f"\nCLUSTERS of near-identical features (|rho| >= {threshold}; * = kept representative):")
    for _, members in cluster_id.groupby(cluster_id):
        members = members.index.tolist()
        if len(members) == 1:
            keep.append(members[0])
            continue
        typical = corr.loc[members, members].mean().idxmax()
        keep.append(typical)
        if show_clusters:
            print("  " + ", ".join(f"{m}*" if m == typical else m for m in members))
    return keep


def run_collinearity(a, out_dir):
    X, y = get_train(drop_cols=[])           # keep F7/F8 here so the leakage arm can be measured
    constant = X.columns[X.nunique() <= 1].tolist()
    print(f"Constant columns dropped ({len(constant)}): {constant}")
    X = X.drop(columns=constant)

    keep = one_per_cluster(X)
    keep_no_leak = [c for c in keep if c not in LEAKAGE_CANDIDATES]
    all_no_leak = [c for c in X.columns if c not in LEAKAGE_CANDIDATES]
    if not a.quick:
        FEATURES_CLUSTER.parent.mkdir(parents=True, exist_ok=True)
        FEATURES_CLUSTER.write_text("\n".join(keep_no_leak))      # F7/F8 are never carried forward

    before, vif_before = diagnose(X[all_no_leak])
    after, _ = diagnose(X[keep_no_leak])
    print("\nCOLLINEARITY DIAGNOSTICS (training split only, F7/F8 excluded)")
    print(pd.DataFrame({"all non-constant": before, "one per cluster": after}).to_string())
    print("\nTop 10 VIF (all non-constant features):")
    print(vif_before.sort_values(ascending=False).head(10).round(1).to_string())

    ref = f"all ({len(all_no_leak)})"
    arms = [
        (ref, all_no_leak),
        (f"one per cluster ({len(keep_no_leak)})", keep_no_leak),
        (f"all + F7/F8 ({len(all_no_leak) + 2})", list(X.columns)),
    ]
    names = a.models or DEFAULT_MODELS
    cells = [(m, label, cols, "standard") for m in names for label, cols in arms]
    scores = run_grid(cells, X, y, a.seeds, a.folds, a.jobs)
    n_te = len(X) // a.folds
    finish("collinearity", out_dir, scores, ref, len(X) - n_te, n_te,
           "Step 2 - collinearity pruning & F7/F8 audit", a.plots)
    print(f"Saved {len(keep_no_leak)} cluster representatives -> {FEATURES_CLUSTER}")


# --------------------------------------------------------------------------- #
# Step 3: Feature-group ablation
# --------------------------------------------------------------------------- #
# Methodological reference: Kustiawan & Ghauth (2025), IEEE Access 13, 126756-126768,
# https://doi.org/10.1109/ACCESS.2025.3579223 ; taxonomy: Goenka, Chawla & Tiwari (2026),
# CompPhish, Data in Brief 113219. Groups are benchmarked alone and combined on identical folds
# to measure what HTML/DOM scraping adds over zero-fetch URL + brand features.
def run_groups(a, out_dir):
    X, y = get_train()
    valid = set(X.columns[X.nunique() > 1])
    url_only = [c for c in URL_FEATURES if c in valid and c in X.columns]
    url_brand = [c for c in (URL_FEATURES + BRAND_FEATURES) if c in valid and c in X.columns]
    content = [c for c in CONTENT_FEATURES if c in valid]
    combined = [c for c in X.columns if c in valid]
    ref = f"Combined ({len(combined)})"
    arms = [
        (f"URL only ({len(url_only)})", url_only),
        (f"URL + Brand ({len(url_brand)})", url_brand),
        (f"Content / HTML only ({len(content)})", content),
        (ref, combined),
    ]
    names = a.models or DEFAULT_MODELS
    cells = [(m, label, cols, "standard") for m in names for label, cols in arms]
    scores = run_grid(cells, X, y, a.seeds, a.folds, a.jobs)
    n_te = len(X) // a.folds
    finish("groups", out_dir, scores, ref, len(X) - n_te, n_te,
           "Step 3 - feature-group ablation", a.plots)


# --------------------------------------------------------------------------- #
# Step 4: Random CV vs domain-grouped CV (does the model memorise sites/hosts?)
# --------------------------------------------------------------------------- #
_SECOND_LEVEL = {"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go"}


def registered_domain(url: str) -> str:
    """Approximate registrable domain (last two labels; last three for co.uk-style suffixes)."""
    host = (urlparse(url if "//" in str(url) else f"//{url}").hostname or str(url)).lower()
    labels = [p for p in host.split(".") if p]
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVEL:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:]) if len(labels) >= 2 else host


def run_grouped(a, out_dir):
    X, y, urls = get_train(with_urls=True)
    groups = urls.map(registered_domain).to_numpy()
    vc = pd.Series(groups).value_counts()
    print(f"Registered domains: {len(vc):,} groups | largest: {vc.head(5).to_dict()}")
    print(f"Rows in groups of size > 1: {int((pd.Series(groups).map(vc) > 1).sum()):,} of {len(X):,}")

    names = a.models or DEFAULT_MODELS
    cols = list(X.columns)
    cells = [(m, "placeholder", cols, "standard") for m in names]

    def labelled(df, label):
        return df.assign(setting=label)

    random_scores = labelled(run_grid(cells, X, y, a.seeds, a.folds, a.jobs, desc="random CV"), "random CV")
    grouped_scores = labelled(
        run_grid(cells, X, y, a.seeds, a.folds, a.jobs, groups=groups, desc="domain-grouped CV"),
        "domain-grouped CV")
    scores = pd.concat([random_scores, grouped_scores], ignore_index=True)
    n_te = len(X) // a.folds
    finish("grouped", out_dir, scores, "random CV", len(X) - n_te, n_te,
           "Step 4 - random vs domain-grouped CV", a.plots, paired=False)
    print("A large drop under domain-grouped CV means the random split is optimistic "
          "(same sites/hosts appear in train and test).")


# --------------------------------------------------------------------------- #
# Step 5: Feature reduction (in-fold 3-ranker + 1-SE rule + majority vote)
# --------------------------------------------------------------------------- #
METHODS = ["mutual info", "L1 logistic", "RF importance"]
K_LIST = [10, 15, 20, 25, 30, 40]


def l1_logistic(C):
    major, minor = (int(p) for p in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 8):
        return LogisticRegression(l1_ratio=1, solver="liblinear", C=C, max_iter=1000, random_state=RANDOM_SEED)
    return LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=1000, random_state=RANDOM_SEED)


def rank_features(method, X_tr, y_tr, inner_jobs=1):
    if method == "mutual info":
        scores = mutual_info_classif(X_tr, y_tr, random_state=RANDOM_SEED)
    elif method == "L1 logistic":
        scaled = StandardScaler().fit_transform(X_tr)
        scores = np.abs(l1_logistic(C=0.1).fit(scaled, y_tr).coef_[0])
    elif method == "RF importance":
        forest = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=inner_jobs)
        scores = forest.fit(X_tr, y_tr).feature_importances_
    else:
        raise ValueError(method)
    return list(X_tr.columns[np.argsort(-scores, kind="stable")])


def one_se_choice(table, folds):
    best = table["mean"].idxmax()
    se = table.loc[best, "std"] / np.sqrt(folds)
    ok = table[table["mean"] >= table.loc[best, "mean"] - se]
    return int(ok.index.min())


def reduction_job(fold, method, tr, te, X, y, ks, names) -> list[dict]:
    """Worker: rank features on the training fold with ONE method, score every k and model."""
    with threadpool_limits(limits=1):
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        ranking = rank_features(method, X_tr, y_tr)
        rows = []
        for k in ks:
            cols = ranking[:k]
            for name in names:
                pipe = build(make_estimator(name)).fit(X_tr[cols], y_tr)
                score = _scores(pipe, X_te[cols])
                # SVC without probability=True returns margins (cut-off 0), not probabilities (cut-off 0.5)
                thr = 0.5 if hasattr(pipe, "predict_proba") else 0.0
                rows.append({"fold": fold, "method": method, "model": name, "k": k,
                            **all_metrics(y_te, score, thr)})
        return rows


def run_reduction(a, out_dir):
    X, y = get_train()
    X = X.drop(columns=X.columns[X.nunique() <= 1].tolist())
    pool = one_per_cluster(X, show_clusters=False)
    X = X[pool]
    ks = [k for k in K_LIST if k < len(pool)] + [len(pool)]
    names = a.models or DEFAULT_MODELS
    print(f"Starting pool: {len(pool)} features (one per cluster). Trying k = {ks} | models: {names}")
    print("(reduction uses the master seed only: one 5-fold split, rankings re-fitted inside every fold)")

    splits = make_splits(X, y, [RANDOM_SEED], a.folds)
    jobs = [(f, m, tr, te) for (_, f, tr, te) in splits for m in METHODS]
    gen = Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
        delayed(reduction_job)(f, m, tr, te, X, y, ks, names) for f, m, tr, te in jobs)
    chunks = list(tqdm(gen, total=len(jobs), desc="reduction") if HAS_TQDM else gen)
    results = pd.DataFrame([r for chunk in chunks for r in chunk])

    chosen = {}
    summary_rows = []
    for name in names:
        part = results[results["model"] == name]
        print(f"\n{name}: mean F1 by number of features (last col = all {len(pool)})")
        print(part.pivot_table(index="method", columns="k", values="F1").round(4).to_string())
        for method in METHODS:
            f1 = part[part["method"] == method].groupby("k")["F1"].agg(["mean", "std"])
            chosen[(name, method)] = one_se_choice(f1, a.folds)
            for k, r in f1.iterrows():
                summary_rows.append({"Model": name, "Method": method, "k": k,
                                     "F1": f"{r['mean']:.4f} ± {r['std']:.4f}"})

    print("\nSMALLEST k within one standard error of the best F1:")
    table = pd.Series(chosen).unstack()
    print(table.to_string())
    k_rule = int(table.median(axis=1).max())
    k = a.k or k_rule
    print(f"\nShared k by rule (max over models of the median over rankers) = {k_rule}"
          + (f" | overridden with --k {a.k}" if a.k else ""))
    if k >= len(pool):
        print("[!] k equals the full pool, so 'reduction' keeps every feature. The most "
              "reduction-hungry model (usually Logistic Regression) wants all of them; "
              "use --k N to force a smaller shared set and compare it in tuning.")
    print(f"Shared k = {k}")

    position = pd.DataFrame({
        m: pd.Series(range(len(pool)), index=rank_features(m, X, y, inner_jobs=1)) for m in METHODS})
    print("\nDo the 3 rankings agree? (Spearman correlation between their positions)")
    print(position.corr(method="spearman").round(2).to_string())

    votes = pd.DataFrame({"votes": (position < k).sum(axis=1), "mean_position": position.mean(axis=1)})
    final = votes.sort_values(["votes", "mean_position"], ascending=[False, True]).head(k)
    print(f"\nFeatures by number of votes (out of {len(METHODS)}):")
    print(votes["votes"].value_counts().sort_index(ascending=False).to_string())
    print("\nELECTED FEATURES:\n  " + ", ".join(final.index))

    target = a.features_out or FEATURES_FINAL
    if not a.quick:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        Path(target).write_text("\n".join(final.index))
    pd.DataFrame(summary_rows).to_csv(out_dir / "reduction_results.csv", index=False)

    if a.plots:   # F1 vs k per ranking method, one panel per model
        fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.6), sharey=True, squeeze=False)
        for ax, name in zip(axes[0], names):
            for method in METHODS:
                part = results[(results["model"] == name) & (results["method"] == method)]
                g = part.groupby("k")["F1"].agg(["mean", "std"])
                ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", ms=3, capsize=2, label=method)
            ax.axvline(k, color="k", ls="--", lw=0.8)
            ax.set_title(name, fontsize=9)
            ax.set_xlabel("features kept (k)")
        axes[0][0].set_ylabel("F1 (mean ± std over folds)")
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "reduction_f1_vs_k.png", dpi=150)
        plt.close(fig)
    print(f"\nSaved {len(final)} elected features -> {target}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
STEPS = {
    "scaling": run_scaling,
    "collinearity": run_collinearity,
    "groups": run_groups,
    "grouped": run_grouped,
    "reduction": run_reduction,
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Part B experiments.")
    p.add_argument("step", nargs="?", default="all", choices=[*STEPS, "all"])
    p.add_argument("--quick", action="store_true")
    a = p.parse_args(argv)
    a.seeds, a.jobs, a.folds = get_seeds(a.quick), get_jobs(), CV_FOLDS
    a.models, a.plots = RUN.get("models"), True
    a.k, a.features_out, a.out_dir = RUN.get("reduction_k"), None, None
    return a


def main(argv=None) -> None:
    a = parse_args(argv)
    for step in (STEPS if a.step == "all" else [a.step]):
        out_dir = stage_dir("experiments_dir", a.quick) / step
        with run_log(out_dir, f"{step}_run"):
            print(f"Step: {step} | seeds {a.seeds} | folds {a.folds} | workers {a.jobs}")
            STEPS[step](a, out_dir)


if __name__ == "__main__":
    main()