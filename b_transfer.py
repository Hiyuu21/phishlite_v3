"""
b_transfer.py - cross-dataset robustness (transfer) test.

Trains on CompPhish (your own locked TRAIN split) and evaluates on an EXTERNAL phishing dataset
(default target: LegitPhish, Mendeley hx4m73v2sf/2).  The two datasets share nothing except the raw
URL string, so BOTH sides are re-featurised from the URL with the same extractor below.  That gives
an identical feature space and removes "different feature definitions" as an explanation for any drop.

What it does
  1. Load + clean the external file (auto-detects label polarity, dedups, removes URLs that also
     occur in CompPhish so nothing is shared across the two datasets).
  2. Re-featurise CompPhish (same rows / same split as the rest of the pipeline) and the external set.
  3. Dataset-shift diagnostics: per-feature KS / standardised mean difference + adversarial validation AUC.
  4. For the WINNING ensemble of b_ensemble.py (method + base models read from metadata.json; hyper-parameters from
     tuning_results.csv, default fallback) and its base models:
       fit on CompPhish train -> threshold from train OOF (never from the external data)
       -> evaluate on CompPhish test (in-domain) and on the external set (transfer).
     Bootstrap CIs for both, and for the DROP (external - in-domain).
  5. Diagnostic only: the oracle-F1 threshold on the external set, to separate
     "ranking got worse" (ROC-AUC falls) from "threshold/calibration moved" (ROC-AUC holds, F1/FPR fall).
  6. Optional --reverse: train on the external set, test on CompPhish test
     (python b_transfer.py --reverse; full run only, ignored with --quick).

Usage (run after b_tuning.py; put LegitPhish.csv next to the CompPhish file, or set paths.transfer_dataset):
    python b_transfer.py            # full run: winning ensemble + its base models, CompPhish -> LegitPhish, 100 bootstraps
    python b_transfer.py --quick    # winner of the *_quick artifacts, forward direction only, fewer bootstraps, *_quick folders
Everything else is a constant in the SETTINGS block below.

Seeds: every model is fitted once per seed in config reproducibility.cv_seeds (quick = first seed only); the seed drives the
model's random state and the 5-fold CV used to set the threshold. The train/test split itself stays locked.
Outputs in <final_dir>/transfer/ : transfer_results.csv, transfer_metrics.png, transfer_score_shift.png and logs/.
The drop table, drift table and oracle-threshold table are in the log only.  The CompPhish test split is used exactly as
in b_evaluation.py; the external data never influences training, thresholds or model selection.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import warnings
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from b_ensemble import (EnsembleModel, _to_logit, fit_blend_weights, make_meta_learner,  # noqa: E402
                        prob_pipeline, tune_threshold)
from b_tuning import params_from_text  # noqa: E402
from load import CFG, RANDOM_SEED, get_seeds, load_dataset, stage_dir, train_val_test  # noqa: E402
from runlog import run_log  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)


# --------------------------------------------------------------------------- #
# SETTINGS (edit here instead of passing command-line arguments)
# --------------------------------------------------------------------------- #
# Default: LegitPhish.csv sitting in the same folder as the CompPhish file (paths.dataset). Optionally override with
# `transfer_dataset: <path>` under paths: in config.yaml.
EXTERNAL_PATH = CFG["paths"].get("transfer_dataset") or str(Path(CFG["paths"]["dataset"]).parent / "LegitPhish.csv")
EXT_URL_COL = None          # None = auto-detect ("URL")
EXT_LABEL_COL = None        # None = auto-detect ("ClassLabel")
EXT_LEGIT_VALUE = None      # None = auto-detect from the Wikipedia/StackOverflow share of each label value
USE_TUNED_PARAMS = True     # False = library defaults for every model
N_BOOT_FULL, N_BOOT_QUICK = 100, 30   # each bootstrap draw is evaluated for every seed
EXT_TEST_CAP = 50000        # max external rows used for evaluation (0 = all)
EXT_TRAIN_CAP = 20000       # max external rows used for training in the reverse direction (0 = all)
RUN_REVERSE_IN_FULL = False  # default for the reverse direction; the --reverse flag switches it on for one run
POPULAR_TLDS = {"com", "org", "net", "edu", "gov", "io", "co", "uk", "de", "ca", "au", "info", "us"}
SUSPICIOUS_EXT = (".exe", ".zip", ".rar", ".7z", ".apk", ".scr", ".bat", ".msi", ".jar", ".dmg", ".iso",
                  ".dll", ".bin", ".vbs", ".ps1", ".js")
FEATURES = [
    "url_length", "has_ip_address", "dot_count", "https_flag", "url_entropy", "token_count",
    "subdomain_count", "query_param_count", "tld_length", "path_length", "has_hyphen_in_domain",
    "number_of_digits", "tld_popularity", "suspicious_file_extension", "domain_name_length",
    "percentage_numeric_chars",
]
METRIC_KEYS = ["ROC_AUC", "PR_AUC", "LogLoss", "TPR_at_1pct_FPR", "F1", "MCC", "Recall", "Precision", "FPR"]
PLOT_METRICS = [("ROC_AUC", "ROC-AUC (higher better)"), ("TPR_at_1pct_FPR", "Recall @ 1% FPR (higher better)"),
                ("F1", "F1 at locked threshold (higher better)"), ("FPR", "FPR at locked threshold (lower better)")]


# --------------------------------------------------------------------------- #
# URL -> features (identical code for both datasets, so definitions cannot drift)
# --------------------------------------------------------------------------- #
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")
_IPV4 = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
_HEXIP = re.compile(r"^0x[0-9a-f]+$", re.I)


def split_url(url) -> tuple[str, str]:
    """(scheme, rest-without-scheme). Lengths are computed on `rest` so a missing 'http://' cannot leak."""
    u = str(url).strip()
    m = _SCHEME.match(u)
    return (m.group(0)[:-3].lower(), u[m.end():]) if m else ("", u)


def has_scheme(url) -> bool:
    return bool(_SCHEME.match(str(url).strip()))


def url_key(url) -> str:
    """Normalised key used for de-duplication and for the cross-dataset overlap check."""
    _, rest = split_url(url)
    rest = rest.lower()
    return (rest[4:] if rest.startswith("www.") else rest).rstrip("/")


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def url_features(url) -> dict | None:
    scheme, rest = split_url(url)
    if not rest:
        return None
    try:
        parts = urlsplit("//" + rest)
        host = parts.hostname or ""
    except ValueError:                      # malformed (e.g. broken IPv6 brackets)
        return None
    if host.startswith("www."):
        host = host[4:]
    path, query = parts.path or "", parts.query or ""
    is_ip = bool(_IPV4.match(host) or _HEXIP.match(host) or ":" in host)
    tld = "" if is_ip or "." not in host else host.rsplit(".", 1)[-1]
    n_digits = sum(ch.isdigit() for ch in rest)
    return {
        "url_length": len(rest),
        "has_ip_address": int(is_ip),
        "dot_count": rest.count("."),
        "https_flag": int(scheme == "https"),
        "url_entropy": _entropy(rest),
        "token_count": len(re.findall(r"[A-Za-z0-9]+", rest)),
        "subdomain_count": 0 if is_ip else max(0, host.count(".") - 1),
        "query_param_count": 0 if not query else query.count("&") + 1,
        "tld_length": len(tld),
        "path_length": len(path),
        "has_hyphen_in_domain": int("-" in host),
        "number_of_digits": n_digits,
        "tld_popularity": int(tld.lower() in POPULAR_TLDS),
        "suspicious_file_extension": int(path.lower().rstrip("/").endswith(SUSPICIOUS_EXT)),
        "domain_name_length": len(host),
        "percentage_numeric_chars": 100.0 * n_digits / max(len(rest), 1),
    }


def build_features(urls: pd.Series) -> pd.DataFrame:
    """Feature frame indexed like `urls`; rows that cannot be parsed are dropped."""
    rows = [url_features(u) for u in urls]
    keep = np.array([r is not None for r in rows])
    X = pd.DataFrame([r for r in rows if r is not None], index=urls.index[keep], columns=FEATURES)
    return X.astype(float)


# --------------------------------------------------------------------------- #
# External dataset loading
# --------------------------------------------------------------------------- #
def _find_col(df: pd.DataFrame, candidates: list[str], what: str) -> str:
    lowered = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    raise KeyError(f"Could not find the {what} column among {list(df.columns)}; pass it explicitly.")


def load_external(path: str, url_col: str | None, label_col: str | None, legit_value: int | None) -> pd.DataFrame:
    """Return DataFrame[url, y] with y = 1 for phishing, 0 for legitimate (CompPhish convention)."""
    p = Path(path)
    if not p.exists():
        sys.exit(f"External dataset not found: {p.resolve()}")
    df = pd.read_csv(p) if p.suffix.lower() in {".csv", ".txt"} else pd.read_excel(p)
    df.columns = [str(c).strip() for c in df.columns]
    url_col = url_col or _find_col(df, ["url"], "URL")
    label_col = label_col or _find_col(df, ["classlabel", "label", "class", "target"], "label")
    df = df.dropna(subset=[url_col, label_col]).copy()
    df[url_col] = df[url_col].astype(str).str.strip()

    # LegitPhish labels 1 = legitimate (the opposite of CompPhish). Do not trust it blindly:
    # its legitimate URLs come from Wikipedia / Stack Overflow, so the label value with the higher
    # share of those domains is the "legitimate" value.
    known = df[url_col].str.contains(r"wikipedia\.org|stackoverflow\.com|stackexchange\.com", case=False, regex=True)
    rate = known.groupby(df[label_col]).mean()
    print("Share of Wikipedia/StackOverflow URLs per label value (polarity check):")
    print(rate.round(3).to_string())
    if legit_value is None:
        if rate.max() >= 0.2:
            legit_value = rate.idxmax()
        else:
            legit_value = 1
            print("[warn] polarity check inconclusive -> assuming label 1 = legitimate (dataset description).")
    print(f"Legitimate label value in the external file: {legit_value}  ->  mapped to y=0 (phishing = 1)")
    out = pd.DataFrame({"url": df[url_col], "y": (df[label_col] != legit_value).astype(int)})

    n0 = len(out)
    out = out.drop_duplicates(subset=["url"]).copy()
    out["key"] = out["url"].map(url_key)
    conflict = out.groupby("key")["y"].transform("nunique") > 1
    out = out.loc[~conflict].drop_duplicates(subset=["key"]).reset_index(drop=True)
    print(f"External rows: {n0:,} -> {len(out):,} after URL de-duplication / conflicting-label removal")
    return out


# --------------------------------------------------------------------------- #
# Metrics + bootstrap
# --------------------------------------------------------------------------- #
def tpr_at_fpr(y: np.ndarray, p: np.ndarray, fpr: float = 0.01) -> float:
    neg, pos = p[y == 0], p[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    return float((pos > np.quantile(neg, 1.0 - fpr)).mean())


def metrics(y, p, thr: float) -> dict:
    y = np.asarray(y)
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    tn = int((~pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "ROC_AUC": float(roc_auc_score(y, p)),
        "PR_AUC": float(average_precision_score(y, p)),
        "LogLoss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "TPR_at_1pct_FPR": tpr_at_fpr(y, p),
        "F1": 2 * tp / max(2 * tp + fp + fn, 1),
        "MCC": (tp * tn - fp * fn) / den if den else 0.0,
        "Recall": tp / max(tp + fn, 1),
        "Precision": tp / max(tp + fp, 1),
        "FPR": fp / max(fp + tn, 1),
    }


def seed_metrics(y, P: np.ndarray, thr: np.ndarray) -> dict:
    """Metrics for every seed. P: (n_seeds, n_rows) probabilities, thr: (n_seeds,) -> {metric: array(n_seeds)}."""
    rows = [metrics(y, P[s], thr[s]) for s in range(len(thr))]
    return {k: np.array([r[k] for r in rows]) for k in METRIC_KEYS}


def bootstrap_pair(y_in, P_in, y_out, P_out, thr: np.ndarray, n_boot: int, seed: int):
    """Bootstrap the seed-averaged metrics. The two sets are resampled independently (different rows, so no pairing);
    inside one draw every seed sees the same resampled rows."""
    rng = np.random.default_rng(seed)
    a_rows, b_rows = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y_in), len(y_in))
        j = rng.integers(0, len(y_out), len(y_out))
        if len(np.unique(y_in[i])) < 2 or len(np.unique(y_out[j])) < 2:
            continue
        a_rows.append({k: v.mean() for k, v in seed_metrics(y_in[i], P_in[:, i], thr).items()})
        b_rows.append({k: v.mean() for k, v in seed_metrics(y_out[j], P_out[:, j], thr).items()})
    return pd.DataFrame(a_rows), pd.DataFrame(b_rows)


def oracle_threshold(y, p) -> dict:
    """Best-F1 threshold ON THE EXTERNAL SET. Diagnostic only (uses external labels, not deployable)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    k = int(np.argmax(f1[:-1]))
    m = metrics(y, p, thr[k])
    return {"Oracle_thr": float(thr[k]), "Oracle_F1": m["F1"], "Oracle_Recall": m["Recall"], "Oracle_FPR": m["FPR"]}


def stratified_cap(X: pd.DataFrame, y: pd.Series, cap: int, seed: int = RANDOM_SEED):
    if not cap or len(y) <= cap:
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=cap, stratify=y, random_state=seed)
    return Xs, ys


# --------------------------------------------------------------------------- #
# Dataset-shift diagnostics
# --------------------------------------------------------------------------- #
def drift_report(Xa: pd.DataFrame, Xb: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows = []
    for c in Xa.columns:
        a, b = Xa[c].to_numpy(), Xb[c].to_numpy()
        pooled = math.sqrt((a.var() + b.var()) / 2.0) or 1e-12
        rows.append({"Feature": c, "CompPhish_mean": a.mean(), "External_mean": b.mean(),
                     "Std_mean_diff": (b.mean() - a.mean()) / pooled, "KS": ks_2samp(a, b).statistic})
    df = pd.DataFrame(rows).sort_values("KS", ascending=False).reset_index(drop=True)

    # Adversarial validation: can a model tell the two datasets apart from these features alone?
    n = min(len(Xa), len(Xb), 10000)
    rng = np.random.default_rng(RANDOM_SEED)
    Xs = pd.concat([Xa.iloc[rng.choice(len(Xa), n, replace=False)],
                    Xb.iloc[rng.choice(len(Xb), n, replace=False)]])
    ys = np.r_[np.zeros(n), np.ones(n)]
    auc = cross_val_score(HistGradientBoostingClassifier(max_iter=150, random_state=RANDOM_SEED),
                          Xs, ys, cv=5, scoring="roc_auc").mean()
    print(f"\nFEATURE SHIFT (sorted by KS statistic):\n{df.round(4).to_string(index=False)}")
    print(f"\nAdversarial-validation ROC-AUC (CompPhish vs external, {n:,} rows each): {auc:.4f}"
          "  (0.5 = indistinguishable, ~1.0 = strong dataset shift)")
    df.attrs["adversarial_auc"] = float(auc)
    return df


# --------------------------------------------------------------------------- #
# Train on one dataset, evaluate in-domain + on the other
# --------------------------------------------------------------------------- #
def load_winner(quick: bool) -> tuple[str, list[str]]:
    """Winning ensemble recipe written by b_ensemble.py: (method, base model names)."""
    path = stage_dir("artifacts_dir", quick) / "metadata.json"
    if not path.exists():
        sys.exit(f"{path} not found. Run b_ensemble.py first.")
    meta = json.loads(path.read_text(encoding="utf-8"))
    return str(meta["ensemble_method"]), list(meta["ensemble_models"])


def get_params(name: str, tune_df: pd.DataFrame | None, mode: str):
    if mode == "default" or tune_df is None:
        return None, "default"
    row = tune_df[tune_df["Model"] == name]
    if row.empty:
        return None, "default (not tuned)"
    return params_from_text(row.iloc[0]["Best_params"]), "tuned"


def _seeded(est, seed: int):
    """Set every random_state / random_seed / seed parameter of a (possibly nested) estimator."""
    found = {k: seed for k in est.get_params()
             if k.endswith(("random_state", "random_seed")) or k.split("__")[-1] == "seed"}
    if found:
        est.set_params(**found)
    est._n_seed_params = len(found)          # only used for the log message below
    return est


def _fit(name: str, params, X: pd.DataFrame, y: pd.Series, seed: int):
    """Out-of-fold probabilities (threshold) + final fit for ONE seed; the seed drives the CV folds and the model."""
    cv = StratifiedKFold(n_splits=int(CFG["cv"]["confirm_folds"]), shuffle=True, random_state=seed)
    oof = cross_val_predict(_seeded(prob_pipeline(name, params), seed), X, y, cv=cv, method="predict_proba")[:, 1]
    model = _seeded(prob_pipeline(name, params), seed)
    n_found = model._n_seed_params
    return model.fit(X, y), oof, n_found


def _fit_all_seeds(name: str, params, X, y, seeds):
    fits = [_fit(name, params, X, y, s) for s in seeds]
    if fits[0][2] == 0:
        print(f"[info] {name}: no seed parameter found -> seeds only change the CV folds used for the threshold")
    return [(m, oof) for m, oof, _ in fits]


def run_direction(tag: str, X_tr: pd.DataFrame, y_tr: pd.Series, tests: dict, names: list[str],
                  tune_df, args) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """tests = {"in_domain": (X, y), "external": (X, y)}. Every model is fitted once per seed in config cv_seeds
    (quick: first seed only); metrics are the mean over seeds, with the seed std reported next to them."""
    cols = list(X_tr.columns)
    seeds = get_seeds(args.quick)
    keys = list(tests)
    P: dict[str, dict[str, np.ndarray]] = {}     # model -> eval -> (n_seeds, n_rows)
    T: dict[str, np.ndarray] = {}                # model -> (n_seeds,) locked thresholds
    O: dict[str, np.ndarray] = {}                # model -> (n_seeds, n_train) out-of-fold probabilities
    M: dict[str, list] = {}                      # model -> fitted model per seed
    ptags: dict[str, str] = {}

    for name in names:
        params, ptag = get_params(name, tune_df, args.params)
        print(f"\n[{tag}] {name}: fitting ({ptag} params) on {len(X_tr):,} rows x {len(seeds)} seed(s) {seeds} ...")
        try:
            fits = _fit_all_seeds(name, params, X_tr, y_tr, seeds)
        except Exception as exc:
            if params is None:
                print(f"[warn] {name} skipped: {type(exc).__name__}: {exc}")
                continue
            print(f"[warn] tuned params failed for {name} ({type(exc).__name__}: {exc}) -> retrying with defaults")
            try:
                fits = _fit_all_seeds(name, None, X_tr, y_tr, seeds)
                ptag = "default (fallback)"
            except Exception as exc2:
                print(f"[warn] {name} skipped: {type(exc2).__name__}: {exc2}")
                continue
        ptags[name] = ptag
        T[name] = np.array([float(tune_threshold(y_tr, oof)) for _m, oof in fits])
        O[name] = np.stack([oof for _m, oof in fits])
        M[name] = [m for m, _oof in fits]
        P[name] = {k: np.stack([m.predict_proba(X[cols])[:, 1] for m, _ in fits]) for k, (X, _y) in tests.items()}

    members = [n for n in names if n in P]
    if len(members) > 1:                          # rebuild the WINNING ensemble (same method, same base models) per seed
        label, method = f"Ensemble ({args.ens_method})", args.ens_method
        y_arr = np.asarray(y_tr)
        ens_p, ens_t = {k: [] for k in keys}, []
        for si, seed in enumerate(seeds):
            cv = StratifiedKFold(n_splits=int(CFG["cv"]["confirm_folds"]), shuffle=True, random_state=seed)
            Po = np.column_stack([O[n][si] for n in members])          # OOF probabilities of the members
            weights = meta = None
            if method == "hard":
                oof_e = (Po >= 0.5).mean(axis=1)
            elif method == "soft":
                oof_e = Po.mean(axis=1)
            elif method == "weighted":
                weights = fit_blend_weights(Po, y_arr)
                oof_e = np.zeros(len(y_arr))
                for tr, te in cv.split(Po, y_arr):                       # weights learned inside each fold (no leakage)
                    oof_e[te] = Po[te] @ fit_blend_weights(Po[tr], y_arr[tr])
            elif method == "stacking":
                meta = make_meta_learner().fit(_to_logit(Po), y_arr)
                oof_e = cross_val_predict(make_meta_learner(), _to_logit(Po), y_arr, cv=cv, method="predict_proba")[:, 1]
            else:
                raise ValueError(f"Unknown ensemble method: {method}")
            thr = 0.5 if method == "hard" else float(tune_threshold(y_tr, oof_e))
            ens = EnsembleModel(method, members, [M[n][si] for n in members], cols, thr, weights, meta)
            for k, (X, _y) in tests.items():
                ens_p[k].append(ens.predict_proba(X[cols])[:, 1])
            ens_t.append(thr)
        P[label] = {k: np.stack(v) for k, v in ens_p.items()}
        T[label] = np.array(ens_t)
        ptags[label] = "tuned members"

    y_in = np.asarray(tests["in_domain"][1])
    y_out = np.asarray(tests["external"][1])
    res_rows, shift_rows = [], []
    for label in P:
        thr = T[label]
        a, b = bootstrap_pair(y_in, P[label]["in_domain"], y_out, P[label]["external"], thr, args.n_boot, RANDOM_SEED)
        sm = {"in_domain": seed_metrics(y_in, P[label]["in_domain"], thr),
              "external": seed_metrics(y_out, P[label]["external"], thr)}
        for ev, y, boot in (("in_domain", y_in, a), ("external", y_out, b)):
            row = {"Direction": tag, "Model": label, "Params": ptags[label], "Eval": ev, "n": len(y),
                   "Prevalence": float(y.mean()), "n_seeds": len(seeds), "Threshold": float(thr.mean())}
            for k in METRIC_KEYS:
                row[k] = float(sm[ev][k].mean())
                row[f"{k}_seed_std"] = float(sm[ev][k].std(ddof=1)) if len(seeds) > 1 else 0.0
                row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(boot[k], [2.5, 97.5])
            if ev == "external":
                row.update(oracle_threshold(y, P[label][ev].mean(axis=0)))     # on seed-averaged scores
            res_rows.append(row)
        for k in METRIC_KEYS:
            d = b[k] - a[k]
            lo, hi = np.percentile(d, [2.5, 97.5])
            vi, vo = float(sm["in_domain"][k].mean()), float(sm["external"][k].mean())
            shift_rows.append({"Direction": tag, "Model": label, "Metric": k, "In_domain": vi, "External": vo,
                               "Delta": vo - vi, "CI_low": lo, "CI_high": hi, "CI_excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(res_rows), pd.DataFrame(shift_rows), {"probas": P, "thr": T, "y_in": y_in, "y_out": y_out}


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_metrics(res: pd.DataFrame, out_path: Path, title: str) -> None:
    """One figure, one row of panels per direction. Bars = seed mean, whiskers = 95% bootstrap CI."""
    dirs, models = list(res["Direction"].unique()), list(res["Model"].unique())
    y = np.arange(len(models))
    fig, axes = plt.subplots(len(dirs), len(PLOT_METRICS), figsize=(4.2 * len(PLOT_METRICS), (0.5 * len(models) + 1.8) * len(dirs) + 0.6),
                             sharey="row", squeeze=False)
    for r, d in enumerate(dirs):
        for ax, (m, label) in zip(axes[r], PLOT_METRICS):
            for ev, color, off in (("in_domain", "#4c78a8", -0.19), ("external", "#e45756", 0.19)):
                sub = res[(res["Direction"] == d) & (res["Eval"] == ev)].set_index("Model").reindex(models)
                v, lo, hi = sub[m].to_numpy(), sub[f"{m}_lo"].to_numpy(), sub[f"{m}_hi"].to_numpy()
                ax.barh(y + off, v, height=0.36, color=color, alpha=0.85, label=ev.replace("_", "-"),
                        xerr=[np.maximum(v - lo, 0), np.maximum(hi - v, 0)], error_kw={"lw": 0.8})
            ax.set_title(label if r == 0 else "", fontsize=9)
            ax.set_yticks(y)
            ax.set_yticklabels(models, fontsize=8)
            ax.grid(axis="x", alpha=0.25)
        axes[r, 0].set_ylabel(d, fontsize=9)
        axes[r, 0].invert_yaxis()
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved metric comparison -> {out_path}")


def plot_score_shift(out: dict, model: str, out_path: Path, title: str) -> None:
    """Score histograms of the first seed (locked threshold of that seed)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    thr = float(out["thr"][model][0])
    for ax, ev, y in ((axes[0], "in_domain", out["y_in"]), (axes[1], "external", out["y_out"])):
        p = out["probas"][model][ev][0]
        ax.hist(p[y == 0], bins=40, range=(0, 1), alpha=0.6, color="#54a24b", label="legitimate")
        ax.hist(p[y == 1], bins=40, range=(0, 1), alpha=0.6, color="#e45756", label="phishing")
        ax.axvline(thr, color="k", ls="--", lw=1, label=f"locked thr = {thr:.3f}")
        ax.set(title=ev.replace("_", "-"), xlabel="Predicted P(phishing)", ylabel="count")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle(f"{title}: {model}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved score-shift plot -> {out_path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(args, out_dir: Path) -> None:
    # --- CompPhish, same rows and split as the rest of the pipeline ---------------------------
    df = load_dataset()
    url_col = _find_col(df, ["url"], "URL (CompPhish)")
    X_tr_f, _X_val_f, X_te_f, y_tr, _y_val, y_te = train_val_test(df, seed=RANDOM_SEED)
    Xc_all = build_features(df[url_col])

    def take(idx, y):
        keep = idx[idx.isin(Xc_all.index)]
        return Xc_all.loc[keep], y.loc[keep]

    Xc_tr, yc_tr = take(X_tr_f.index, y_tr)
    Xc_te, yc_te = take(X_te_f.index, y_te)
    print(f"CompPhish: train {len(Xc_tr):,} | test {len(Xc_te):,} | phishing rate {yc_tr.mean():.3f}")

    # --- External ----------------------------------------------------------------------------
    ext = load_external(args.external, args.ext_url_col, args.ext_label_col, args.ext_legit_value)
    overlap = ext["url"].map(url_key).isin(set(df[url_col].map(url_key)))
    print(f"Removed {int(overlap.sum()):,} external URLs that also appear in CompPhish")
    ext = ext.loc[~overlap].reset_index(drop=True)
    Xe = build_features(ext["url"])
    ye = ext.loc[Xe.index, "y"]
    print(f"External after featurisation: {len(Xe):,} rows | phishing rate {ye.mean():.3f}")

    # The scheme must be present in both datasets, otherwise https_flag only measures how the CSV was written.
    sch_c = df[url_col].map(has_scheme).mean()
    sch_e = ext["url"].map(has_scheme).mean()
    print(f"URLs carrying an explicit scheme: CompPhish {sch_c:.1%} | external {sch_e:.1%}")
    if min(sch_c, sch_e) < 0.95:
        print("[warn] scheme missing in one dataset -> dropping https_flag from the shared feature space")
        for X in (Xc_tr, Xc_te, Xe):
            X.drop(columns=["https_flag"], inplace=True)
    cols = list(Xc_tr.columns)
    Xe = Xe[cols]

    drift_report(Xc_tr, stratified_cap(Xe, ye, 50000)[0], out_dir)

    # --- Models --------------------------------------------------------------------------------
    tune_path = stage_dir("tuning_dir", args.quick) / "tuning_results.csv"
    tune_df = pd.read_csv(tune_path) if tune_path.exists() else None
    if tune_df is None:
        print(f"[warn] {tune_path} not found -> using default hyper-parameters")
    args.ens_method, names = load_winner(args.quick)       # only the winning ensemble and its base models
    print(f"Winning ensemble from b_ensemble.py: {args.ens_method} of {names}")

    # --- Forward: train CompPhish -> test CompPhish (in-domain) + external --------------------
    Xe_test, ye_test = stratified_cap(Xe, ye, args.ext_test_cap)
    tests = {"in_domain": (Xc_te, yc_te), "external": (Xe_test, ye_test)}
    res_f, shift_f, out_f = run_direction("CompPhish -> External", Xc_tr, yc_tr, tests, names, tune_df, args)
    all_res, all_shift = [res_f], [shift_f]
    best = res_f[res_f["Eval"] == "in_domain"].sort_values("PR_AUC", ascending=False)["Model"].iloc[0]  # chosen in-domain only
    plot_score_shift(out_f, best, out_dir / "transfer_score_shift.png", "Score distributions (CompPhish -> External)")

    # --- Optional reverse direction ------------------------------------------------------------
    if args.reverse:
        Xe_tr, Xe_ho, ye_tr, ye_ho = train_test_split(Xe, ye, test_size=0.2, stratify=ye, random_state=RANDOM_SEED)
        Xe_tr, ye_tr = stratified_cap(Xe_tr, ye_tr, args.ext_train_cap)
        Xe_ho, ye_ho = stratified_cap(Xe_ho, ye_ho, args.ext_test_cap)
        tests_r = {"in_domain": (Xe_ho, ye_ho), "external": (Xc_te, yc_te)}
        res_r, shift_r, _ = run_direction("External -> CompPhish", Xe_tr, ye_tr, tests_r, names, tune_df, args)
        all_res.append(res_r)
        all_shift.append(shift_r)

    res, shift = pd.concat(all_res, ignore_index=True), pd.concat(all_shift, ignore_index=True)
    res.to_csv(out_dir / "transfer_results.csv", index=False)
    plot_metrics(res, out_dir / "transfer_metrics.png", "Transfer test: in-domain vs external (bars = seed mean, whiskers = 95% bootstrap CI)")

    # Everything below goes to the log only (no extra files).
    show = ["Direction", "Model", "Eval", "n", "Prevalence", "Threshold", "ROC_AUC", "ROC_AUC_seed_std", "PR_AUC",
            "TPR_at_1pct_FPR", "TPR_at_1pct_FPR_seed_std", "F1", "F1_seed_std", "Recall", "FPR", "FPR_seed_std"]
    print(f"\n{'=' * 70}\nTRANSFER RESULTS (mean over {len(get_seeds(args.quick))} seed(s); *_seed_std = spread across seeds)\n{'=' * 70}")
    print(res[show].round(4).to_string(index=False))
    print("\nDROP (external - in-domain; CI excludes 0 = the drop is larger than resampling noise):")
    print(shift[["Direction", "Model", "Metric", "In_domain", "External", "Delta", "CI_low", "CI_high", "CI_excludes_0"]]
          .round(4).to_string(index=False))
    print("\nORACLE-F1 THRESHOLD ON THE EXTERNAL SET (diagnostic only; compare with F1 at the locked threshold):")
    print(res[res["Eval"] == "external"][["Direction", "Model", "Threshold", "F1", "Oracle_thr", "Oracle_F1", "Oracle_FPR"]]
          .round(4).to_string(index=False))
    print(f"\nOutputs: transfer_results.csv, transfer_metrics.png, transfer_score_shift.png and logs/ in {out_dir.resolve()}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Cross-dataset robustness (transfer) test: full run or --quick.")
    p.add_argument("--quick", action="store_true", help="read the *_quick artifacts, forward direction only, one seed, fewer bootstraps")
    p.add_argument("--reverse", action="store_true",
                   help="also train on the external set (capped at EXT_TRAIN_CAP rows) and test on the CompPhish test split; "
                        "ignored with --quick")
    a = p.parse_args(argv)
    quick = a.quick
    if a.reverse and quick:
        print("[note] --reverse is ignored with --quick (quick runs are forward-only).")
    if not EXTERNAL_PATH:
        sys.exit("No external dataset path configured.")
    return argparse.Namespace(
        quick=quick, external=EXTERNAL_PATH, ext_url_col=EXT_URL_COL, ext_label_col=EXT_LABEL_COL,
        ext_legit_value=EXT_LEGIT_VALUE, params="tuned" if USE_TUNED_PARAMS else "default",
        reverse=(a.reverse or RUN_REVERSE_IN_FULL) and not quick, n_boot=N_BOOT_QUICK if quick else N_BOOT_FULL,
        ext_test_cap=EXT_TEST_CAP, ext_train_cap=EXT_TRAIN_CAP,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = stage_dir("final_dir", args.quick) / "transfer"
    out_dir.mkdir(parents=True, exist_ok=True)
    with run_log(out_dir / "logs", "transfer_run"):
        print(f"External: {args.external} | params: {args.params} | reverse: {args.reverse} | quick: {args.quick}")
        try:
            run(args, out_dir)
        except Exception as exc:
            print(f"\n[error] transfer test failed: {type(exc).__name__}: {exc}")
            raise


if __name__ == "__main__":
    main()