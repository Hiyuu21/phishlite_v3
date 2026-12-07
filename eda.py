"""
eda.py - exploratory analysis of the deduplicated dataset: overview, class balance, binary flags,
single-feature ROC-AUC (leakage check) and redundant-feature clusters. Descriptive only.

Run:      python eda.py        (or: python main.py eda; no --quick option)
Requires: requirements.txt; extra: scipy; optional: openpyxl for Data_Dictionary.xlsx
Outputs:  reports/eda/: class_balance.png, binary_rates_by_class.png, single_feature_auc.png,
          correlation_clustered.png, eda_run_<timestamp>.log
"""
from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import roc_auc_score

from load import CFG, DEFAULT_LABEL, ID_COLS, load_dataset

EDA_DIR = Path(CFG["paths"]["eda_dir"])
DICT_PATH = Path(CFG["paths"].get("data_dictionary", "./data/Data_Dictionary.xlsx"))

logger = logging.getLogger("eda")

# Built-in fallback mapping from Data_Dictionary.xlsx (case-insensitive keys)
_BUILTIN_CATEGORIES = {
    # Brand-jacking (F1-F5)
    "brand_subdomain": "Brand-jacking",
    "brand_substring_domain": "Brand-jacking",
    "brand_typo_dom": "Brand-jacking",
    "fake_tld": "Brand-jacking",
    "brand_in_path_query": "Brand-jacking",
    # URL-based (F6-F47)
    "dots_path": "URL-based",
    "url_more_than_mean": "URL-based",
    "domain_more_than_mean": "URL-based",
    "gibberish": "URL-based",
    "domain_length": "URL-based",
    "url_length": "URL-based",
    "url_contains_ip": "URL-based",
    "presence_of_url_shortner": "URL-based",
    "special_characters_count": "URL-based",
    "no_of_at": "URL-based",
    "no_of_comma": "URL-based",
    "no_of_dollar": "URL-based",
    "no_of_semicolon": "URL-based",
    "no_of_space": "URL-based",
    "no_of_ampersand": "URL-based",
    "no_of_dots": "URL-based",
    "no_of_equal": "URL-based",
    "no_of_percent": "URL-based",
    "no_of_underscore": "URL-based",
    "no_of_hyphen": "URL-based",
    "no_of_questionmark": "URL-based",
    "no_of_colon": "URL-based",
    "no_of_slashes_inpath": "URL-based",
    "has_asterisk": "URL-based",
    "has_or": "URL-based",
    "has_embedded_url": "URL-based",
    "uses_https": "URL-based",
    "num_query_params": "URL-based",
    "numeric_proportion": "URL-based",
    "url_entropy": "URL-based",
    "hostname_digit_ratio": "URL-based",
    "has_redirections": "URL-based",
    "has_punycode": "URL-based",
    "count_www": "URL-based",
    "count_com": "URL-based",
    "url_has_high_risk_extension": "URL-based",
    "has_explicit_port": "URL-based",
    "total_words_url": "URL-based",
    "average_length_of_words": "URL-based",
    "longest_word_length": "URL-based",
    "shortest_word_length": "URL-based",
    "presence_of_free_hosting": "URL-based",
    # Content-based (F48-F70)
    "no_of_forms": "Content-based",
    "no_of_images": "Content-based",
    "no_of_hyperlinks": "Content-based",
    "no_of_external_links": "Content-based",
    "no_of_internal_links": "Content-based",
    "no_of_null_links": "Content-based",
    "no_of_selfreference_links": "Content-based",
    "no_of_empty_links": "Content-based",
    "emptytoexternallinksratio": "Content-based",
    "risky_extensions_in_html": "Content-based",
    "presence_of_shorten_url_html": "Content-based",
    "hidden_elements_html": "Content-based",
    "script_loaded_from_ext_domain": "Content-based",
    "suspicious_inline_js": "Content-based",
    "is_footer_mismatch": "Content-based",
    "is_header_mismatch": "Content-based",
    "is_copyright_mismatch": "Content-based",
    "is_socials_mismatch": "Content-based",
    "is_favicon_mismatch": "Content-based",
    "has_missing_title": "Content-based",
    "title_mismatch_with_domain": "Content-based",
    "has_inline_event_handlers": "Content-based",
    "form_action_external": "Content-based",
}

DATASET_STAT_FEATURES = {"url_more_than_mean", "domain_more_than_mean"}

GROUP_ORDER = ["Brand-jacking", "URL-based", "Content-based", "Other"]
GROUP_COLORS = {
    "Brand-jacking": "#e45756",
    "URL-based": "#4c78a8",
    "Content-based": "#54a24b",
    "Other": "#999999",
}


def setup_run_logger(out_dir: Path) -> tuple[Path, logging.FileHandler]:
    """Create a fresh per-run log file and mirror output to stdout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = out_dir / f"eda_run_{timestamp}.log"

    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info(f"EDA Run Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Dataset Path      : {Path(CFG['paths']['dataset']).resolve()}")
    logger.info(f"Output Directory  : {out_dir.resolve()}")
    return log_path, file_handler


def _load_category_map() -> dict[str, str]:
    """Load feature -> Category mapping from Data_Dictionary.xlsx, falling back to built-in map."""
    cat_map = dict(_BUILTIN_CATEGORIES)
    if DICT_PATH.exists():
        dd = pd.read_excel(DICT_PATH)
        if {"Feature Name", "Category"}.issubset(dd.columns):
            valid = dd.dropna(subset=["Feature Name", "Category"])
            for _, row in valid.iterrows():
                cat_map[str(row["Feature Name"]).strip().lower()] = str(row["Category"]).strip()
    return cat_map


CATEGORY_MAP = _load_category_map()


def feature_group(name: str) -> str:
    """Map a column name to its Data Dictionary category."""
    return CATEGORY_MAP.get(name.strip().lower(), "Other")


def section(title: str) -> None:
    logger.info(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


def numeric_features(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Return numeric feature columns only (excluding target and ID/metadata columns)."""
    exclude = {label, *ID_COLS}
    num = df.select_dtypes("number")
    return num.drop(columns=[c for c in exclude if c in num.columns], errors="ignore")


# --------------------------------------------------------------------------- #
# 1. Overview
# --------------------------------------------------------------------------- #
def overview(df: pd.DataFrame, label: str) -> None:
    section("1. OVERVIEW")
    X = numeric_features(df, label)
    logger.info(f"Total shape: {df.shape[0]:,} rows x {df.shape[1]} columns ({X.shape[1]} modeling features)")
    logger.info(f"Memory: {df.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    logger.info("\nDtypes (all columns):")
    logger.info(df.dtypes.value_counts().to_string())

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    logger.info("\nMissing values: %s", "none" if missing.empty else "")
    if not missing.empty:
        logger.info(pd.DataFrame({"count": missing, "pct": (missing / len(df) * 100).round(2)}).to_string())

    const_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    logger.info(f"\nConstant feature columns: {const_cols or 'none'}")

    dup_feat_rows = X.duplicated().sum()
    logger.info(f"Duplicate feature vectors (ignoring serial_number & url): {dup_feat_rows:,}")

    groups = pd.Series({c: feature_group(c) for c in X.columns})
    logger.info("\nFeatures per Data Dictionary category:")
    logger.info(groups.value_counts().reindex(GROUP_ORDER).dropna().astype(int).to_string())


# --------------------------------------------------------------------------- #
# 2. Class balance -> class_balance.png
# --------------------------------------------------------------------------- #
def class_balance(df: pd.DataFrame, label: str, out: Path) -> None:
    section("2. CLASS BALANCE")
    counts = df[label].value_counts().sort_index()
    pct = (counts / counts.sum() * 100).round(2)
    logger.info(pd.DataFrame({"count": counts, "pct": pct}).to_string())

    fig, ax = plt.subplots(figsize=(7, 5))
    counts.plot(kind="bar", ax=ax, color=["#4c78a8", "#e45756"][: len(counts)])
    ax.set_title("Class balance (0 = legitimate, 1 = phishing)")
    ax.set_xlabel(label)
    ax.set_ylabel("Count")
    for idx, val in enumerate(counts):
        ax.text(idx, val + len(df) * 0.01, f"{val:,} ({pct.iloc[idx]}%)", ha="center", fontsize=9)
    ax.set_ylim(0, counts.max() * 1.12)
    plt.xticks(rotation=0)
    fig.tight_layout()
    fig.savefig(out / "class_balance.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 3. Binary flags (0/1) & value-range audit -> binary_rates_by_class.png
# --------------------------------------------------------------------------- #
def binary_and_range_audit(df: pd.DataFrame, label: str, out: Path, top_n: int = 16) -> None:
    section("3. BINARY FLAGS (0/1) & RANGE AUDIT")
    X = numeric_features(df, label)
    y = df[label]

    neg_cols = [c for c in X.columns if (X[c] < 0).any()]
    logger.info(f"Columns with negative (<0) values: {neg_cols or 'none'}")

    bin_cols = [c for c in X.columns if set(X[c].dropna().unique()).issubset({0, 1})]
    cont_cols = [c for c in X.columns if c not in bin_cols]
    logger.info(f"Feature breakdown: {len(bin_cols)} Boolean (0/1) | {len(cont_cols)} Count / Continuous")

    if not bin_cols:
        return

    legit_mask = y == 0
    phish_mask = y == 1
    rows = []
    for c in bin_cols:
        p_legit = X.loc[legit_mask, c].mean()
        p_phish = X.loc[phish_mask, c].mean()
        rows.append({
            "feature": c,
            "category": feature_group(c),
            "overall_pct_1": round(X[c].mean() * 100, 2),
            "legit_rate_1": round(p_legit, 4),
            "phish_rate_1": round(p_phish, 4),
            "abs_diff": round(abs(p_phish - p_legit), 4),
        })

    bin_df = pd.DataFrame(rows).set_index("feature").sort_values("abs_diff", ascending=False)
    logger.info("\nAll Boolean (0/1) features ranked by class activation rate difference:")
    logger.info(bin_df.to_string())

    plot_df = bin_df.head(top_n)[::-1]
    y_pos = np.arange(len(plot_df))
    height = 0.38

    fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(plot_df) + 1.8))
    ax.barh(y_pos - height / 2, plot_df["legit_rate_1"], height, label="Legitimate (0)", color="#4c78a8")
    ax.barh(y_pos + height / 2, plot_df["phish_rate_1"], height, label="Phishing (1)", color="#e45756")
    ax.set_yticks(y_pos, plot_df.index, fontsize=8)
    ax.set_xlabel("Share of rows where feature == 1")
    ax.set_title(f"Top {len(plot_df)} Boolean features: activation rate by class")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "binary_rates_by_class.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 4. Single-feature separation (ROC-AUC) -> single_feature_auc.png
# --------------------------------------------------------------------------- #
def single_feature_auc(df: pd.DataFrame, label: str, out: Path,
                       leak_threshold: float = 0.95, top_n: int = 25) -> pd.Series:
    """Oriented AUC per feature: 0.5 = no signal, 1.0 = perfect single-feature separator."""
    section("4. SINGLE-FEATURE SEPARATION (ROC-AUC)")
    X = numeric_features(df, label)
    y = df[label]

    raw = pd.Series({c: roc_auc_score(y, X[c]) for c in X.columns})
    auc = np.maximum(raw, 1 - raw).sort_values(ascending=False)

    suspicious = auc[auc > leak_threshold]
    if suspicious.empty:
        logger.info(f"Leakage check: No single feature above AUC {leak_threshold}.")
    else:
        logger.info(f"[!] Leakage check: {len(suspicious)} feature(s) above AUC {leak_threshold}: "
                    f"{list(suspicious.index)}")

    present_stat_feats = sorted(DATASET_STAT_FEATURES.intersection(X.columns))
    if present_stat_feats:
        logger.info(f"[!] Note: {present_stat_feats} use dataset-level phishing mean thresholds per "
                    "Data_Dictionary.xlsx (F7, F8); load.py drops them from X because of this.")

    grp = pd.DataFrame({"auc": auc, "category": [feature_group(c) for c in auc.index]})
    summary = grp.groupby("category")["auc"].agg(n_features="count", mean_auc="mean", max_auc="max")
    summary["best_feature"] = (
        grp.loc[grp.groupby("category")["auc"].idxmax()]
        .reset_index()
        .set_index("category")["index"]
    )
    summary = summary.reindex([g for g in GROUP_ORDER if g in summary.index])
    logger.info("\nSignal per Data Dictionary category:")
    logger.info(summary.round(4).to_string())

    logger.info("\nFull single-feature ROC-AUC ranking:")
    full_auc_table = pd.DataFrame({
        "category": [feature_group(c) for c in auc.index],
        "oriented_auc": auc.round(4),
        "direction": ["higher -> phishing" if raw[c] >= 0.5 else "lower -> phishing" for c in auc.index],
    })
    logger.info(full_auc_table.to_string())

    top = auc.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.30 * len(top) + 1.6))
    ax.barh(top.index, top.values, color=[GROUP_COLORS[feature_group(c)] for c in top.index])
    ax.axvline(leak_threshold, color="k", ls="--", lw=0.8)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Single-feature ROC-AUC (0.5 = no signal)")
    ax.set_title(f"Top {len(top)} features by separation")
    present_groups = [g for g in GROUP_ORDER if g in set(grp["category"])]
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLORS[g]) for g in present_groups]
    ax.legend(handles, present_groups, fontsize=8, loc="lower right")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(out / "single_feature_auc.png", dpi=150)
    plt.close(fig)

    return auc


# --------------------------------------------------------------------------- #
# 5. Redundancy -> correlation_clustered.png
# --------------------------------------------------------------------------- #
def redundancy_analysis(df: pd.DataFrame, label: str, out: Path, cluster_corr: float = 0.90) -> None:
    section("5. REDUNDANT / HIGHLY CORRELATED FEATURES")
    X = numeric_features(df, label)
    X = X.loc[:, X.nunique() > 1]
    if X.shape[1] < 2:
        logger.info("Not enough varying numeric features.")
        return

    corr = X.corr(method="spearman").abs().fillna(0.0)
    values = corr.to_numpy()

    iu = np.triu_indices_from(values, k=1)
    pair_vals = pd.Series(
        values[iu],
        index=pd.MultiIndex.from_arrays([corr.index[iu[0]], corr.columns[iu[1]]]),
    )
    high = pair_vals[pair_vals > cluster_corr].sort_values(ascending=False)
    logger.info(f"{len(high)} feature pairs with |Spearman| > {cluster_corr}")
    if not high.empty:
        logger.info(high.round(4).to_string())

    dist = 1 - values
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="average")
    order = leaves_list(link)

    labels = fcluster(link, t=1 - cluster_corr, criterion="distance")
    clusters = pd.Series(corr.index, index=labels).groupby(level=0).apply(list)
    multi = [c for c in clusters if len(c) > 1]
    logger.info(f"\n{len(multi)} redundancy clusters (|r| > {cluster_corr}); "
                f"keeping one feature per cluster would drop {sum(len(c) - 1 for c in multi)} columns:")
    for idx, c in enumerate(sorted(multi, key=len, reverse=True), start=1):
        logger.info(f"  Cluster {idx:02d} [{len(c)}]: {', '.join(c)}")

    ordered = corr.index[order]
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(corr.loc[ordered, ordered].to_numpy(), cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(ordered)), ordered, rotation=90, fontsize=5)
    ax.set_yticks(range(len(ordered)), ordered, fontsize=5)
    fig.colorbar(im, ax=ax, fraction=0.03, label="|Spearman correlation|")
    ax.set_title("Clustered feature correlation (bright blocks = redundant groups)")
    fig.tight_layout()
    fig.savefig(out / "correlation_clustered.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 6. Metadata / non-numeric columns (serial_number & url)
# --------------------------------------------------------------------------- #
def metadata_summary(df: pd.DataFrame) -> None:
    section("6. IDENTIFIER & TEXT METADATA COLUMNS")
    meta_cols = [c for c in ID_COLS if c in df.columns]
    if not meta_cols:
        logger.info("None.")
        return
    for col in meta_cols:
        sample = df[col].dropna()
        example = repr(sample.iloc[0] if not sample.empty else "No valid values")
        logger.info(f"{col}: {df[col].nunique():,} unique / {len(df):,} rows | e.g. {example}"[:140])


def run_eda() -> None:
    log_path, file_handler = setup_run_logger(EDA_DIR)
    try:
        df = load_dataset()
        label = DEFAULT_LABEL

        overview(df, label)
        class_balance(df, label, EDA_DIR)
        binary_and_range_audit(df, label, EDA_DIR)
        single_feature_auc(df, label, EDA_DIR)
        redundancy_analysis(df, label, EDA_DIR)
        metadata_summary(df)

        section("RUN COMPLETE")
        logger.info(f"Log saved to   : {log_path.resolve()}")
        logger.info(f"Charts saved to: {EDA_DIR.resolve()}")
    finally:
        file_handler.flush()
        file_handler.close()
        logger.removeHandler(file_handler)


if __name__ == "__main__":
    run_eda()