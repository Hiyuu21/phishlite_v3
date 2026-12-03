"""
app.py - PhishLite 4-screen warm-minimalist Streamlit UI (70-feature URL + HTML Content dataset).

Run directly or via Option [a] in `python main.py`:
    streamlit run app.py

Quick Mode scores a typed URL with the deployable URL-only model (features from url_features.py, no page fetch).
Full Mode scores a held-out test record with the ensemble, using URL-based + Brand-jacking + Content-based features.
Run `python check_extractor.py` once: the app then replaces any URL feature the extractor cannot reproduce
(vs the dataset's own columns) with its training median instead of a possibly wrong value.
"""
from __future__ import annotations

import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Keep these imports so joblib can unpickle custom wrappers from b_ensemble / b_tuning
from b_ensemble import EnsembleModel  # noqa: F401
from b_tuning import MLPSklearn, TabNetSklearn  # noqa: F401
from load import CFG, DEFAULT_LABEL
from url_features import APPROX_FEATURES, extract_url_features  # noqa: F401

BUNDLE_PATH = Path(CFG["paths"]["artifacts_dir"]) / "models.joblib"
FINAL_DIR = Path(CFG["paths"]["final_dir"])
EXTRACTOR_CHECK = FINAL_DIR / "extractor_check.csv"
RELIABLE_MIN = 0.95          # keep in sync with check_extractor.py

PAGES = ["URL Scanner", "Scan Result", "AI Explanation", "Model Info"]
QUICK_MODE = "Quick Mode (Live URL)"

FEATURE_LABELS = {
    # Brand-jacking
    "brand_subdomain": "Brand Name in Subdomain",
    "brand_substring_domain": "Brand Name Inside Domain",
    "brand_typo_dom": "Misspelled Brand Domain",
    "fake_tld": "Fake TLD in Subdomain",
    "brand_in_path_query": "Brand Name in Path / Query",
    # URL-based
    "dots_path": "Dots in Path",
    "gibberish": "Gibberish Domain Name",
    "domain_length": "Domain Length",
    "url_length": "Total URL Length",
    "url_contains_ip": "Raw IP Address as Host",
    "presence_of_url_shortner": "URL Shortener",
    "special_characters_count": "Special Characters",
    "no_of_at": "@ Symbols", "no_of_comma": "Commas", "no_of_dollar": "Dollar Signs",
    "no_of_semicolon": "Semicolons", "no_of_space": "Spaces", "no_of_ampersand": "Ampersands",
    "no_of_dots": "Dots in URL", "no_of_equal": "Equals Signs", "no_of_percent": "Percent Signs",
    "no_of_underscore": "Underscores", "no_of_hyphen": "Hyphens", "no_of_questionmark": "Question Marks",
    "no_of_colon": "Colons", "no_of_slashes_inpath": "Slashes in Path",
    "has_asterisk": "Asterisk in URL", "has_or": "'or' Operator in URL",
    "has_embedded_url": "Embedded URL", "uses_https": "Uses HTTPS",
    "num_query_params": "Query Parameter Count", "numeric_proportion": "Digit Share of URL",
    "url_entropy": "URL Randomness (Entropy)", "hostname_digit_ratio": "Digit Share of Hostname",
    "has_redirections": "Redirection in URL", "has_punycode": "Punycode (xn--) Host",
    "count_www": "'www' Occurrences", "count_com": "'com' Occurrences",
    "url_has_high_risk_extension": "High-Risk File Extension", "has_explicit_port": "Explicit Port",
    "total_words_url": "Words in URL", "average_length_of_words": "Average Word Length",
    "longest_word_length": "Longest Word Length", "shortest_word_length": "Shortest Word Length",
    "presence_of_free_hosting": "Free Hosting Service",
    # Content-based (Full Mode only)
    "no_of_forms": "Forms on Page", "no_of_images": "Images on Page", "no_of_hyperlinks": "Hyperlinks",
    "no_of_external_links": "External Links", "no_of_internal_links": "Internal Links",
    "no_of_null_links": "Null Links", "no_of_selfreference_links": "Self-Referencing Links",
    "no_of_empty_links": "Empty Links", "emptytoexternallinksratio": "Empty-to-External Link Ratio",
    "risky_extensions_in_html": "Risky File Links in HTML", "presence_of_shorten_url_html": "Shortened URLs in HTML",
    "hidden_elements_html": "Hidden Page Elements", "script_loaded_from_ext_domain": "Scripts From External Domain",
    "suspicious_inline_js": "Suspicious Inline JavaScript", "is_footer_mismatch": "Footer Brand Mismatch",
    "is_header_mismatch": "Header Brand Mismatch", "is_copyright_mismatch": "Copyright Brand Mismatch",
    "is_socials_mismatch": "Social Links Mismatch", "is_favicon_mismatch": "Favicon Mismatch",
    "has_missing_title": "Missing Page Title", "title_mismatch_with_domain": "Title / Domain Mismatch",
    "has_inline_event_handlers": "Inline Event Handlers", "form_action_external": "Form Posts to External Site",
}


def pretty_feature(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " ").title())


# --------------------------------------------------------------------------- #
# Cached bundle & SHAP explainers
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_bundle():
    if not BUNDLE_PATH.exists():
        return None
    return joblib.load(BUNDLE_PATH)


def _get_tree_pipeline(model_obj):
    """Extract a tree-based pipeline (LightGBM or CatBoost) for fast TreeExplainer; (None, None) otherwise."""
    if hasattr(model_obj, "base_names") and hasattr(model_obj, "base_models"):
        for name, m in zip(model_obj.base_names, model_obj.base_models):
            if name in {"LightGBM", "CatBoost"} and hasattr(m, "steps"):
                return name, m
    if hasattr(model_obj, "steps"):
        kind = type(model_obj.steps[-1][1]).__name__
        if kind == "LGBMClassifier":
            return "LightGBM", model_obj
        if kind == "CatBoostClassifier":
            return "CatBoost", model_obj
    return None, None


@st.cache_resource
def _get_shap_explainer(_estimator):
    import shap
    return shap.TreeExplainer(_estimator)


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def occlusion_contributions(model_obj, X_row: pd.DataFrame) -> list[tuple[str, float, float]]:
    """Model-agnostic local attribution: log-odds change when one feature is replaced by its training median."""
    base = _logit(model_obj.predict_proba(X_row)[:, 1][0])
    variants = []
    for col in X_row.columns:
        v = X_row.copy()
        v[col] = FEATURE_DEFAULTS.get(col, 0)
        variants.append(v)
    probs = model_obj.predict_proba(pd.concat(variants, ignore_index=True))[:, 1]
    raw = X_row.iloc[0].to_dict()
    pairs = [(c, base - _logit(p), float(raw[c])) for c, p in zip(X_row.columns, probs)]
    pairs.sort(key=lambda t: abs(t[1]), reverse=True)
    return pairs[:6]


def compute_local_contributions(model_obj, X_row: pd.DataFrame) -> tuple[list[tuple[str, float, float]], str]:
    """Return top-6 (feature_name, contribution, raw_value) for a single row."""
    feat_names = list(X_row.columns)
    raw_vals = X_row.iloc[0].to_dict()
    tree_name, pipe = _get_tree_pipeline(model_obj)

    if pipe is not None:
        try:
            estimator = pipe.steps[-1][1]
            X_trans = pipe[:-1].transform(X_row) if len(pipe.steps) > 1 else X_row.to_numpy()
            if hasattr(X_trans, "toarray"):
                X_trans = X_trans.toarray()
            sv = _get_shap_explainer(estimator).shap_values(X_trans)
            if isinstance(sv, list):
                vals = np.asarray(sv[1][0], dtype=float)
            else:
                arr = np.asarray(sv, dtype=float)
                vals = arr[0, :, 1] if arr.ndim == 3 else arr[0]
            pairs = [(feat_names[i], float(vals[i]), float(raw_vals[feat_names[i]]))
                     for i in range(min(len(feat_names), len(vals)))]
            pairs.sort(key=lambda t: abs(t[1]), reverse=True)
            return pairs[:6], f"SHAP TreeExplainer on the {tree_name} model (log-odds impact)"
        except Exception:
            pass   # shap missing or incompatible -> occlusion fallback below

    try:
        return occlusion_contributions(model_obj, X_row), "Occlusion: log-odds change when a feature is set to its training median"
    except Exception:
        return [], "Unavailable"


# --------------------------------------------------------------------------- #
# Page Config & Warm-Minimalist CSS (matching Figma layout)
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="PhishLite — URL Phishing Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    :root {
        --bg: #F8F7F4;
        --card: #FFFFFF;
        --border: #E8E4DC;
        --ink: #22201E;
        --muted: #7D7872;
        --terra: #9E5647;
        --amber: #9C7A4C;
        --sage: #7A9480;
        --cream: #FAF6EE;
        --cream-border: #E8DFC8;
        --charcoal: #2B2927;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: var(--bg) !important;
        color: var(--ink) !important;
    }

    /* Hide Streamlit default chrome */
    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
    .block-container {
        max-width: 980px !important;
        padding-top: 1.1rem !important;
        padding-bottom: 3rem !important;
    }

    /* Top brand bar */
    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 0.9rem;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid var(--border);
    }
    .brand-wrap { display: flex; align-items: center; gap: 0.7rem; }
    .brand-mark {
        width: 34px; height: 34px; border-radius: 9px;
        background: var(--charcoal); color: #FFF;
        display: flex; align-items: center; justify-content: center;
        font-weight: 700; font-size: 0.95rem; letter-spacing: -0.02em;
    }
    .brand-title { font-size: 0.95rem; font-weight: 700; color: var(--ink); line-height: 1.15; }
    .brand-sub { font-size: 0.62rem; letter-spacing: 0.12em; color: var(--muted); text-transform: uppercase; }
    .version-pill {
        font-size: 0.75rem; color: var(--muted); font-weight: 500;
        display: flex; align-items: center; gap: 0.4rem;
    }
    .version-dot {
        width: 7px; height: 7px; border-radius: 50%; background: var(--sage); display: inline-block;
    }

    /* Eyebrow & headings */
    .eyebrow {
        font-size: 0.68rem; font-weight: 600; letter-spacing: 0.14em;
        color: var(--terra); text-transform: uppercase; margin: 1.4rem 0 0.35rem 0;
    }
    .page-title {
        font-size: 2.15rem; font-weight: 600; letter-spacing: -0.03em;
        color: var(--ink); margin: 0 0 0.35rem 0; line-height: 1.15;
    }
    .page-sub {
        font-size: 0.92rem; color: var(--muted); margin: 0 0 1.4rem 0; line-height: 1.5;
    }

    /* Cards via st.container(border=True) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 14px !important;
        padding: 1.1rem 1.35rem !important;
        box-shadow: 0 1px 2px rgba(34, 32, 30, 0.03) !important;
        margin-bottom: 1rem !important;
    }

    /* Numbered section header inside cards */
    .sec-head { display: flex; align-items: flex-start; gap: 0.75rem; margin-bottom: 0.9rem; }
    .sec-num {
        width: 24px; height: 24px; border-radius: 50%;
        background: #F1EFEA; color: var(--muted);
        font-size: 0.7rem; font-weight: 600;
        display: inline-flex; align-items: center; justify-content: center;
        flex-shrink: 0; margin-top: 2px;
    }
    .sec-title { font-size: 0.98rem; font-weight: 600; color: var(--ink); line-height: 1.25; }
    .sec-desc { font-size: 0.8rem; color: var(--muted); margin-top: 0.15rem; }

    /* Buttons */
    .stButton > button {
        border-radius: 9px !important;
        font-weight: 500 !important;
        font-size: 0.84rem !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button[kind="primary"] {
        background-color: var(--charcoal) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--charcoal) !important;
        padding: 0.55rem 1.25rem !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #3D3A37 !important;
        border-color: #3D3A37 !important;
    }
    .stButton > button[kind="secondary"] {
        background-color: transparent !important;
        color: var(--muted) !important;
        border: 1px solid transparent !important;
    }
    .stButton > button[kind="secondary"]:hover {
        background-color: #EFECE6 !important;
        color: var(--ink) !important;
    }

    /* Inputs & file uploader */
    .stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
        background-color: #FCFBF9 !important;
        border: 1px solid var(--border) !important;
        border-radius: 9px !important;
        color: var(--ink) !important;
    }
    div[data-testid="stFileUploaderDropzone"] {
        background-color: #FAF9F6 !important;
        border: 1.5px dashed #D8D3C8 !important;
        border-radius: 14px !important;
        padding: 1.4rem !important;
    }

    /* Risk result hero */
    .hero-wrap { text-align: center; padding: 1.8rem 0 0.8rem 0; }
    .hero-icon {
        width: 48px; height: 48px; border-radius: 50%;
        border: 1px solid var(--border); background: #FFFFFF;
        display: inline-flex; align-items: center; justify-content: center;
        color: var(--terra); font-size: 1.15rem; margin-bottom: 1rem;
    }
    .hero-eyebrow {
        font-size: 0.7rem; letter-spacing: 0.16em; color: var(--muted);
        text-transform: uppercase; font-weight: 600;
    }
    .hero-score {
        font-size: 3.4rem; font-weight: 600; letter-spacing: -0.04em;
        margin: 0.35rem 0 0.3rem 0; line-height: 1.05;
    }
    .hero-sub { font-size: 0.9rem; color: var(--muted); margin-bottom: 1.6rem; }

    /* 3-zone risk meter */
    .meter-wrap { max-width: 560px; margin: 0 auto 1.5rem auto; }
    .meter-track {
        position: relative; display: grid; grid-template-columns: 1fr 1fr 1fr;
        gap: 6px; height: 9px;
    }
    .meter-seg { border-radius: 99px; height: 9px; }
    .meter-marker {
        position: absolute; top: -4px; width: 3px; height: 17px;
        background: var(--charcoal); border-radius: 2px;
        transform: translateX(-50%);
    }
    .meter-labels {
        display: flex; justify-content: space-between;
        font-size: 0.74rem; color: var(--muted); margin-top: 0.45rem;
    }

    /* Warm callout note */
    .cream-note {
        max-width: 560px; margin: 0 auto 1.6rem auto;
        background: var(--cream); border: 1px solid var(--cream-border);
        border-radius: 10px; padding: 0.8rem 1.05rem;
        font-size: 0.81rem; color: #7C6643; text-align: left;
    }

    /* Diverging SHAP bars */
    .shap-row {
        display: grid; grid-template-columns: 185px 1fr;
        align-items: center; gap: 1rem; margin: 0.72rem 0;
    }
    .shap-label { font-size: 0.84rem; color: var(--ink); font-weight: 500; }
    .shap-sub { font-size: 0.72rem; color: var(--muted); }
    .shap-track {
        display: grid; grid-template-columns: 1fr 2px 1fr;
        align-items: center; height: 24px;
    }
    .shap-left { display: flex; justify-content: flex-end; align-items: center; gap: 6px; padding-right: 4px; }
    .shap-right { display: flex; justify-content: flex-start; align-items: center; gap: 6px; padding-left: 4px; }
    .shap-axis { width: 1.5px; height: 28px; background: #D8D3C8; }
    .shap-bar-pos { height: 18px; background: var(--terra); border-radius: 0 4px 4px 0; }
    .shap-bar-neg { height: 18px; background: var(--sage); border-radius: 4px 0 0 4px; }
    .shap-val-pos { font-size: 0.76rem; color: var(--terra); font-weight: 600; }
    .shap-val-neg { font-size: 0.76rem; color: #5E7864; font-weight: 600; }

    /* Actionable step rows */
    .step-row {
        display: flex; align-items: center; justify-content: space-between;
        padding: 0.85rem 0; border-top: 1px solid #F0EDE7;
    }
    .step-row:first-child { border-top: none; padding-top: 0.2rem; }
    .step-left { display: flex; align-items: center; gap: 0.85rem; }
    .step-check {
        width: 26px; height: 26px; border-radius: 50%;
        background: #EEF3EF; color: #5E7864; font-size: 0.75rem; font-weight: 700;
        display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    }
    .step-title { font-size: 0.88rem; font-weight: 600; color: var(--ink); }
    .step-sub { font-size: 0.77rem; color: var(--muted); }
    .step-idx { font-size: 0.76rem; color: #B4AEA6; font-weight: 600; }

    /* KPI cards */
    .kpi-card {
        background: var(--card); border: 1px solid var(--border);
        border-radius: 14px; padding: 1.15rem 1.25rem;
    }
    .kpi-label { font-size: 0.78rem; color: var(--muted); font-weight: 500; }
    .kpi-value { font-size: 1.95rem; font-weight: 600; color: var(--ink); margin: 0.3rem 0 0.25rem 0; letter-spacing: -0.03em; }
    .kpi-foot { font-size: 0.74rem; color: var(--muted); }

    /* Governance metric rows */
    .gov-row {
        display: flex; justify-content: space-between; align-items: baseline;
        padding: 0.7rem 0; border-bottom: 1px solid #F0EDE7;
    }
    .gov-key { font-size: 0.82rem; color: var(--muted); }
    .gov-val { font-size: 1.1rem; font-weight: 600; color: var(--ink); }
    .gov-callout {
        background: #F6F4EF; border-radius: 10px; padding: 0.9rem 1rem; margin-top: 1rem;
    }

    /* Footer */
    .app-footer {
        display: flex; justify-content: space-between; align-items: center;
        border-top: 1px solid var(--border); margin-top: 2.5rem; padding-top: 0.9rem;
        font-size: 0.74rem; color: var(--muted);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Session state initialization
# --------------------------------------------------------------------------- #
if "page" not in st.session_state:
    st.session_state["page"] = "URL Scanner"
if "last_scan" not in st.session_state:
    st.session_state["last_scan"] = None


def go_to(page_name: str) -> None:
    st.session_state["page"] = page_name
    st.rerun()


# --------------------------------------------------------------------------- #
# Load artifacts
# --------------------------------------------------------------------------- #
bundle = load_bundle()
if bundle is None or "url_only_model" not in bundle:
    st.error(
        f"`{BUNDLE_PATH}` is missing or incomplete. Run `python main.py` "
        "(Options `6` and `7`, or Option `8` for Full Part B) first."
    )
    st.stop()

meta: dict = bundle["meta"]
url_meta: dict = bundle["url_only_meta"]
url_model = bundle["url_only_model"]
ensemble = bundle["ensemble"]
test_sample: pd.DataFrame = bundle["test_sample"]

FULL_MODE = f"Full Mode ({len(meta['feature_names'])}-Feature Sample)"
# Neutral value for any feature the extractor cannot supply: median of the held-out sample.
FEATURE_DEFAULTS: dict[str, float] = test_sample[meta["feature_names"]].median().to_dict()


def _load_unreliable_features() -> tuple[set[str], bool]:
    """Features the extractor does not reproduce (from check_extractor.py); second value = report exists."""
    if not EXTRACTOR_CHECK.exists():
        return set(), False
    chk = pd.read_csv(EXTRACTOR_CHECK)
    if "reliable" in chk.columns:   # written by check_extractor.py (exact match AND correlation on rare flags)
        bad = chk[chk["in_dataset"] & ~chk["reliable"].astype(bool)]["feature"]
    else:                           # older report: exact match only
        bad = chk[chk["in_dataset"] & (chk["exact_match"] < RELIABLE_MIN)]["feature"]
    return set(bad), True


UNRELIABLE, EXTRACTOR_VALIDATED = _load_unreliable_features()


def url_row(feats: dict) -> pd.DataFrame:
    """One-row frame for the URL-only model: extracted value, or the median when the extractor is unreliable."""
    cols = url_meta["feature_names"]
    vals = [FEATURE_DEFAULTS.get(c, 0) if (c in UNRELIABLE or c not in feats) else feats[c] for c in cols]
    return pd.DataFrame([vals], columns=cols)


def metric_value(row, name: str) -> str:
    """Display value for a snapshot metric; '—' if the feature is not in the final feature set."""
    try:
        return f"{float(row[name]):g}"
    except (KeyError, TypeError, ValueError):
        return "—"


# --------------------------------------------------------------------------- #
# Top Header + 5-Pill Navigation Bar
# --------------------------------------------------------------------------- #
ens_label = f"{meta['ensemble_method'].title()} v1.0"
st.markdown(
    f"""
    <div class="topbar">
        <div class="brand-wrap">
            <div class="brand-mark">PL</div>
            <div>
                <div class="brand-title">PhishLite</div>
                <div class="brand-sub">URL Phishing Intelligence</div>
            </div>
        </div>
        <div class="version-pill"><span class="version-dot"></span> {html.escape(ens_label)}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_cols = st.columns(len(PAGES))
for col, p in zip(nav_cols, PAGES):
    is_active = st.session_state["page"] == p
    if col.button(
        p,
        key=f"nav_{p}",
        type="primary" if is_active else "secondary",
        use_container_width=True,
    ):
        go_to(p)


# --------------------------------------------------------------------------- #
# SCREEN 1: URL Scanner (Patient Intake layout)
# --------------------------------------------------------------------------- #
def render_scanner() -> None:
    st.markdown('<div class="eyebrow">PhishLite Screening</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">URL Scanner</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Enter a URL or inspect a held-out full-feature sample to generate a calibrated phishing risk estimate.</div>',
        unsafe_allow_html=True,
    )

    mode = st.segmented_control(
        "Scan Mode",
        options=[QUICK_MODE, FULL_MODE],
        default=QUICK_MODE,
        label_visibility="collapsed",
    )
    if mode is None:
        mode = QUICK_MODE

    if mode == QUICK_MODE:
        presets = {
            "Custom URL": "",
            "Legitimate — IEEE": "https://www.ieee.org",
            "Legitimate — GitHub": "https://github.com/scikit-learn/scikit-learn",
            "Suspicious — Login Redirect": "http://secure-login-verify.example-account.com/auth/update/confirm.php?user=12345&redirect=paypal.com",
            "Suspicious — Raw IP Path": "http://192.168.45.12/webscr/login/account-verify.html?session=9981",
        }

        with st.container(border=True):
            st.markdown(
                """
                <div class="sec-head">
                    <span class="sec-num">01</span>
                    <div>
                        <div class="sec-title">Target URL</div>
                        <div class="sec-desc">No page fetch, DNS or WHOIS — scored locally from the URL string alone.</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            c_pre, c_url = st.columns([1.1, 2.4])
            preset = c_pre.selectbox("Preset example", list(presets.keys()))
            raw_url = c_url.text_input(
                "URL to inspect",
                value=presets[preset],
                placeholder="https://example.com/login",
            )

        preview_feats = extract_url_features(raw_url) if raw_url.strip() else None

        with st.container(border=True):
            st.markdown(
                """
                <div class="sec-head">
                    <span class="sec-num">02</span>
                    <div>
                        <div class="sec-title">Lexical Structure Preview</div>
                        <div class="sec-desc">Automatically parsed URL components fed into the deployable URL-only model.</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("URL Length", preview_feats["url_length"] if preview_feats else "—")
            m2.metric("Domain Length", preview_feats["domain_length"] if preview_feats else "—")
            m3.metric("Special Characters", preview_feats["special_characters_count"] if preview_feats else "—")
            m4.metric("Query Parameters", preview_feats["num_query_params"] if preview_feats else "—")
            n_unreliable = len(UNRELIABLE & set(url_meta["feature_names"]))
            if not EXTRACTOR_VALIDATED:
                st.caption("Extractor not validated yet — run `python check_extractor.py` so unreliable features fall back to training medians.")
            elif n_unreliable:
                st.caption(f"{n_unreliable} URL feature(s) do not match the dataset definition and use training medians instead.")

        _, btn_col = st.columns([3.2, 1.2])
        if btn_col.button("Analyze URL  →", type="primary", use_container_width=True):
            if not raw_url.strip():
                st.warning("Enter a URL or select a preset example first.")
            else:
                feats = extract_url_features(raw_url)
                X_row = url_row(feats)
                prob = float(url_model.predict_proba(X_row)[:, 1][0])
                st.session_state["last_scan"] = {
                    "mode": "quick",
                    "target": raw_url.strip(),
                    "prob": prob,
                    "threshold": float(url_meta["threshold"]),
                    "X_row": X_row,
                    "raw_feats": feats,
                    "model_label": f"URL-Only {url_meta['model_name']} ({len(url_meta['feature_names'])} features)",
                    "true_label": None,
                    "indiv_probas": None,
                }
                go_to("Scan Result")

    else:
        with st.container(border=True):
            st.markdown(
                """
                <div class="sec-head">
                    <span class="sec-num">01</span>
                    <div>
                        <div class="sec-title">Held-Out Test Record</div>
                        <div class="sec-desc">Includes URL-based, brand-jacking and page-content (HTML) features recorded for this held-out record.</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            c_filt, c_idx = st.columns([1.2, 2.2])
            cls_filter = c_filt.selectbox("Filter class", ["All (100)", "Legitimate (0)", "Phishing (1)"])
            if cls_filter == "Legitimate (0)":
                valid_indices = test_sample.index[test_sample[DEFAULT_LABEL] == 0].tolist()
            elif cls_filter == "Phishing (1)":
                valid_indices = test_sample.index[test_sample[DEFAULT_LABEL] == 1].tolist()
            else:
                valid_indices = test_sample.index.tolist()

            pos = c_idx.slider("Select sample position", 0, len(valid_indices) - 1, 0)
            row_id = valid_indices[pos]
            row = test_sample.loc[row_id]

        with st.container(border=True):
            st.markdown(
                """
                <div class="sec-head">
                    <span class="sec-num">02</span>
                    <div>
                        <div class="sec-title">URL &amp; Page-Content Snapshot</div>
                        <div class="sec-desc">Key signals observed for this held-out test record.</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("URL Length", metric_value(row, "url_length"))
            s2.metric("Special Characters", metric_value(row, "special_characters_count"))
            s3.metric("Forms on Page", metric_value(row, "no_of_forms"))
            s4.metric("External Links", metric_value(row, "no_of_external_links"))

        _, btn_col = st.columns([3.2, 1.2])
        if btn_col.button("Analyze Record  →", type="primary", use_container_width=True):
            X_full_row = test_sample.loc[[row_id], meta["feature_names"]]
            prob = float(ensemble.predict_proba(X_full_row)[:, 1][0])
            indiv = {k: float(v[0]) for k, v in ensemble.individual_probas(X_full_row).items()}
            st.session_state["last_scan"] = {
                "mode": "full",
                "target": f"Held-Out Test Sample #{pos} (Dataset Row {row_id})",
                "prob": prob,
                "threshold": float(meta["ensemble_threshold"]),
                "X_row": X_full_row,
                "raw_feats": X_full_row.iloc[0].to_dict(),
                "model_label": f"{meta['ensemble_method'].title()} Ensemble ({', '.join(meta['ensemble_models'])})",
                "true_label": int(row[DEFAULT_LABEL]),
                "indiv_probas": indiv,
            }
            go_to("Scan Result")


# --------------------------------------------------------------------------- #
# SCREEN 2: Scan Result (Risk Result layout)
# --------------------------------------------------------------------------- #
def render_result() -> None:
    scan = st.session_state.get("last_scan")
    if scan is None:
        st.markdown('<div class="eyebrow">Calibrated Risk Estimate</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-title">No scan run yet</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-sub">Run a URL or test record from the URL Scanner screen first.</div>', unsafe_allow_html=True)
        if st.button("Go to URL Scanner  →", type="primary"):
            go_to("URL Scanner")
        return

    prob = scan["prob"]
    thresh = scan["threshold"]
    pct = prob * 100.0

    if prob >= thresh:
        tier, tier_color, icon = "High Risk", "#9E5647", "!"
    elif prob >= thresh * 0.55:
        tier, tier_color, icon = "Suspicious", "#9C7A4C", "?"
    else:
        tier, tier_color, icon = "Low Risk", "#5F7D66", "✓"

    target_display = html.escape(scan["target"])
    if len(target_display) > 78:
        target_display = target_display[:75] + "..."

    marker_pct = min(max(pct, 1.5), 98.5)
    note_extra = ""
    if scan["true_label"] is not None:
        truth = "PHISHING (1)" if scan["true_label"] == 1 else "LEGITIMATE (0)"
        note_extra = f" Ground-truth test label: <b>{truth}</b>."

    st.markdown(
        f"""
        <div class="hero-wrap">
            <div class="hero-icon">{icon}</div>
            <div class="hero-eyebrow">Calibrated Phishing Estimate</div>
            <div class="hero-score">
                {pct:.1f}% <span style="color:{tier_color};">{tier}</span>
            </div>
            <div class="hero-sub">
                {target_display}<br/>
                <span style="font-size:0.78rem;">Scored by {html.escape(scan['model_label'])}</span>
            </div>
        </div>

        <div class="meter-wrap">
            <div class="meter-track">
                <div class="meter-seg" style="background:#E6E3DC;"></div>
                <div class="meter-seg" style="background:#D9C6AD;"></div>
                <div class="meter-seg" style="background:#9E5647;"></div>
                <div class="meter-marker" style="left:{marker_pct:.1f}%;"></div>
            </div>
            <div class="meter-labels">
                <span>Low</span>
                <span>Monitor (cutoff {thresh:.2f})</span>
                <span>Block / Phishing</span>
            </div>
        </div>

        <div class="cream-note">
            ⚠&nbsp; Note: PhishLite is an automated screening aid (decision cutoff <b>{thresh:.2f}</b>).
            Always verify sensitive login links via official bookmarks.{note_extra}
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, mid, _ = st.columns([1.4, 1.2, 1.4])
    with mid:
        if st.button("Analyze Why This Score  →", type="primary", use_container_width=True):
            go_to("AI Explanation")
        if st.button("Back to Scanner", type="secondary", use_container_width=True):
            go_to("URL Scanner")


# --------------------------------------------------------------------------- #
# SCREEN 3: AI Explanation (What shaped this score?)
# --------------------------------------------------------------------------- #
def _build_actionable_steps(scan: dict) -> list[tuple[str, str]]:
    """Plain-language checks triggered by the observed features (first three that apply)."""
    f = scan["raw_feats"]

    def on(name: str) -> bool:
        return float(f.get(name, 0) or 0) > 0

    rules = [
        (on("url_contains_ip"), "Do not enter credentials on a raw IP host",
         "Legitimate login portals are served from verified domain names."),
        (on("brand_subdomain") or on("brand_substring_domain") or on("brand_typo_dom"),
         "Check the registered domain, not the brand name in the address",
         "The brand appears as a subdomain, inside the domain, or as a near-miss spelling."),
        (on("fake_tld"), "Read the host from right to left",
         "A fake TLD such as .com inside a subdomain hides the real registered domain."),
        (on("presence_of_url_shortner") or on("has_embedded_url") or on("has_redirections"),
         "Expand and inspect the final destination before opening",
         "Shorteners, embedded URLs and redirects are used to hide where a link really leads."),
        (on("has_punycode"), "Look for lookalike characters",
         "A punycode (xn--) host can render as a familiar brand name."),
        (on("url_has_high_risk_extension"), "Do not download or run the linked file",
         "The path ends in an executable or archive extension."),
        (on("presence_of_free_hosting"), "Treat free-hosted login pages with caution",
         "Free hosting services are frequently used for short-lived phishing pages."),
        (f.get("uses_https", 1) == 0, "Confirm HTTPS and the exact domain spelling",
         "This URL does not use HTTPS."),
        (on("form_action_external"), "Check where the page's form sends your data",
         "The form posts to a different site than the page itself."),
        (on("hidden_elements_html") or on("suspicious_inline_js"), "Be wary of hidden page elements and scripts",
         "Hidden elements or suspicious inline JavaScript can capture input silently."),
    ]
    steps = [(t, d) for hit, t, d in rules if hit]
    if not steps:
        steps.append(("Confirm HTTPS certificate & exact domain spelling",
                      "Check for lookalike characters or extra hyphens before authenticating."))
        steps.append(("Cross-check against official bookmarks",
                      "Navigate manually rather than trusting inbound links from email or chat."))
    if len(steps) < 3:
        steps.append(("Report confirmed phishing links",
                      "Submit suspicious domains to your security team or browser Safe Browsing blocklist."))
    return steps[:3]


# --------------------------------------------------------------------------- #
# SCREEN 3b: explanation page
# --------------------------------------------------------------------------- #
def render_explanation() -> None:
    scan = st.session_state.get("last_scan")
    st.markdown('<div class="eyebrow">Explainable AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">What shaped this score?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">A feature-level view of the URL and page-content signals that moved this estimate above or below the model baseline.</div>',
        unsafe_allow_html=True,
    )

    if scan is None:
        st.info("Run a scan in **URL Scanner** first to inspect feature-level attributions.")
        return

    active_model = url_model if scan["mode"] == "quick" else ensemble
    contribs, method_note = compute_local_contributions(active_model, scan["X_row"])

    with st.container(border=True):
        header_html = (
            '<div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:1rem;">'
            f'<div><div class="sec-title">Top Risk Contributors</div><div class="sec-desc">{html.escape(method_note)}</div></div>'
            '<div style="font-size:0.74rem;color:#7D7872;display:flex;gap:1rem;">'
            '<span><span style="color:#9E5647;">●</span> Increases risk</span>'
            '<span><span style="color:#7A9480;">●</span> Decreases risk</span>'
            '</div></div>'
        )
        st.markdown(header_html, unsafe_allow_html=True)

        if contribs:
            max_abs = max(abs(v) for _, v, _ in contribs) or 1.0
            rows_html = []
            for fname, val, raw_v in contribs:
                w_pct = max(4.0, (abs(val) / max_abs) * 86.0)
                sign = "+" if val >= 0 else "−"
                disp_raw = f"{raw_v:g}"
                if val >= 0:
                    left_html = ""
                    right_html = f'<div class="shap-bar-pos" style="width:{w_pct:.1f}%;"></div><span class="shap-val-pos">+{val:.2f}</span>'
                else:
                    left_html = f'<span class="shap-val-neg">{val:.2f}</span><div class="shap-bar-neg" style="width:{w_pct:.1f}%;"></div>'
                    right_html = ""

                rows_html.append(
                    '<div class="shap-row">'
                    f'<div><div class="shap-label">{sign} {html.escape(pretty_feature(fname))}</div>'
                    f'<div class="shap-sub">Observed: {html.escape(disp_raw)}</div></div>'
                    '<div class="shap-track">'
                    f'<div class="shap-left">{left_html}</div>'
                    '<div class="shap-axis"></div>'
                    f'<div class="shap-right">{right_html}</div>'
                    '</div></div>'
                )

            footer_axis = (
                '<div style="display:flex;justify-content:space-between;font-size:0.72rem;'
                'color:#9B958E;margin-top:0.9rem;padding-left:200px;">'
                '<span>Lower risk</span><span>Model baseline</span><span>Higher risk</span></div>'
            )
            st.markdown("".join(rows_html) + footer_axis, unsafe_allow_html=True)
        else:
            st.warning("Local feature attributions are unavailable for this model.")

    # Full mode: Base model consensus card
    if scan["indiv_probas"]:
        with st.container(border=True):
            st.markdown(
                '<div class="sec-title">Stacking Ensemble Base Votes</div>'
                '<div class="sec-desc" style="margin-bottom:0.8rem;">Individual probabilities combined by the logit-space meta-learner.</div>',
                unsafe_allow_html=True,
            )
            cols = st.columns(len(scan["indiv_probas"]))
            for col, (m_name, m_prob) in zip(cols, scan["indiv_probas"].items()):
                col.metric(m_name, f"{m_prob:.1%}")

    # Actionable steps card
    steps = _build_actionable_steps(scan)
    with st.container(border=True):
        st.markdown(
            '<div class="sec-title">Actionable Verification Steps</div>'
            '<div class="sec-desc" style="margin-bottom:0.85rem;">Recommended checks before trusting or blocking this URL.</div>',
            unsafe_allow_html=True,
        )
        step_blocks = [
            '<div class="step-row">'
            '<div class="step-left"><span class="step-check">✓</span>'
            f'<div><div class="step-title">{html.escape(title)}</div>'
            f'<div class="step-sub">{html.escape(desc)}</div></div></div>'
            f'<span class="step-idx">{idx:02d}</span></div>'
            for idx, (title, desc) in enumerate(steps, start=1)
        ]
        st.markdown("".join(step_blocks), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# SCREEN 4: Model Governance & Info (3-column Transparency Report layout)
# --------------------------------------------------------------------------- #
def render_model_info() -> None:
    st.markdown('<div class="eyebrow">Transparency Report</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Model Governance & Info</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Validation, calibration, and provenance details for the currently deployed phishing screening models.</div>',
        unsafe_allow_html=True,
    )

    test_metrics = meta.get("test_metrics", [])
    ens_row = next((r for r in test_metrics if "Ensemble" in r.get("Model", "")), None)
    um = url_meta["test_metrics"]

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.05, 1.15, 1.05], gap="large")

        with c1:
            st.markdown('<div style="font-size:0.72rem;color:#9B958E;font-weight:600;">01</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-title" style="margin-bottom:0.8rem;">Performance Metrics</div>', unsafe_allow_html=True)
            if ens_row:
                st.markdown(
                    f"""
                    <div class="gov-row"><span class="gov-key">PR-AUC (Locked Test)</span><span class="gov-val">{ens_row['PR_AUC']:.4f}</span></div>
                    <div class="gov-row"><span class="gov-key">F1 Score</span><span class="gov-val">{ens_row['F1']:.4f}</span></div>
                    <div class="gov-row"><span class="gov-key">Log-Loss (BCE)</span><span class="gov-val">{ens_row['LogLoss']:.4f}</span></div>
                    <div class="gov-row"><span class="gov-key">False Positive Rate</span><span class="gov-val">{ens_row['FPR']:.2%}</span></div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown(
                f"""
                <div class="gov-callout">
                    <div style="font-size:0.78rem;font-weight:600;color:#22201E;margin-bottom:0.45rem;">URL-Only Fallback ({len(url_meta['feature_names'])} URL-side features)</div>
                    <div style="display:flex;justify-content:space-between;font-size:0.82rem;margin-bottom:0.25rem;">
                        <span style="color:#7D7872;">PR-AUC</span><b>{um['PR_AUC']:.4f}</b>
                    </div>
                    <div style="display:flex;justify-content:space-between;font-size:0.82rem;margin-bottom:0.4rem;">
                        <span style="color:#7D7872;">F1 / FPR</span><b>{um['F1']:.4f} / {um['FPR']:.2%}</b>
                    </div>
                    <div style="font-size:0.72rem;color:#7D7872;line-height:1.4;">
                        Used in Quick Mode: scores the URL string only, without fetching the page.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown('<div style="font-size:0.72rem;color:#9B958E;font-weight:600;">02</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-title" style="margin-bottom:0.3rem;">Calibration</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-desc" style="margin-bottom:0.8rem;">Predicted phishing risk compared with observed test outcomes.</div>', unsafe_allow_html=True)

            cal_img = FINAL_DIR / "calibration_and_det.png"
            if cal_img.exists():
                st.image(str(cal_img), use_container_width=True)
            else:
                st.caption("Run `b_evaluation.py` to generate calibration curves.")

            if ens_row:
                st.markdown(
                    f'<div class="gov-row" style="border-bottom:none;margin-top:0.5rem;">'
                    f'<span class="gov-key">Test Brier Score</span>'
                    f'<span class="gov-val">{ens_row["Brier"]:.5f}</span></div>',
                    unsafe_allow_html=True,
                )

        with c3:
            st.markdown('<div style="font-size:0.72rem;color:#9B958E;font-weight:600;">03</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-title" style="margin-bottom:0.8rem;">Model Metadata</div>', unsafe_allow_html=True)
            base_list = ", ".join(meta["ensemble_models"])
            st.markdown(
                f"""
                <div style="margin-bottom:0.85rem;">
                    <div style="font-size:0.74rem;color:#7D7872;">Architecture</div>
                    <div style="font-size:0.88rem;font-weight:600;">Logit-Space {html.escape(meta['ensemble_method'].title())}</div>
                    <div style="font-size:0.76rem;color:#7D7872;margin-top:0.15rem;">{html.escape(base_list)}</div>
                </div>
                <div style="margin-bottom:0.85rem;">
                    <div style="font-size:0.74rem;color:#7D7872;">Training Dataset</div>
                    <div style="font-size:0.88rem;font-weight:600;">70-feature URL + HTML-content phishing dataset (deduplicated)</div>
                </div>
                <div style="margin-bottom:0.9rem;padding-bottom:0.9rem;border-bottom:1px solid #F0EDE7;">
                    <div style="font-size:0.74rem;color:#7D7872;">Feature Space</div>
                    <div style="font-size:0.88rem;font-weight:600;">{len(meta['feature_names'])} selected ({len(url_meta['feature_names'])} URL-side + {len(meta['feature_names']) - len(url_meta['feature_names'])} page-content)</div>
                </div>
                <div style="font-size:0.82rem;font-weight:600;margin-bottom:0.4rem;">Limitations</div>
                <ul style="font-size:0.76rem;color:#7D7872;padding-left:1.1rem;line-height:1.65;margin:0;">
                    <li>Quick Mode omits page-content (HTML) features</li>
                    <li>Brand and list-based URL features use a built-in approximation</li>
                    <li>Trained on a fixed historical snapshot; subject to temporal drift</li>
                    <li>Screening aid — not a standalone security gateway</li>
                </ul>
                """,
                unsafe_allow_html=True,
            )


# --------------------------------------------------------------------------- #
# Router & Footer
# --------------------------------------------------------------------------- #
page = st.session_state["page"]
if page == "URL Scanner":
    render_scanner()
elif page == "Scan Result":
    render_result()
elif page == "AI Explanation":
    render_explanation()    
elif page == "Model Info":
    render_model_info()

st.markdown(
    """
    <div class="app-footer">
        <span>PhishLite · URL-based &amp; ensemble phishing screening</span>
        <span>🔒 Local session</span>
    </div>
    """,
    unsafe_allow_html=True,
)