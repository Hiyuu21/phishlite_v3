"""
app.py - PhishingRod Streamlit GUI: type a URL and get a phishing probability from the URL-only
ensemble, a feature-level explanation, and the model's locked-test metrics.

Run:      streamlit run app.py        (or: python main.py app)
          Needs models.joblib from b_ensemble.py, then b_evaluation.py (without --no-feature-sets).
Requires: requirements.txt; extra: streamlit, joblib, openpyxl
Outputs:  reports/final/extractor_check.csv (extractor validation, created on first launch)
"""
from __future__ import annotations

import html
import math
import hashlib
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Needed so joblib can unpickle the ensemble and its neural base models stored in the bundle.
from b_ensemble import EnsembleModel  # noqa: F401
from b_tuning import MLPSklearn, TabNetSklearn  # noqa: F401
from load import CFG, stage_dir

RELIABLE_MIN = 0.95          # minimum exact-match rate against the dataset for a feature to be trusted


def _pick_dirs():
    """Full-run artifacts if present, otherwise the --quick run (same *_quick convention as stage_dir)."""
    for quick in (False, True):
        art, fin = stage_dir("artifacts_dir", quick), stage_dir("final_dir", quick)
        if (art / "models.joblib").exists():
            return art, fin, quick
    return stage_dir("artifacts_dir", False), stage_dir("final_dir", False), False


ARTIFACT_DIR, FINAL_DIR, USING_QUICK_ARTIFACTS = _pick_dirs()
BUNDLE_PATH = ARTIFACT_DIR / "models.joblib"
EXTRACTOR_CHECK = FINAL_DIR / "extractor_check.csv"

PAGES = ["URL Scanner", "Scan Result", "AI Explanation", "Model Info"]

# Models were pickled on a GPU machine; force every torch tensor to load on CPU (e.g. Streamlit Cloud).
import torch
_torch_load = torch.load
def _cpu_load(*args, **kwargs):
    kwargs.setdefault("map_location", torch.device("cpu"))
    return _torch_load(*args, **kwargs)
torch.load = _cpu_load

# --------------------------------------------------------------------------- #
# URL feature extractor (formerly url_features.py) - definitions follow Data_Dictionary.xlsx
# --------------------------------------------------------------------------- #
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")
_IPV4 = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
_HEXIP = re.compile(r"^(?:0x[0-9a-f]+\.?){1,4}$", re.I)
_DECIP = re.compile(r"^\d{8,10}$")
_HIGH_RISK_EXT = re.compile(
    r"\.(?:exe|msi|bat|cmd|vbs|ps1|jar|scr|app|dmg|pkg|sh|run|bin|py|air|apk|elf|zip|rar|7z)(?:$|[/?#])", re.I)
_SPECIAL_TOKENS = ("@", ",", "$", "%20", "&", "=", "%", "?", "_", "-", ";")   # Data dictionary F14
_SLD = {"co", "com", "org", "net", "gov", "edu", "ac"}                        # second-level labels of ccTLDs
_TLD_TOKENS = {"com", "net", "org", "co", "gov", "edu"}

# Built-in approximations of the external list files (see module docstring).
_BRANDS = (
    "paypal", "amazon", "apple", "microsoft", "google", "facebook", "instagram", "netflix", "whatsapp",
    "linkedin", "twitter", "ebay", "dropbox", "adobe", "outlook", "office365", "icloud", "chase",
    "wellsfargo", "citibank", "bankofamerica", "hsbc", "maybank", "cimb", "fedex", "spotify", "steam",
    "binance", "coinbase", "metamask", "docusign", "yahoo", "gmail", "telegram", "tiktok", "shopee", "lazada",
)
_SHORTENERS = (
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly",
    "shorturl.at", "tiny.cc", "bl.ink", "rb.gy", "t.ly", "lnkd.in", "soo.gd", "s.id", "v.gd", "adf.ly",
    "bit.do", "mcaf.ee", "shorte.st", "clck.ru", "qr.ae", "1url.com", "u.to",
)
_FREE_HOSTS = (
    "weebly.com", "weeblysite.com", "wixsite.com", "wordpress.com", "blogspot.com", "github.io",
    "netlify.app", "herokuapp.com", "firebaseapp.com", "web.app", "pages.dev", "vercel.app", "glitch.me",
    "000webhostapp.com", "myfreesites.net", "sites.google.com", "godaddysites.com", "square.site",
    "yolasite.com", "jimdofree.com", "repl.co", "onrender.com", "infinityfreeapp.com", "rf.gd",
)
APPROX_FEATURES = {
    "gibberish", "presence_of_url_shortner", "presence_of_free_hosting",
    "brand_substring_domain", "brand_typo_dom", "fake_tld", "brand_in_path_query",
}


def normalize_url(raw: str) -> str:
    """Trim; a URL typed without a scheme is scored as https:// (the app tells the user)."""
    u = str(raw).strip()
    return u if _SCHEME.match(u) else "https://" + u


def has_scheme(raw: str) -> bool:
    return bool(_SCHEME.match(str(raw).strip()))


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _registered_label(host: str) -> tuple[str, str]:
    """(registered-domain label, subdomain part) with a small ccTLD-aware heuristic (no tldextract needed)."""
    labels = host.split(".")
    if len(labels) < 2:
        return host, ""
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in _SLD:
        return labels[-3], ".".join(labels[:-3])
    return labels[-2], ".".join(labels[:-2])


def _in_list(host: str, entries: tuple[str, ...]) -> int:
    return int(any(host == e or host.endswith("." + e) for e in entries))


def _looks_gibberish(host: str) -> int:
    """Stand-in for gib_model.pkl: a long hostname token with an implausible vowel pattern."""
    for tok in re.split(r"[.\-]", host):
        t = re.sub(r"[^a-z]", "", tok)
        if len(t) <= 10:
            continue
        vowel_share = sum(c in "aeiou" for c in t) / len(t)
        if vowel_share < 0.2 or vowel_share > 0.7 or re.search(r"[^aeiou]{5,}", t):
            return 1
    return 0


def extract_url_features(raw: str) -> dict | None:
    """URL string -> the URL-side features of the final feature set; None if the URL cannot be parsed."""
    if not str(raw).strip():
        return None
    url = normalize_url(raw)
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return None
    if not host:
        return None
    path, query = parts.path or "", parts.query or ""
    low = url.lower()
    rest = url.split("://", 1)[1]
    reg, sub = _registered_label(host)
    words = re.findall(r"\w+", url)
    wlen = [len(w) for w in words] or [0]
    n_digits = sum(ch.isdigit() for ch in url)
    host_digits = sum(ch.isdigit() for ch in host)
    brands_in_host = [b for b in _BRANDS if b in host]
    path_query = (path + "?" + query).lower()
    is_ip = bool(_IPV4.match(host) or _HEXIP.match(host) or _DECIP.match(host) or ":" in host)

    return {
        # Brand-jacking (approximate: built-in brand list)
        "brand_substring_domain": int(any(b in reg and reg != b for b in _BRANDS)),
        "brand_typo_dom": int(len(reg) >= 4 and any(
            b not in reg and SequenceMatcher(None, reg, b).ratio() >= 0.85 for b in _BRANDS)),
        "fake_tld": int(bool(brands_in_host) and any(t in _TLD_TOKENS for t in sub.split("."))),
        "brand_in_path_query": int(any(b in path_query and b != reg for b in _BRANDS)),
        # URL-based
        "dots_path": path.count("."),
        "gibberish": _looks_gibberish(host),
        "domain_length": len(host),
        "url_length": len(url),
        "url_contains_ip": int(is_ip),
        "presence_of_url_shortner": _in_list(host, _SHORTENERS),
        "special_characters_count": sum(url.count(t) for t in _SPECIAL_TOKENS),
        "no_of_at": url.count("@"),
        "no_of_comma": url.count(","),
        "no_of_dollar": url.count("$"),
        "no_of_semicolon": url.count(";"),
        "no_of_ampersand": url.count("&"),
        "no_of_dots": url.count("."),
        "no_of_equal": url.count("="),
        "no_of_percent": url.count("%"),
        "no_of_underscore": url.count("_"),
        "no_of_hyphen": url.count("-"),
        "no_of_questionmark": url.count("?"),
        "no_of_colon": url.count(":"),
        "no_of_slashes_inpath": path.count("/"),
        "has_asterisk": int("*" in url),
        "has_embedded_url": int(len(re.findall(r"https?://", low)) > 1),
        "uses_https": int(parts.scheme.lower() == "https"),
        "numeric_proportion": n_digits / len(url),
        "url_entropy": _entropy(url),
        "hostname_digit_ratio": host_digits / len(host),
        "has_redirections": int("//" in rest),
        "has_punycode": int("xn--" in host),
        "count_www": low.count("www"),
        "count_com": low.count("com"),
        "url_has_high_risk_extension": int(bool(_HIGH_RISK_EXT.search(path))),
        "total_words_url": len(words),
        "average_length_of_words": float(np.mean(wlen)),
        "shortest_word_length": min(wlen),
        "presence_of_free_hosting": _in_list(host, _FREE_HOSTS),
    }


EXTRACTOR_COLS = list(extract_url_features("https://example.com/").keys())


def extractor_version() -> str:
    """Fingerprint of the extractor code and of the dataset file; a stored check with another fingerprint is stale."""
    text = Path(__file__).read_text(encoding="utf-8")
    code = text[text.index("# URL feature extractor"):text.index("def validate_extractor")]
    digest = hashlib.md5(code.replace("\r\n", "\n").encode("utf-8")).hexdigest()[:12]
    data = Path(CFG["paths"]["dataset"])
    return f"{digest}-{data.stat().st_size if data.exists() else 0}"


def validate_extractor(version: str, sample: int = 20000) -> pd.DataFrame:
    """Compare extract_url_features() with the dataset's own columns and save <final_dir>/extractor_check.csv."""
    from load import load_dataset
    df = load_dataset()
    if len(df) > sample:
        df = df.sample(sample, random_state=0)
    rows = [extract_url_features(u) for u in df["url"]]
    ok = np.array([r is not None for r in rows])
    ext = pd.DataFrame([r for r in rows if r is not None], index=df.index[ok])
    out = []
    for f in ext.columns:
        if f not in df.columns:
            out.append({"feature": f, "in_dataset": False, "exact_match": np.nan, "pos_recall": np.nan, "reliable": False})
            continue
        a, b = df.loc[ext.index, f].astype(float), ext[f].astype(float)
        exact = float(np.isclose(a, b, rtol=1e-2, atol=1e-2).mean())
        binary = set(a.unique()) <= {0.0, 1.0}
        pos = a == 1
        recall = float((b[pos] == 1).mean()) if binary and pos.any() else np.nan
        reliable = exact >= RELIABLE_MIN and (np.isnan(recall) or recall >= 0.5)
        out.append({"feature": f, "in_dataset": True, "exact_match": round(exact, 4),
                    "pos_recall": None if np.isnan(recall) else round(recall, 4), "reliable": bool(reliable)})
    res = pd.DataFrame(out).assign(extractor_version=version)
    EXTRACTOR_CHECK.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(EXTRACTOR_CHECK, index=False)
    return res


@st.cache_resource(show_spinner="Validating the URL feature extractor against the dataset (one-off, cached)...")
def ensure_extractor_check() -> tuple[frozenset, str]:
    """(features that do not reproduce the dataset definition, status text). Runs the check only when needed."""
    try:
        version = extractor_version()
        chk = pd.read_csv(EXTRACTOR_CHECK) if EXTRACTOR_CHECK.exists() else None
        if chk is None or "extractor_version" not in chk.columns or not (chk["extractor_version"] == version).all():
            chk = validate_extractor(version)
    except Exception as exc:           # e.g. dataset file not available on this machine
        return frozenset(), f"could not be validated ({type(exc).__name__})"
    bad = chk[chk["in_dataset"] & ~chk["reliable"].astype(bool)]["feature"]
    return frozenset(bad), "validated"


_ALLOWED_SCHEME = re.compile(r"^https?://", re.I)
_ANY_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")
_DOMAIN_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?$")
_TLD_LABEL = re.compile(r"^(?:[a-z]{2,63}|xn--[a-z0-9\-]{2,59})$")


def validate_url_input(raw: str) -> tuple[bool, str]:
    """Validate that user input looks like a real HTTP(S) URL or IP-based URL."""
    u = str(raw).strip()
    if not u:
        return False, "Enter a URL or select a preset example first."
    if len(u) > 2048:
        return False, "Input is too long to be a valid URL (max 2,048 characters)."
    if re.search(r"[\s\x00-\x1f\x7f]", u):
        return False, "URLs cannot contain spaces or control characters."

    # If the user typed a scheme (e.g., ftp:, mailto:, javascript:), only allow http/https
    _HOST_PORT = re.compile(r"^[A-Za-z0-9.\-]+:\d+(?:[/?#]|$)")
    if _ANY_SCHEME.match(u) and not _ALLOWED_SCHEME.match(u) and not _HOST_PORT.match(u):
        return False, "Only http:// and https:// URLs are supported."

    try:
        parts = urlsplit(normalize_url(u))
        _ = parts.port  # triggers ValueError on invalid ports like example.com:abc
        host = (parts.hostname or "").lower()
    except ValueError:
        return False, "This URL has an invalid format or port number."

    if not host or len(host) > 253:
        return False, "Missing or invalid hostname."

    # Allow IP-based hosts (your model explicitly scores these)
    if _IPV4.match(host):
        if all(0 <= int(o) <= 255 for o in host.split(".")):
            return True, ""
        return False, "IPv4 address octets must be between 0 and 255."
    if _HEXIP.match(host) or _DECIP.match(host) or ":" in host:
        return True, ""

    # Otherwise require a valid domain with a real TLD (rejects single words like "hello")
    if "." not in host:
        return False, "Enter a full domain (e.g., example.com) or IP address."

    labels = host.rstrip(".").split(".")
    if not all(_DOMAIN_LABEL.match(lbl) for lbl in labels) or not _TLD_LABEL.match(labels[-1]):
        return False, "Hostname contains invalid characters or an invalid top-level domain."

    return True, ""

FEATURE_LABELS = {
    # Brand-jacking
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
    "no_of_semicolon": "Semicolons", "no_of_ampersand": "Ampersands",
    "no_of_dots": "Dots in URL", "no_of_equal": "Equals Signs", "no_of_percent": "Percent Signs",
    "no_of_underscore": "Underscores", "no_of_hyphen": "Hyphens", "no_of_questionmark": "Question Marks",
    "no_of_colon": "Colons", "no_of_slashes_inpath": "Slashes in Path",
    "has_asterisk": "Asterisk in URL", "has_embedded_url": "Embedded URL", "uses_https": "Uses HTTPS",
    "numeric_proportion": "Digit Share of URL", "url_entropy": "URL Randomness (Entropy)",
    "hostname_digit_ratio": "Digit Share of Hostname", "has_redirections": "Redirection in URL",
    "has_punycode": "Punycode (xn--) Host", "count_www": "'www' Occurrences", "count_com": "'com' Occurrences",
    "url_has_high_risk_extension": "High-Risk File Extension", "total_words_url": "Words in URL",
    "average_length_of_words": "Average Word Length", "shortest_word_length": "Shortest Word Length",
    "presence_of_free_hosting": "Free Hosting Service",
}


def pretty_feature(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " ").title())


# --------------------------------------------------------------------------- #
# Cached bundle & ensemble explanation helpers
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_bundle():
    if not BUNDLE_PATH.exists():
        return None
    return joblib.load(BUNDLE_PATH)


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def occlusion_contributions(model_obj, X_row: pd.DataFrame) -> list[tuple[str, float, float]]:
    """Model-agnostic local attribution: log-odds change when one feature is replaced by its neutral reference value.

    One batched predict_proba call over len(columns) perturbed copies of the row (works for the whole ensemble).
    """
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
    """Top-6 (feature_name, contribution, raw_value) for a single row, explained at the ensemble level."""
    try:
        note = "Occlusion on the ensemble: log-odds change when a feature is set to a neutral reference value"
        return occlusion_contributions(model_obj, X_row), note
    except Exception:
        return [], "Unavailable"


def consensus_rows_html(
    members: dict[str, float],
    weights: dict[str, float],
    cutoff: float,
    coefs: dict[str, float] | None = None,
) -> str:
    """Bar rows with each base model's phishing probability (and its blend weight or stacking coef)."""
    rows = []
    coefs = coefs or {}
    for name, p in members.items():
        if name in weights:
            wtxt = f" &middot; weight {weights[name]:.2f}"
        elif name in coefs:
            wtxt = f" &middot; logit coef {coefs[name]:+.2f}"
        else:
            wtxt = ""
        color = "#9E5647" if p >= cutoff else "#7A9480"
        rows.append(
            '<div style="display:flex;align-items:center;gap:0.8rem;margin-bottom:0.6rem;">'
            f'<div style="width:210px;font-size:0.84rem;color:#22201E;">{html.escape(name)}'
            f'<span style="color:#9B958E;font-size:0.72rem;">{wtxt}</span></div>'
            '<div style="flex:1;background:#F0EDE7;border-radius:6px;height:10px;">'
            f'<div style="width:{min(max(p, 0.0), 1.0) * 100:.1f}%;background:{color};height:10px;border-radius:6px;"></div></div>'
            f'<div style="width:58px;text-align:right;font-size:0.82rem;font-weight:600;">{p * 100:.1f}%</div></div>'
        )
    return "".join(rows)


# --------------------------------------------------------------------------- #
# Page Config & Warm-Minimalist CSS (matching Figma layout)
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="PhishingRod — Phishing Site Detector",
    page_icon="https://img.icons8.com/doodle-line/60/phishing.png",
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
_NEEDED = {"meta", "url_only_ensemble", "test_sample"}
if bundle is None or not _NEEDED <= set(bundle):
    st.error(
        f"`{BUNDLE_PATH}` is missing or incomplete. In `python main.py` run [6] Ensemble and then "
        "[7] Evaluation (without --no-feature-sets): step 7 refits the ensemble on the URL-side features "
        "and stores it as `url_only_ensemble`, which this app scores with."
    )
    st.stop()

meta: dict = bundle["meta"]
url_ens = bundle["url_only_ensemble"]
test_sample: pd.DataFrame = bundle["test_sample"]

MODEL_COLS: list[str] = list(url_ens.feature_names)
# Fallback for any feature that cannot be supplied reliably: median of the held-out sample (100 rows, balanced).
FEATURE_DEFAULTS: dict[str, float] = test_sample[MODEL_COLS].median().to_dict()
MISSING_FROM_EXTRACTOR = [c for c in MODEL_COLS if c not in EXTRACTOR_COLS]
BLEND_WEIGHTS: dict[str, float] = (
    {n: float(w) for n, w in zip(url_ens.base_names, url_ens.weights)} if url_ens.weights is not None else {}
)
STACK_COEFS: dict[str, float] = (
    {n: float(c) for n, c in zip(url_ens.base_names, url_ens.meta_model.coef_[0])}
    if url_ens.method == "stacking" and getattr(url_ens, "meta_model", None) is not None
    else {}
)

def _load_feature_set_table() -> pd.DataFrame | None:
    """Locked-test results of every stage on the full and URL-only feature sets (written by b_evaluation.py)."""
    try:
        return pd.read_excel(FINAL_DIR / "final_results.xlsx", sheet_name="FeatureSet_Comparison")
    except Exception:
        return None


FS_TABLE = _load_feature_set_table()


def fs_row(feature_set_prefix: str, stage: str) -> dict | None:
    if FS_TABLE is None:
        return None
    hit = FS_TABLE[FS_TABLE["Feature_set"].astype(str).str.startswith(feature_set_prefix) & (FS_TABLE["Stage"] == stage)]
    return None if hit.empty else hit.iloc[0].to_dict()


UNRELIABLE, EXTRACTOR_STATUS = ensure_extractor_check()


def url_row(feats: dict) -> pd.DataFrame:
    """One-row frame for the URL-only model: extracted value, or the fallback when the extractor is unreliable."""
    vals = [FEATURE_DEFAULTS.get(c, 0) if (c in UNRELIABLE or c not in feats) else feats[c] for c in MODEL_COLS]
    return pd.DataFrame([vals], columns=MODEL_COLS)


# --------------------------------------------------------------------------- #
# Top Header + 4-Pill Navigation Bar
# --------------------------------------------------------------------------- #
ens_label = f"URL-Only {url_ens.method.title()} Ensemble v1.0"
st.markdown(
    f"""
    <div class="topbar">
        <div class="brand-wrap">
            <div class="brand-mark">PL</div>
            <div>
                <div class="brand-title">PhishingRod</div>
                <div class="brand-sub">Phishing Site Detector</div>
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
# SCREEN 1: URL Scanner (Quick Mode only: URL string -> URL-only model)
# --------------------------------------------------------------------------- #
def render_scanner() -> None:
    st.markdown('<div class="eyebrow">PhishingRod Screening</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">URL Scanner</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Enter a URL to generate a calibrated phishing risk estimate.</div>',
        unsafe_allow_html=True,
    )
    if USING_QUICK_ARTIFACTS:
        st.caption("Using the artifacts of the --quick pipeline run (no full-run artifacts found).")
    if MISSING_FROM_EXTRACTOR:
        st.warning(f"The extractor does not provide {len(MISSING_FROM_EXTRACTOR)} model feature(s) "
                   f"({', '.join(MISSING_FROM_EXTRACTOR)}); fallback values are used for them.")

    presets = {
        "Custom URL": "",
        "Legitimate — IEEE": "https://www.ieee.org",
        "Legitimate — GitHub": "https://github.com",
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

    is_valid, err_msg = validate_url_input(raw_url) if raw_url.strip() else (False, "")
    preview_feats = extract_url_features(raw_url) if is_valid else None

    if raw_url.strip() and not is_valid:
        st.error(err_msg)
    elif raw_url.strip() and preview_feats is None:
        st.error("This URL could not be parsed. Check the address and try again.")
    elif raw_url.strip() and not has_scheme(raw_url):
        st.caption("No scheme (http:// or https://) given — scored as https://.")
    
    with st.container(border=True):
        st.markdown(
            """
            <div class="sec-head">
                <span class="sec-num">02</span>
                <div>
                    <div class="sec-title">Lexical Structure Preview</div>
                    <div class="sec-desc">Automatically parsed URL components fed into the URL-only ensemble.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("URL Length", preview_feats["url_length"] if preview_feats else "—")
        m2.metric("Domain Length", preview_feats["domain_length"] if preview_feats else "—")
        m3.metric("Special Characters", preview_feats["special_characters_count"] if preview_feats else "—")
        m4.metric("Dots in URL", preview_feats["no_of_dots"] if preview_feats else "—")
        n_unreliable = len(UNRELIABLE & set(MODEL_COLS))
        if EXTRACTOR_STATUS != "validated":
            st.caption(f"URL extractor {EXTRACTOR_STATUS}; extracted values are used as they are.")
        elif n_unreliable:
            st.caption(f"{n_unreliable} URL feature(s) do not match the dataset definition and use a neutral fallback value instead.")

    _, btn_col = st.columns([3.2, 1.2])
    if btn_col.button("Analyze URL  →", type="primary", use_container_width=True):
        ok, msg = validate_url_input(raw_url)
        feats = extract_url_features(raw_url) if ok else None
        if not ok or feats is None:
            st.warning(msg or "Enter a valid URL or select a preset example first.")
        else:
            X_row = url_row(feats)
            prob = float(url_ens.predict_proba(X_row)[:, 1][0])
            members = {n: float(p[0]) for n, p in url_ens.individual_probas(X_row).items()}
            st.session_state["last_scan"] = {
                "target": raw_url.strip(),
                "prob": prob,
                "threshold": float(url_ens.threshold),
                "X_row": X_row,
                "raw_feats": feats,
                "members": members,
                "model_label": f"URL-only {url_ens.method} ensemble ({len(url_ens.base_names)} models, {len(MODEL_COLS)} features)",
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
            ⚠&nbsp; Note: PhishingRod is an automated screening aid (decision cutoff <b>{thresh:.2f}</b>).
            Always verify sensitive login links via official bookmarks.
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
    """Plain-language checks triggered by the observed URL features (first three that apply)."""
    f = scan["raw_feats"]

    def on(name: str) -> bool:
        return float(f.get(name, 0) or 0) > 0

    rules = [
        (on("url_contains_ip"), "Do not enter credentials on a raw IP host",
         "Legitimate login portals are served from verified domain names."),
        (on("brand_substring_domain") or on("brand_typo_dom"),
         "Check the registered domain, not the brand name in the address",
         "The brand appears inside the domain or as a near-miss spelling."),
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
        (on("gibberish"), "Be wary of random-looking domain names",
         "Machine-generated hostnames are common in throwaway phishing domains."),
        (f.get("uses_https", 1) == 0, "Confirm HTTPS and the exact domain spelling",
         "This URL does not use HTTPS."),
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
        '<div class="page-sub">A feature-level view of the URL signals that moved this estimate above or below the model baseline.</div>',
        unsafe_allow_html=True,
    )

    if scan is None:
        st.info("Run a scan in **URL Scanner** first to inspect feature-level attributions.")
        return

    if "contribs" not in scan:          # computed once per scan, not on every Streamlit rerun
        scan["contribs"] = compute_local_contributions(url_ens, scan["X_row"])
    contribs, method_note = scan["contribs"]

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

    # Base-model consensus card
    members = scan.get("members", {})
    if members:
        spread = max(members.values()) - min(members.values())
        note = ("The base models disagree noticeably on this URL; treat the score with extra caution."
                if spread >= 0.40 else "The base models broadly agree on this URL.")
        with st.container(border=True):
            st.markdown(
                '<div class="sec-title">Base-Model Consensus</div>'
                f'<div class="sec-desc" style="margin-bottom:0.85rem;">Phishing probability from each model in the '
                f'{html.escape(url_ens.method)} ensemble. {note}</div>'
                + consensus_rows_html(members, BLEND_WEIGHTS, scan["threshold"], STACK_COEFS),
                unsafe_allow_html=True,
            )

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
        '<div class="page-sub">Validation, calibration, and provenance details for the deployed URL-only ensemble.</div>',
        unsafe_allow_html=True,
    )

    ue = fs_row("URL-only", "Ensemble")        # deployed model, locked test set
    ut = fs_row("URL-only", "Tuned")           # best single model on the same URL-side features
    fe = fs_row("Full", "Ensemble")            # full-feature reference (needs the fetched page)
    n_full = len(meta["feature_names"])

    def fmt(row: dict | None, key: str, pct: bool = False) -> str:
        try:
            return f"{float(row[key]):.2%}" if pct else f"{float(row[key]):.4f}"
        except (KeyError, TypeError, ValueError):
            return "—"

    def ref_block(title: str, row: dict | None, note: str) -> str:
        if not row:
            return ""
        return (
            '<div class="gov-callout" style="margin-top:0.7rem;">'
            f'<div style="font-size:0.78rem;font-weight:600;color:#22201E;margin-bottom:0.45rem;">{html.escape(title)}</div>'
            '<div style="display:flex;justify-content:space-between;font-size:0.82rem;margin-bottom:0.25rem;">'
            f'<span style="color:#7D7872;">PR-AUC</span><b>{fmt(row, "PR_AUC")}</b></div>'
            '<div style="display:flex;justify-content:space-between;font-size:0.82rem;margin-bottom:0.4rem;">'
            f'<span style="color:#7D7872;">F1 / FPR</span><b>{fmt(row, "F1")} / {fmt(row, "FPR", pct=True)}</b></div>'
            f'<div style="font-size:0.72rem;color:#7D7872;line-height:1.4;">{html.escape(note)}</div></div>'
        )

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.05, 1.15, 1.05], gap="large")

        with c1:
            st.markdown('<div style="font-size:0.72rem;color:#9B958E;font-weight:600;">01</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-title" style="margin-bottom:0.8rem;">Performance Metrics</div>', unsafe_allow_html=True)
            if ue:
                st.markdown(
                    f"""
                    <div class="gov-row"><span class="gov-key">PR-AUC (Locked Test)</span><span class="gov-val">{fmt(ue, 'PR_AUC')}</span></div>
                    <div class="gov-row"><span class="gov-key">F1 Score</span><span class="gov-val">{fmt(ue, 'F1')}</span></div>
                    <div class="gov-row"><span class="gov-key">Log-Loss (BCE)</span><span class="gov-val">{fmt(ue, 'LogLoss')}</span></div>
                    <div class="gov-row"><span class="gov-key">False Positive Rate</span><span class="gov-val">{fmt(ue, 'FPR', pct=True)}</span></div>
                    <div class="gov-row"><span class="gov-key">Brier Score</span><span class="gov-val">{fmt(ue, 'Brier')}</span></div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Test metrics not found: run `b_evaluation.py` so final_results.xlsx contains the "
                           "FeatureSet_Comparison sheet.")
            st.markdown(
                ref_block("Best single model, same URL features", ut,
                          "Tuned single model on the same URL-side features, for comparison.")
                + ref_block(f"Full-feature ensemble ({n_full} features incl. page content)", fe,
                            "Needs the fetched page, so it is shown for comparison only and cannot score a typed URL."),
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown('<div style="font-size:0.72rem;color:#9B958E;font-weight:600;">02</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-title" style="margin-bottom:0.3rem;">Calibration</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-desc" style="margin-bottom:0.8rem;">Full-feature models (raw, tuned, ensemble): predicted phishing risk compared with observed test outcomes.</div>', unsafe_allow_html=True)

            cal_img = FINAL_DIR / "calibration_and_det.png"
            if cal_img.exists():
                st.image(str(cal_img), use_container_width=True)
            else:
                st.caption("Run `b_evaluation.py` to generate calibration curves.")

        with c3:
            st.markdown('<div style="font-size:0.72rem;color:#9B958E;font-weight:600;">03</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-title" style="margin-bottom:0.8rem;">Model Metadata</div>', unsafe_allow_html=True)
            if BLEND_WEIGHTS:
                members_txt = " · ".join(f"{html.escape(n)} (w={w:.2f})" for n, w in BLEND_WEIGHTS.items())
                combiner_txt = "Weighted probability blend"
            elif STACK_COEFS:
                members_txt = " · ".join(f"{html.escape(n)} (coef={c:+.2f})" for n, c in STACK_COEFS.items())
                intercept = float(url_ens.meta_model.intercept_[0])
                combiner_txt = f"L2 Logit Meta-Learner (intercept={intercept:+.2f})"
            else:
                members_txt = " · ".join(html.escape(n) for n in url_ens.base_names)
                combiner_txt = f"{url_ens.method.title()} voting"
            st.markdown(
                f"""
                <div style="margin-bottom:0.85rem;">
                    <div style="font-size:0.74rem;color:#7D7872;">Deployed Model</div>
                    <div style="font-size:0.88rem;font-weight:600;">URL-only {html.escape(url_ens.method)} ensemble</div>
                    <div style="font-size:0.76rem;color:#7D7872;margin-top:0.15rem;">{html.escape(combiner_txt)}</div>
                    <div style="font-size:0.76rem;color:#7D7872;margin-top:0.15rem;">{members_txt}</div>
                    <div style="font-size:0.76rem;color:#7D7872;margin-top:0.15rem;">Decision cutoff {float(url_ens.threshold):.2f}</div>
                </div>
                <div style="margin-bottom:0.85rem;">
                    <div style="font-size:0.74rem;color:#7D7872;">Training Dataset</div>
                    <div style="font-size:0.88rem;font-weight:600;">70-feature URL + HTML-content phishing dataset (deduplicated; F7/F8 removed)</div>
                </div>
                <div style="margin-bottom:0.9rem;padding-bottom:0.9rem;border-bottom:1px solid #F0EDE7;">
                    <div style="font-size:0.74rem;color:#7D7872;">Feature Space</div>
                    <div style="font-size:0.88rem;font-weight:600;">{len(MODEL_COLS)} URL-side features (of {n_full} in the final set; page-content features excluded)</div>
                </div>
                <div style="font-size:0.82rem;font-weight:600;margin-bottom:0.4rem;">Limitations</div>
                <ul style="font-size:0.76rem;color:#7D7872;padding-left:1.1rem;line-height:1.65;margin:0;">
                    <li>Scores the URL string only; page-content (HTML) features are not used</li>
                    <li>Brand, shortener, free-hosting and gibberish features use built-in approximations</li>
                    <li>Hyper-parameters were tuned on the full feature set, not re-tuned for URL-only features</li>
                    <li>Margin over the best single model is small; the two make nearly identical decisions</li>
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
        <span>PhishingRod · URL-only phishing screening</span>
        <span>Local session</span>
    </div>
    """,
    unsafe_allow_html=True,
)