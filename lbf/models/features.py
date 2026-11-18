"""The 20 lexical URL features used by the Phase 0 Fast PLBF reproduction."""

from __future__ import annotations

import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd

# Character-count features; LightGBM rejects JSON-special feature names, hence the aliases.
SPECIAL = {
    "@": "at", "?": "qmark", "-": "dash", "=": "eq", ".": "dot", "#": "hash", "%": "pct", "+": "plus",
    "$": "dollar", "!": "excl", "*": "star", ",": "comma", "//": "dslash",
}
SHORTENERS = re.compile(
    r"bit\.ly|goo\.gl|shorte\.st|go2l\.ink|x\.co|ow\.ly|t\.co|tinyurl|tr\.im|is\.gd|cli\.gs|"
    r"yfrog\.com|migre\.me|ff\.im|tiny\.cc|url4\.eu|twit\.ac|su\.pr|twurl\.nl|snipurl\.com|"
    r"short\.to|BudURL\.com|ping\.fm|post\.ly|Just\.as|bkite\.com|snipr\.com|fic\.kr|loopt\.us|"
    r"doiop\.com|short\.ie|kl\.am|wp\.me|rubyurl\.com|om\.ly|to\.ly|bit\.do|t\.co|lnkd\.in|"
    r"db\.tt|qr\.ae|adf\.ly|goo\.gl|bitly\.com|cur\.lv|tinyurl\.com|ow\.ly|bit\.ly|ity\.im|"
    r"q\.gs|is\.gd|po\.st|bc\.vc|twitthis\.com|u\.to|j\.mp|buzurl\.com|cutt\.us|u\.bb|yourls\.org|"
    r"x\.co|prettylinkpro\.com|scrnch\.me|filoops\.info|vzturl\.com|qr\.net|1url\.com|tweez\.me|v\.gd|"
    r"tr\.im|link\.zip\.net"
)
IP = re.compile(
    r"(([01]?\d\d?|2[0-4]\d|25[0-5])\.([01]?\d\d?|2[0-4]\d|25[0-5])\.([01]?\d\d?|2[0-4]\d|25[0-5])\."
    r"([01]?\d\d?|2[0-4]\d|25[0-5])\/)|"
    r"(([01]?\d\d?|2[0-4]\d|25[0-5])\.([01]?\d\d?|2[0-4]\d|25[0-5])\.([01]?\d\d?|2[0-4]\d|25[0-5])\."
    r"([01]?\d\d?|2[0-4]\d|25[0-5])\/)|"
    r"((0x[0-9a-fA-F]{1,2})\.(0x[0-9a-fA-F]{1,2})\.(0x[0-9a-fA-F]{1,2})\.(0x[0-9a-fA-F]{1,2})\/)"
    r"(?:[a-fA-F0-9]{1,4}:){7}[a-fA-F0-9]{1,4}|"
    r"([0-9]+(?:\.[0-9]+){3}:[0-9]+)|"
    r"((?:(?:\d|[01]?\d\d|2[0-4]\d|25[0-5])\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d|\d)(?:\/\d{1,2})?)"
)


def _parse(url: str):
    try:
        return urlparse(url)
    except ValueError:  # e.g. malformed IPv6 literals
        return None


def url_features_one(url: str) -> np.ndarray:
    """One float32 feature row, in `url_features` order, without pandas overhead."""
    parsed = _parse(url)
    host = parsed.hostname if parsed is not None else None
    return np.asarray([
        len(url), *(url.count(ch) for ch in SPECIAL),
        int(host is not None and re.search(re.escape(host), url) is not None),
        int(parsed is not None and parsed.scheme == "https"),
        sum(c.isnumeric() for c in url), sum(c.isalpha() for c in url),
        int(SHORTENERS.search(url) is not None), int(IP.search(url) is not None),
    ], dtype=np.float32)


def url_features(urls: list[str]) -> pd.DataFrame:
    """The 20 lexical features of the CLBF URL preprocessing, one row per URL."""
    s = pd.Series(urls, dtype=str)
    feats = {"url_len": s.str.len()}
    for ch, alias in SPECIAL.items():
        feats[f"count_{alias}"] = s.str.count(re.escape(ch))
    parsed = [_parse(u) for u in urls]
    # CLBF: re.search(str(hostname), url) - escaped here so odd hostnames cannot raise.
    feats["abnormal_url"] = [
        int(p is not None and p.hostname is not None and re.search(re.escape(p.hostname), u) is not None)
        for p, u in zip(parsed, urls)
    ]
    feats["https"] = [int(p is not None and p.scheme == "https") for p in parsed]
    feats["digits"] = [sum(c.isnumeric() for c in u) for u in urls]
    feats["letters"] = [sum(c.isalpha() for c in u) for u in urls]
    feats["Shortining_Service"] = [int(SHORTENERS.search(u) is not None) for u in urls]
    feats["having_ip_address"] = [int(IP.search(u) is not None) for u in urls]
    return pd.DataFrame(feats).astype(np.float32)


# ---------------------------------------------------------------- word / string features
# Generic character statistics for string keys such as words. Every table here is a fixed
# constant (English letter frequencies in %, the 50 most common English bigrams), so a model
# using these features stores nothing beyond its trees.
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_ENGLISH_FREQ = dict(zip(_LETTERS, [8.2, 1.5, 2.8, 4.3, 12.7, 2.2, 2.0, 6.1, 7.0, 0.15, 0.77, 4.0, 2.4, 6.7,
                                     7.5, 1.9, 0.095, 6.0, 6.3, 9.1, 2.8, 0.98, 2.4, 0.15, 2.0, 0.074]))
_LOG_FREQ = {c: float(np.log(f / 100)) for c, f in _ENGLISH_FREQ.items()}
_COMMON_BIGRAMS = frozenset(
    "th he in er an re on at en nd ti es or te of ed is it al ar st to nt ng se ha as ou io le "
    "ve co me de hi ri ro ic ne ea ra ce li ch ll be ma si om ur".split()
)
_VOWELS = frozenset("aeiou")
CHAR_FEATURE_NAMES = (
    ["length"] + [f"letter_{c}" for c in _LETTERS]
    + ["vowels", "vowel_ratio", "max_consonant_run", "max_vowel_run", "distinct_letters",
       "double_letters", "mean_log_letter_freq", "min_log_letter_freq", "common_bigram_ratio"]
)


def _char_row(s: str) -> list[float]:
    s = s.lower()
    counts = [0] * 26
    vowels = run_c = run_v = max_c = max_v = doubles = bigrams = 0
    log_freq = []
    prev = ""
    for ch in s:
        i = ord(ch) - 97
        if 0 <= i < 26:
            counts[i] += 1
            log_freq.append(_LOG_FREQ[ch])
        if ch in _VOWELS:
            vowels += 1
            run_v, run_c = run_v + 1, 0
        else:
            run_c, run_v = run_c + 1, 0
        max_c, max_v = max(max_c, run_c), max(max_v, run_v)
        if ch == prev:
            doubles += 1
        if prev + ch in _COMMON_BIGRAMS:
            bigrams += 1
        prev = ch
    n = len(s)
    return [n, *counts, vowels, vowels / n if n else 0.0, max_c, max_v, sum(c > 0 for c in counts), doubles,
            float(np.mean(log_freq)) if log_freq else 0.0, min(log_freq) if log_freq else 0.0,
            bigrams / (n - 1) if n > 1 else 0.0]


def char_features_one(s: str) -> np.ndarray:
    """One float32 row in `char_features` order, without pandas overhead."""
    return np.asarray(_char_row(s), dtype=np.float32)


def char_features(strings: list[str]) -> pd.DataFrame:
    """36 character statistics per string (for word-like keys), one row per string."""
    return pd.DataFrame([_char_row(s) for s in strings], columns=CHAR_FEATURE_NAMES).astype(np.float32)
