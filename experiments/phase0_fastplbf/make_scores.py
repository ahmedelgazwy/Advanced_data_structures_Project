"""Phase 0: score the URL dataset for the Fast PLBF reproduction.

Follows the Fast PLBF paper's protocol (Sec. 5): the training set is all keys
plus 80% of the benign URLs; it is used both to fit LightGBM and to build the
PLBFs (no validation split); FPR is measured on the remaining 20% of benign
URLs. Benign URLs come from our negatives_train + negatives_val (the guarded
test split and the shift sets are not touched).

Features are the 20 lexical URL features of the published PLBF/CLBF
preprocessing (CascadedLBF experiment/preprocess/url_preprocess.py). Output:
`key,label,score,split` with split in {key, train, test}; the first three
columns match FastPLBF's data/example.csv format.

    python experiments/phase0_fastplbf/make_scores.py
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lbf.data.splits import load_keys, load_negatives

HERE = Path(__file__).resolve().parent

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


def url_features(urls: list[str]) -> pd.DataFrame:
    """The 20 lexical features of the CLBF URL preprocessing, one row per URL."""
    s = pd.Series(urls)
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(HERE / "url_scores.csv"))
    parser.add_argument("--train-fraction", type=float, default=0.8, help="benign URLs used for training (paper: 80%%)")
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    keys = load_keys("url")
    benign = load_negatives("url", "train") + load_negatives("url", "val")
    order = np.random.default_rng(args.seed).permutation(len(benign))
    cut = round(args.train_fraction * len(benign))
    train_neg = [benign[i] for i in np.sort(order[:cut])]
    test_neg = [benign[i] for i in np.sort(order[cut:])]

    t0 = time.time()
    x = url_features(keys + train_neg + test_neg)
    feat_s = time.time() - t0
    n_fit = len(keys) + len(train_neg)
    y = np.r_[np.ones(len(keys)), np.zeros(len(train_neg) + len(test_neg))]

    model = lgb.LGBMClassifier(
        n_estimators=args.n_estimators, num_leaves=args.num_leaves, learning_rate=0.1,
        random_state=args.seed, verbose=-1,
    )
    t0 = time.time()
    model.fit(x.iloc[:n_fit], y[:n_fit])
    train_s = time.time() - t0
    scores = np.clip(model.predict_proba(x)[:, 1], 0.0, 1.0)
    model_bytes = len(model.booster_.model_to_string().encode())

    split = ["key"] * len(keys) + ["train"] * len(train_neg) + ["test"] * len(test_neg)
    out = pd.DataFrame({"key": keys + train_neg + test_neg, "label": y.astype(int), "score": scores, "split": split})
    out.to_csv(args.out, index=False, lineterminator="\n")
    s_key, s_test = scores[: len(keys)], scores[n_fit:]
    held_out = np.r_[s_key, s_test]
    info = {
        "protocol": "Fast PLBF Sec. 5: fit model and PLBF on keys + 80% benign; FPR on the other 20%",
        "model": f"LightGBM(n_estimators={args.n_estimators}, num_leaves={args.num_leaves}, lr=0.1)",
        "features": "20 lexical URL features from the CLBF/PLBF preprocessing",
        "keys": len(keys),
        "train_negatives": len(train_neg),
        "test_negatives": len(test_neg),
        "model_bytes_text_dump": model_bytes,
        "auc_keys_vs_test_negatives": float(roc_auc_score(np.r_[np.ones(len(s_key)), np.zeros(len(s_test))], held_out)),
        "key_recall_at_0.5": float((s_key >= 0.5).mean()),
        "test_negative_fpr_at_0.5": float((s_test >= 0.5).mean()),
        "train_negative_fpr_at_0.5": float((scores[len(keys):n_fit] >= 0.5).mean()),
        "feature_seconds": round(feat_s, 1),
        "train_seconds": round(train_s, 1),
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
