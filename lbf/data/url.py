"""Primary dataset: malicious URLs (keys) vs benign URLs (negatives).

Pipeline (decisions are documented in docs/data.md):

1. normalize every URL (lbf.data.normalize.normalize_url) and drop empties;
2. deduplicate on the normalized string; a URL with any malicious label is a
   key (conflicts resolve to "key", so it can never be counted as a false
   positive), everything else is a negative;
3. hold out ~10% of the benign registrable domains entirely -> shift set
   `unseen_domains`;
4. split the remaining negatives uniformly at random into train/val/test;
5. build the other shift sets from independent sources: Tranco top sites and
   PhiUSIIL (2024) legitimate URLs.

Every set is disjoint from the keys and from every other set (checked by
lbf.data.splits.verify).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lbf.data import download
from lbf.data.normalize import host_of, normalize_url, registrable_domain, split_scheme
from lbf.data.splits import SPLITS
from lbf.data.store import write_dataset

DATASET = "url"
DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "split_fractions": [0.6, 0.2, 0.2],  # train / val / test of the remaining negatives
    "unseen_domain_fraction": 0.10,  # of distinct benign registrable domains
    "top_sites_n": 100_000,  # top Tranco domains used as the top-sites shift set
}


def _domain(url: str) -> str:
    return registrable_domain(host_of(url))


def _profile(urls: pd.Series) -> dict[str, float]:
    """Surface statistics that differ between keys and negatives (label artifacts)."""
    has_scheme = urls.map(lambda u: bool(split_scheme(u)[0]))
    has_www = urls.map(lambda u: host_of(u).startswith("www."))
    return {
        "count": int(len(urls)),
        "mean_length": float(urls.str.len().mean()) if len(urls) else 0.0,
        "median_length": float(urls.str.len().median()) if len(urls) else 0.0,
        "frac_with_scheme": float(has_scheme.mean()) if len(urls) else 0.0,
        "frac_https": float(urls.str.startswith("https://").mean()) if len(urls) else 0.0,
        "frac_www_host": float(has_www.mean()) if len(urls) else 0.0,
    }


def _new_shift_set(urls: pd.Series, taken: set[str], keys: set[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalize, dedupe and remove anything already used as a key or in another set."""
    raw = int(len(urls))
    norm = urls.map(normalize_url)
    norm = norm[norm != ""].drop_duplicates()
    in_keys = norm.isin(keys)
    in_taken = norm.isin(taken) & ~in_keys
    kept = norm[~in_keys & ~in_taken].sort_values(ignore_index=True)
    stats = {
        "raw": raw,
        "after_normalize_dedupe": int(len(norm)),
        "removed_is_key": int(in_keys.sum()),
        "removed_in_other_set": int(in_taken.sum()),
        "final": int(len(kept)),
    }
    return pd.DataFrame({"key": kept, "domain": kept.map(_domain)}), stats


def build(**overrides: Any) -> dict:
    params = {**DEFAULTS, **overrides}
    rng = np.random.default_rng(params["seed"])
    stats: dict[str, Any] = {}

    # 1. load and normalize ------------------------------------------------
    raw = pd.read_csv(download.fetch("malicious_urls"), dtype=str, keep_default_na=False, na_filter=False)
    stats["raw_rows"] = int(len(raw))
    stats["raw_rows_by_type"] = raw["type"].value_counts().to_dict()
    raw["key"] = raw["url"].map(normalize_url)
    stats["rows_changed_by_normalization"] = int((raw["key"] != raw["url"]).sum())
    stats["rows_empty_after_normalization"] = int((raw["key"] == "").sum())
    raw = raw[raw["key"] != ""]

    # 2. deduplicate; any malicious label makes a key ------------------------
    raw["malicious"] = raw["type"] != "benign"
    grouped = raw.groupby("key", sort=True)["malicious"]
    per_url = pd.DataFrame({"malicious": grouped.any(), "conflict": grouped.nunique() > 1}).reset_index()
    stats["unique_urls"] = int(len(per_url))
    stats["duplicate_rows_merged"] = int(len(raw) - len(per_url))
    stats["label_conflicts_resolved_as_key"] = int(per_url["conflict"].sum())
    # A few URLs carry several malicious types; keep them all, e.g. "malware|phishing".
    key_types = (
        raw.loc[raw["malicious"], ["key", "type"]]
        .drop_duplicates()
        .sort_values(["key", "type"])
        .groupby("key")["type"]
        .agg("|".join)
    )

    keys_df = per_url.loc[per_url["malicious"], ["key"]].reset_index(drop=True)
    keys_df["type"] = keys_df["key"].map(key_types)
    negatives = per_url.loc[~per_url["malicious"], "key"].reset_index(drop=True)
    key_set = set(keys_df["key"])
    stats["keys"] = int(len(keys_df))
    stats["keys_by_type"] = keys_df["type"].value_counts().to_dict()
    stats["negatives"] = int(len(negatives))
    stats["profile_keys"] = _profile(keys_df["key"])
    stats["profile_negatives"] = _profile(negatives)

    # 3. hold out whole benign domains ---------------------------------------
    neg_df = pd.DataFrame({"key": negatives, "domain": negatives.map(_domain)})
    domains = np.array(sorted(neg_df["domain"].unique()))
    n_held = round(params["unseen_domain_fraction"] * len(domains))
    held = set(rng.permutation(domains)[:n_held])
    unseen_mask = neg_df["domain"].isin(held)
    unseen_df = neg_df[unseen_mask].sort_values("key", ignore_index=True)
    in_dist = neg_df[~unseen_mask].reset_index(drop=True)
    stats["negative_domains"] = int(len(domains))
    stats["held_out_domains"] = int(n_held)

    # 4. random train / val / test split of the rest -------------------------
    order = rng.permutation(len(in_dist))
    fractions = np.asarray(params["split_fractions"], dtype=float)
    cuts = np.round(np.cumsum(fractions / fractions.sum())[:-1] * len(order)).astype(int)
    splits = {
        name: in_dist.iloc[np.sort(idx)].reset_index(drop=True)
        for name, idx in zip(SPLITS, np.split(order, cuts))
    }
    stats["split_sizes"] = {name: int(len(df)) for name, df in splits.items()}
    train_domains = set(splits["train"]["domain"])
    stats["test_urls_with_domain_seen_in_train"] = float(splits["test"]["domain"].isin(train_domains).mean())

    # 5. shift sets from other sources ---------------------------------------
    taken = set(negatives)  # every Kaggle benign URL is already in a split or in unseen_domains
    shifted = {"unseen_domains": unseen_df}
    stats["shift_unseen_domains"] = {"final": int(len(unseen_df)), "domains": int(n_held)}

    tranco = pd.read_csv(download.fetch("tranco"), header=None, names=["rank", "domain"], dtype=str,
                         keep_default_na=False, na_filter=False)
    top, top_stats = _new_shift_set(tranco["domain"].head(params["top_sites_n"]), taken, key_set)
    shifted["top_sites"] = top
    stats["shift_top_sites"] = top_stats
    taken |= set(top["key"])

    phi = pd.read_csv(download.fetch("phiusiil"), usecols=["URL", "label"], dtype=str,
                      keep_default_na=False, na_filter=False)
    legit = phi.loc[phi["label"] == "1", "URL"]  # label 1 = legitimate in PhiUSIIL
    recent, recent_stats = _new_shift_set(legit, taken, key_set)
    shifted["phiusiil_2024"] = recent
    stats["shift_phiusiil_2024"] = recent_stats

    for name, df in shifted.items():
        stats[f"profile_shift_{name}"] = _profile(df["key"])
        stats[f"shift_{name}"]["frac_domain_seen_in_train"] = float(df["domain"].isin(train_domains).mean())

    stats["sources"] = {s: download.provenance(s) for s in ("malicious_urls", "tranco", "phiusiil")}
    return write_dataset(DATASET, keys_df, splits, shifted, params, stats)
