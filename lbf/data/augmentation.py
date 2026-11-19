"""Training-only URL surface-form augmentation for the Idea 3 experiment.

The original URL string is sampled once per training negative. Its label is
preserved because the sample comes from the benign training split. Exact
collisions with keys, training/validation strings, or the validation-derived
shift proxy are rejected and fall back to the original training string.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

_HTTP_PREFIX = re.compile(r"^https?://", flags=re.IGNORECASE)
_SCHEMES = ("", "http://", "https://")


def url_surface_form(url: str, scheme: str, www: bool) -> str:
    """Set only the leading HTTP(S) scheme and ``www.`` surface markers."""
    if scheme not in _SCHEMES:
        raise ValueError(f"unsupported URL scheme surface {scheme!r}")
    rest = _HTTP_PREFIX.sub("", url, count=1)
    has_www = rest[:4].lower() == "www."
    if has_www:
        rest = rest[4:]
    if www:
        rest = "www." + rest
    return scheme + rest


def _forced_shift_form(url: str) -> str:
    return url_surface_form(url, "https://", True)


def randomize_url_training_negatives(
    negatives: Sequence[str],
    keys: Sequence[str],
    validation: Sequence[str],
    seed: int,
) -> tuple[list[str], dict[str, int | str]]:
    """Randomize scheme/www markers once per benign training negative.

    The number and labels of training rows are unchanged. Candidate variants
    that duplicate any original split item, a key, a prior augmentation, or a
    forced HTTPS+www validation form are rejected rather than relabelled.
    """
    rng = np.random.default_rng(seed)
    original_negatives = list(negatives)
    original_train = set(original_negatives)
    key_set = set(keys)
    validation_set = set(validation)
    proxy_forms = {_forced_shift_form(url) for url in validation}
    reserved = key_set | validation_set | original_train | proxy_forms
    accepted: set[str] = set()
    augmented: list[str] = []
    changed = collisions = 0
    scheme_counts = {scheme[:-3] if scheme else "none": 0 for scheme in _SCHEMES}
    www_count = 0

    for url in original_negatives:
        scheme = _SCHEMES[int(rng.integers(len(_SCHEMES)))]
        www = bool(rng.integers(2))
        candidate = url_surface_form(url, scheme, www)
        if candidate != url and (candidate in reserved or candidate in accepted):
            collisions += 1
            candidate = url
        elif candidate != url:
            changed += 1
        augmented.append(candidate)
        accepted.add(candidate)
        selected_scheme = _HTTP_PREFIX.match(candidate)
        scheme_counts[selected_scheme.group(0).lower()[:-3] if selected_scheme else "none"] += 1
        rest = _HTTP_PREFIX.sub("", candidate, count=1)
        www_count += int(rest[:4].lower() == "www.")

    return augmented, {
        "method": "url_surface_v1",
        "seed": int(seed),
        "input_negatives": len(original_negatives),
        "output_negatives": len(augmented),
        "changed_negatives": changed,
        "collision_fallbacks": collisions,
        "scheme_none": scheme_counts["none"],
        "scheme_http": scheme_counts["http"],
        "scheme_https": scheme_counts["https"],
        "www_count": www_count,
    }


def validation_surface_proxy(
    validation_holdout: Sequence[str],
    keys: Sequence[str],
    train: Sequence[str],
    full_validation: Sequence[str],
) -> tuple[list[str], dict[str, int | str]]:
    """Make an HTTPS+www proxy from validation holdout without cross-split duplicates."""
    blocked = set(keys) | set(train) | set(full_validation)
    proxy: list[str] = []
    seen: set[str] = set()
    unchanged = collisions = duplicates = 0
    for url in validation_holdout:
        candidate = _forced_shift_form(url)
        if candidate == url:
            unchanged += 1
            continue
        if candidate in blocked:
            collisions += 1
            continue
        if candidate in seen:
            duplicates += 1
            continue
        proxy.append(candidate)
        seen.add(candidate)
    return proxy, {
        "method": "https_www_from_validation_holdout_v1",
        "source_rows": len(validation_holdout),
        "proxy_rows": len(proxy),
        "unchanged": unchanged,
        "split_collisions": collisions,
        "duplicate_proxies": duplicates,
    }
