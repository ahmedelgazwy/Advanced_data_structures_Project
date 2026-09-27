"""URL normalization and domain extraction.

`normalize_url` applies exactly the rules in docs/data.md:

1. remove all whitespace (raw whitespace is invalid inside a URL; 308 rows of
   the Kaggle file contain some),
2. lowercase the scheme and the host (not the userinfo, path, query or
   fragment, which are case-sensitive),
3. strip trailing slashes.

It deliberately does NOT drop the scheme or a leading "www.": both are strongly
label-correlated in the Kaggle dataset (see docs/data.md), and keeping them
keeps our keys comparable with the published PLBF/CLBF setups. The function is
idempotent.
"""

from __future__ import annotations

import re
from functools import lru_cache

import tldextract

_SCHEME = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*)://")
_AUTHORITY = re.compile(r"[^/?#]*")
_WHITESPACE = re.compile(r"\s+")

# Bundled public-suffix snapshot only: deterministic and no network access.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def split_scheme(url: str) -> tuple[str, str]:
    """('http://', rest) or ('', url) when there is no scheme."""
    m = _SCHEME.match(url)
    return (url[: m.end()], url[m.end() :]) if m else ("", url)


def normalize_url(url: str) -> str:
    url = _WHITESPACE.sub("", url)
    prefix, rest = split_scheme(url)
    raw_authority = _AUTHORITY.match(rest).group(0)
    at = raw_authority.rfind("@")
    # Slice with the original length: Unicode lowercasing can change it ("İ").
    authority = raw_authority[: at + 1] + raw_authority[at + 1 :].lower()
    url = prefix.lower() + authority + rest[len(raw_authority) :]
    while url.endswith("/") and not url.endswith("://"):
        url = url[:-1]
    return url


def host_of(url: str) -> str:
    """Host part of a (normalized) URL, without userinfo or port."""
    _, rest = split_scheme(url)
    authority = _AUTHORITY.match(rest).group(0)
    host = authority[authority.rfind("@") + 1 :]
    if host.startswith("["):  # IPv6 literal
        return host[: host.find("]") + 1] if "]" in host else host
    return host.split(":", 1)[0].lower()


@lru_cache(maxsize=None)
def registrable_domain(host: str) -> str:
    """eTLD+1 ("news.bbc.co.uk" -> "bbc.co.uk"); IPs and unknown suffixes map to themselves."""
    parts = _EXTRACT(host)
    if parts.domain and parts.suffix:
        return f"{parts.domain}.{parts.suffix}"
    return host
