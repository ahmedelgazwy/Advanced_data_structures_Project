"""Download raw datasets into data/raw/ and record provenance.

Every download is logged in data/raw/MANIFEST.json with its URL, size,
SHA-256 and date, so the processed splits can be traced to exact inputs.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests

from lbf.data.splits import data_dir


@dataclass(frozen=True)
class Source:
    url: str
    filename: str
    homepage: str
    description: str
    member: str | None = None  # file to extract when the download is a zip


SOURCES: dict[str, Source] = {
    "malicious_urls": Source(
        # Public Kaggle endpoint; same file the CLBF code fetches with the Kaggle CLI.
        url="https://www.kaggle.com/api/v1/datasets/download/sid321axn/malicious-urls-dataset",
        filename="malicious-urls-dataset.zip",
        member="malicious_phish.csv",
        homepage="https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset",
        description="651,191 URLs labelled benign / defacement / phishing / malware (Siddhartha, 2021)",
    ),
    "tranco": Source(
        url="https://tranco-list.eu/top-1m.csv.zip",
        filename="tranco-top-1m.csv.zip",
        member="top-1m.csv",
        homepage="https://tranco-list.eu/",
        description="Tranco top-1M domain ranking (research-oriented top-sites list), latest daily list",
    ),
    "phiusiil": Source(
        url="https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
        filename="phiusiil.zip",
        member="PhiUSIIL_Phishing_URL_Dataset.csv",
        homepage="https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
        description="PhiUSIIL phishing URL dataset (Prasad & Chandra, 2024): legitimate + phishing URLs",
    ),
    "english_words": Source(
        url="https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt",
        filename="words_alpha.txt",
        homepage="https://github.com/dwyl/english-words",
        description="~370k English words, letters only (dwyl/english-words, Unlicense)",
    ),
}


def raw_dir() -> Path:
    return data_dir() / "raw"


def _manifest_path() -> Path:
    return raw_dir() / "MANIFEST.json"


def _load_manifest() -> dict:
    path = _manifest_path()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def fetch(name: str, force: bool = False) -> Path:
    """Download a source (if missing) and return the path of the usable file."""
    src = SOURCES[name]
    folder = raw_dir() / name
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / src.filename
    if force or not target.exists():
        tmp = target.with_suffix(target.suffix + ".part")
        h = hashlib.sha256()
        size = 0
        with requests.get(src.url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as fh:
                for block in resp.iter_content(1 << 20):
                    fh.write(block)
                    h.update(block)
                    size += len(block)
        tmp.replace(target)
        manifest = _load_manifest()
        manifest[name] = {
            "url": src.url,
            "homepage": src.homepage,
            "description": src.description,
            "file": f"{name}/{src.filename}",
            "bytes": size,
            "sha256": h.hexdigest(),
            "downloaded_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }
        _manifest_path().write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if src.member is None:
        return target
    extracted = folder / src.member
    if force or not extracted.exists():
        with zipfile.ZipFile(target) as zf:
            members = {Path(m).name: m for m in zf.namelist()}
            if src.member not in members:
                raise FileNotFoundError(f"{src.member} not in {target.name}; members: {sorted(members)}")
            extracted.write_bytes(zf.read(members[src.member]))
    return extracted


def provenance(name: str) -> dict:
    return _load_manifest().get(name, {})


if __name__ == "__main__":
    for source in SOURCES:
        print(source, "->", fetch(source))
