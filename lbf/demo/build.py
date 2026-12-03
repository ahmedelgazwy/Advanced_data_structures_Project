"""Build the demo's filters once and save them for the Streamlit app (demo/app.py).

    python -m lbf.demo.build              # about 5 minutes; needs `python -m lbf.data.prepare url`

Uses the development protocol only: filters are tuned on half of the validation negatives, and
false-positive rates are measured on the other half and on its `https://www.` rewrite (the
validation-derived shift proxy of the prefix-augmentation runs). The test split and the shift sets are never opened.

Writes demo/artifacts/filters/<id>.bin (each filter's own serialization, model included) and
demo/artifacts/metadata.json (sizes, measured rates, example URLs, model-format sizes).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from lbf.data import splits
from lbf.data.augmentation import validation_surface_proxy
from lbf.eval.benchmark import _code_version, load_data, prepare_model
from lbf.filters import REGISTRY, BloomFilter
from lbf.filters.learned import Scores, blob_digest

ARTIFACTS = splits.REPO_ROOT / "demo" / "artifacts"
TARGETS = (0.001, 0.005, 0.01, 0.02, 0.05)
# One model for the four single-model filters, so they differ only in how they use its score.
SINGLE_MODEL = {"family": "gbdt", "seed": 0, "params": {"n_estimators": 13}, "format": "q8"}
# CLBF keeps a prefix of a 280-tree model; q8 is the format the compression-aware `auto` always chose.
CLBF_MODEL = {"family": "gbdt", "seed": 0, "params": {"n_estimators": 280}, "format": "q8"}
SINGLE_VARIANTS = ("lbf", "sandwiched", "plbf", "adabf")
PLBF_PARAMS = {"segments": 1000, "regions": 5}
CLBF_LAMBDAS = (0.99, 0.999)  # extra CLBF builds at 0.1% and 1% for the speed-vs-memory slider
NAMES = {"bloom": "Bloom filter", "lbf": "Basic LBF", "sandwiched": "Sandwiched LBF", "plbf": "PLBF",
         "adabf": "Ada-BF", "clbf": "CLBF"}
EXAMPLE_SITES = ["google.com", "https://www.wikipedia.org", "https://www.ontariotechu.ca",
                 "https://www.github.com/ahmedelgazwy", "en.wikipedia.org/wiki/bloom_filter",
                 "http://paypal-account-verify-login.com/secure"]


def _readable(s: str) -> bool:
    return s.isascii() and s.isprintable() and "." in s and 15 <= len(s) <= 80


def _examples(data, rng: np.random.Generator) -> list[dict[str, Any]]:
    import pandas as pd

    keys = pd.read_csv(splits.data_dir() / "processed" / "url" / "keys.csv", na_filter=False, dtype=str)
    out = []
    for kind in ("phishing", "defacement", "malware"):
        pool = keys[(keys["type"] == kind) & keys["key"].map(_readable)]["key"].tolist()
        for url in rng.choice(pool, size=2, replace=False):
            out.append({"url": str(url), "label": f"malicious ({kind})", "is_key": True})
    benign = [u for u in data.evals["val_holdout"] if _readable(u)]
    for url in rng.choice(benign, size=4, replace=False):
        out.append({"url": str(url), "label": "benign (held-out validation)", "is_key": False})
    key_set = set(data.keys)
    from lbf.data.normalize import normalize_url

    for url in EXAMPLE_SITES:
        out.append({"url": url, "label": "typed by hand", "is_key": normalize_url(url) in key_set})
    return out


def _save(out: Path, fid: str, f) -> None:
    (out / "filters").mkdir(parents=True, exist_ok=True)
    (out / "filters" / f"{fid}.bin").write_bytes(f.to_bytes())


def _entry(fid: str, variant: str, target: float, f, model_spec, n_keys: int, val_fpr: float, proxy_fpr: float,
           build_s: float, **extra) -> dict[str, Any]:
    d = f.describe()
    memory = f.size_bytes()
    return {"id": fid, "variant": variant, "name": NAMES[variant], "target_fpr": target,
            "memory_bytes": memory, "model_bytes": int(d.get("model_bytes", 0) or 0),
            "bits_per_key": 8 * memory / n_keys, "val_fpr": val_fpr, "proxy_fpr": proxy_fpr,
            "build_s": round(build_s, 2), "model": model_spec,
            # the plan is not serialized with the filter, so keep its description for the app
            "describe": {k: v for k, v in d.items() if k != "format_report"}, **extra}


def build(out: Path = ARTIFACTS, targets=TARGETS, seed: int = 0) -> dict[str, Any]:
    t_start = time.perf_counter()
    cfg = {"name": "demo", "dataset": "url", "eval": {"split": "val", "shifted": []}}
    data = load_data(cfg)  # keys, train, tune (half of val) and val_holdout; never test
    holdout = data.evals["val_holdout"]
    proxy, proxy_meta = validation_surface_proxy(holdout, data.keys, data.train, data.validation or [])
    n = len(data.keys)
    entries: list[dict[str, Any]] = []
    print(f"data: {n:,} keys, {len(data.tune):,} tuning and {len(holdout):,} held-out negatives, "
          f"{len(proxy):,} proxy URLs", flush=True)

    for t in targets:  # the classic filter
        t0 = time.perf_counter()
        f = BloomFilter().build(data.keys, config={"fpr": t, "seed": seed})
        fid = f"bloom_{t}"
        _save(out, fid, f)
        entries.append(_entry(fid, "bloom", t, f, None, n, float(f.contains_batch(holdout).mean()),
                              float(f.contains_batch(proxy).mean()), time.perf_counter() - t0))

    def learned(variant, t, ctx, staged=False, params=None, fid=None, **extra):
        config = {"fpr": t, "seed": seed, "model": ctx.model, "model_format": ctx.format, **(params or {})}
        if staged:
            s = ctx.staged()
            config["staged_scores"] = Scores(blob_digest(ctx.blob), s["keys"], s["tune"])
        else:
            config["scores"] = Scores(blob_digest(ctx.blob), ctx.scores["keys"], ctx.scores["tune"])
        t0 = time.perf_counter()
        f = REGISTRY[variant]().build(data.keys, data.tune, config)
        build_s = time.perf_counter() - t0
        if staged:
            val = f.contains_scored_batch(holdout, ctx.staged_eval("val_holdout", f.depth)) if f.depth else \
                f.contains_batch(holdout)
        else:
            val = f.contains_scored_batch(holdout, ctx.scores["val_holdout"])
        fid = fid or f"{variant}_{t}"
        _save(out, fid, f)
        entries.append(_entry(fid, variant, t, f, ctx.spec, n, float(np.mean(val)),
                              float(f.contains_batch(proxy).mean()), build_s, **extra))
        print(f"  {fid}: {f.size_bytes() / 1000:.1f} KB", flush=True)
        return f

    ctx = prepare_model(cfg, SINGLE_MODEL, data)
    for variant in SINGLE_VARIANTS:
        for t in targets:
            learned(variant, t, ctx, params=PLBF_PARAMS if variant == "plbf" else None)

    ctx = prepare_model(cfg, CLBF_MODEL, data)
    for t in targets:
        f = learned("clbf", t, ctx, staged=True, lam=1.0, depth=None)
        entries[-1]["depth"] = f.depth
        entries[-1]["expected_trees"] = f.plan.expected_trees
    for t in (0.001, 0.01):
        for lam in CLBF_LAMBDAS:
            f = learned("clbf", t, ctx, staged=True, params={"lam": lam}, fid=f"clbf_{t}_lam{lam}", lam=lam)
            entries[-1]["depth"] = f.depth
            entries[-1]["expected_trees"] = f.plan.expected_trees
    formats = {}
    for fmt in ("native", "compact", "quantized", "q16", "q8"):
        formats[fmt] = len(ctx.model.to_bytes(fmt))
    del ctx

    # Prefix augmentation: PLBF with the original model vs the prefix-augmented model (the frozen choices).
    idea3 = yaml.safe_load((splits.REPO_ROOT / "experiments" / "configs" / "final_idea3_url.yaml").read_text())
    for run in idea3["runs"]:
        if run["variant"] != "plbf":
            continue
        treatment = "augmented" if "training_augmentation" in run["model"] else "original"
        ctx = prepare_model(cfg, run["model"], data)
        for t in run["grid"]["fpr"]:
            if t in targets:
                learned("plbf", t, ctx, params=run.get("params"), fid=f"idea3_plbf_{treatment}_{t}",
                        idea3=treatment)
        del ctx

    meta = {"built": _dt.datetime.now().isoformat(timespec="seconds"), "code_version": _code_version(),
            "dataset": "url", "n_keys": n, "n_tune": len(data.tune), "n_val_holdout": len(holdout),
            "n_proxy": len(proxy), "proxy": proxy_meta, "single_model": SINGLE_MODEL, "clbf_model": CLBF_MODEL,
            "clbf_model_format_bytes": formats, "filters": entries,
            "examples": _examples(data, np.random.default_rng(20261128)),
            "build_s": round(time.perf_counter() - t_start, 1)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    print(f"wrote {len(entries)} filters to {out} in {meta['build_s']} s", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    build(args.out)


if __name__ == "__main__":
    main()
