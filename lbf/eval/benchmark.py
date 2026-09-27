"""Benchmark runner: (filter variant, config) -> CSV rows.

    python -m lbf.eval.benchmark experiments/configs/bloom_url.yaml [--overwrite] [--quick]

A config names a dataset, a filter variant, fixed build parameters, a grid
(cartesian product merged into the parameters), seeds, the evaluation sets and
the timing budget. For every (grid point, seed) the filter is built once on
the full key set, checked for false negatives, and then measured on each
evaluation set, producing one row per (variant, model, parameters, seed,
evaluation set).

Evaluation on `split: test` (and on shifted sets) opens the guarded test data;
the access is logged to results/test_access.log. Use `split: val` while
developing.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import itertools
import json
import platform
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

import lbf
from lbf.data import splits
from lbf.eval.metrics import (
    batched_time_ns,
    false_negatives,
    false_positive_count,
    per_query_times_ns,
    summarize_query_times,
    timer_overhead_ns,
    wilson_interval,
)
from lbf.filters import get_filter

ROW_FIELDS = [
    "experiment", "dataset", "variant", "model", "model_bytes", "target_fpr", "params", "seed",
    "eval_set", "n_keys", "n_eval", "memory_bytes", "bits_per_key", "fpr", "fp_count",
    "fpr_ci_low", "fpr_ci_high", "false_negatives", "mean_query_ns", "p99_query_ns",
    "mean_reject_ns", "batch_query_ns", "build_s", "n_timing_queries", "details",
    "timestamp", "code_version", "python", "machine",
]


class FalseNegativeError(AssertionError):
    """A filter rejected one of its own keys: a correctness bug, never a data point."""


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("name", Path(path).stem)
    cfg.setdefault("params", {})
    cfg.setdefault("grid", {})
    cfg.setdefault("seeds", [0])
    cfg.setdefault("eval", {"split": "val", "shifted": []})
    cfg.setdefault("timing", {})
    cfg.setdefault("output", f"results/{cfg['name']}.csv")
    return cfg


def expand_grid(grid: dict[str, list]) -> list[dict[str, Any]]:
    if not grid:
        return [{}]
    names = list(grid)
    return [dict(zip(names, values)) for values in itertools.product(*(grid[n] for n in names))]


def _synthetic(spec: dict[str, Any]) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Random-string dataset for smoke tests and CI (no downloads needed)."""
    rng = np.random.default_rng(spec.get("seed", 0))
    n_keys, n_neg = int(spec.get("n_keys", 10_000)), int(spec.get("n_negatives", 20_000))
    raw = rng.integers(0, 2**63, size=n_keys + 2 * n_neg, dtype=np.int64)
    strings = [f"{v:x}" for v in raw]
    keys = [f"k{s}" for s in strings[:n_keys]]
    train = [f"n{s}" for s in strings[n_keys : n_keys + n_neg]]
    evals = {"synthetic": [f"n{s}" for s in strings[n_keys + n_neg :]]}
    return keys, train, evals


def load_data(cfg: dict[str, Any]) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """(keys, training negatives, {eval set name: negatives})."""
    dataset = cfg["dataset"]
    if dataset == "synthetic":
        return _synthetic(cfg.get("synthetic", {}))
    if not splits.is_available(dataset):
        raise FileNotFoundError(f"dataset {dataset!r} is not prepared; run: python -m lbf.data.prepare {dataset}")
    keys = splits.load_keys(dataset)
    train = splits.load_negatives(dataset, "train")
    split = cfg["eval"].get("split", "val")
    shifted = cfg["eval"].get("shifted", []) or []
    if shifted == "all":
        shifted = splits.list_shifted(dataset)
    guarded = split == "test" or bool(shifted)
    reason = f"benchmark {cfg['name']}: split={split} shifted={shifted}"
    with splits.test_set_access(reason) if guarded else nullcontext():
        evals = {split: splits.load_negatives(dataset, split)}
        for name in shifted:
            evals[f"shift:{name}"] = splits.load_shifted(dataset, name)
    return keys, train, evals


def _code_version() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
            cwd=splits.REPO_ROOT,
        ).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                               cwd=splits.REPO_ROOT).stdout.strip()
        return f"{lbf.__version__}+{sha}{'.dirty' if dirty else ''}"
    except (OSError, subprocess.CalledProcessError):
        return f"{lbf.__version__}+nogit"


def run_one(
    cfg: dict[str, Any],
    params: dict[str, Any],
    seed: int,
    keys: list[str],
    train: list[str],
    evals: dict[str, list[str]],
    overhead_ns: float,
) -> list[dict[str, Any]]:
    filter_cls = get_filter(cfg["variant"])
    t0 = time.perf_counter()
    filt = filter_cls().build(keys, train, {**params, "seed": seed})
    build_s = time.perf_counter() - t0

    fn = false_negatives(filt, keys)
    if fn:
        raise FalseNegativeError(f"{cfg['variant']} {params} seed={seed}: {fn} false negatives on the key set")

    memory = filt.size_bytes()
    model = getattr(filt, "model", None)
    n_timing = int(cfg["timing"].get("n_queries", 10_000))
    repeats = int(cfg["timing"].get("repeats", 3))
    base = {
        "experiment": cfg["name"],
        "dataset": cfg["dataset"],
        "variant": cfg["variant"],
        "model": getattr(model, "name", "none"),
        "model_bytes": model.size_bytes() if model is not None else 0,
        "target_fpr": params.get("fpr", ""),
        "params": json.dumps(params, sort_keys=True),
        "seed": seed,
        "n_keys": len(keys),
        "memory_bytes": memory,
        "bits_per_key": 8 * memory / len(keys),
        "false_negatives": fn,
        "build_s": build_s,
        "details": json.dumps(filt.describe(), sort_keys=True),
        "code_version": _code_version(),
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()} {platform.processor()}",
    }
    rows = []
    rng = np.random.default_rng(seed)
    for name, negatives in evals.items():
        fp = false_positive_count(filt, negatives)
        lo, hi = wilson_interval(fp, len(negatives))
        pick = rng.choice(len(negatives), size=min(n_timing, len(negatives)), replace=False)
        sample = [negatives[i] for i in pick]
        times, answers = per_query_times_ns(filt.contains, sample)
        rows.append(
            {
                **base,
                "eval_set": name,
                "n_eval": len(negatives),
                "fpr": fp / len(negatives),
                "fp_count": fp,
                "fpr_ci_low": lo,
                "fpr_ci_high": hi,
                **summarize_query_times(times, answers, overhead_ns),
                "batch_query_ns": batched_time_ns(filt.contains_batch, sample, repeats),
                "n_timing_queries": len(sample),
                "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
            }
        )
    return rows


def write_rows(rows: Iterable[dict[str, Any]], output: Path, overwrite: bool) -> pd.DataFrame:
    df = pd.DataFrame(list(rows), columns=ROW_FIELDS)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not overwrite:
        existing = pd.read_csv(output, nrows=0).columns.tolist()
        if existing != ROW_FIELDS:
            raise ValueError(f"{output} has a different header; use --overwrite or another output path")
        df.to_csv(output, mode="a", header=False, index=False, lineterminator="\n")
    else:
        df.to_csv(output, index=False, lineterminator="\n")
    return df


def run_config(cfg: dict[str, Any], overwrite: bool = False, output: str | None = None) -> pd.DataFrame:
    keys, train, evals = load_data(cfg)
    overhead = timer_overhead_ns()
    rows = []
    points = expand_grid(cfg["grid"])
    for i, point in enumerate(points):
        params = {**cfg["params"], **point}
        for seed in cfg["seeds"]:
            rows.extend(run_one(cfg, params, int(seed), keys, train, evals, overhead))
        print(f"[{cfg['name']}] {i + 1}/{len(points)} {params} done", file=sys.stderr)
    out = Path(output or cfg["output"])
    if not out.is_absolute():
        out = splits.REPO_ROOT / out
    return write_rows(rows, out, overwrite)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="YAML experiment config")
    parser.add_argument("--overwrite", action="store_true", help="replace the output CSV instead of appending")
    parser.add_argument("--output", help="override the config's output path")
    parser.add_argument("--quick", action="store_true", help="one seed and 1,000 timing queries (smoke run)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.quick:
        cfg["seeds"] = cfg["seeds"][:1]
        cfg["timing"]["n_queries"] = 1_000
    df = run_config(cfg, overwrite=args.overwrite, output=args.output)
    summary = df.groupby(["variant", "target_fpr", "eval_set"])[["memory_bytes", "fpr", "mean_query_ns"]].mean()
    print(summary.to_string())


if __name__ == "__main__":
    main()
