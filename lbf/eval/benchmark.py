"""Benchmark runner: (filter variant, model, config) -> CSV rows.

    python -m lbf.eval.benchmark experiments/configs/lbf_url_dev.yaml [--overwrite] [--quick]

A config names a dataset, a filter `variant` with fixed `params`, a `grid`
(cartesian product merged into the params), `seeds`, the evaluation sets and
the timing budget. Learned variants also take `model` (or a list `models`):
{family, params, seed, format: native | compact}. A `runs` list sweeps several
variants in one experiment; each entry overrides any top-level key.

Data use (the evaluation protocol):
* models are fitted on keys + negatives_train (cached on disk, see model_cache);
* thresholds and partitions are tuned on validation negatives;
* `eval.split: val` (development) tunes on a fixed half of val and measures FPR
  on the other half ("val_holdout"), so development never opens the test set;
* `eval.split: test` (final benchmark) tunes on all of val and measures on test
  and the shift sets inside the guarded, logged block.

For every (model, variant, grid point, seed) the filter is built once and
checked for false negatives on every key (with cached scores, plus a spot check
through the live single-query path), then measured on each evaluation set:
one row per (variant, model, params, seed, evaluation set). Per-query timing
runs the live model; `timing.seeds` limits it to some seeds (default: all),
which keeps learned-filter sweeps fast because model inference dominates.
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

import lbf
from lbf.data import splits
from lbf.data.augmentation import validation_surface_proxy
from lbf.eval.metrics import (
    batched_time_ns,
    false_negatives,
    false_positive_count,
    per_query_times_ns,
    summarize_query_times,
    timer_overhead_ns,
    wilson_interval,
)
from lbf.eval.model_cache import cached_scores, file_checksum, fitted_model
from lbf.filters import get_filter
from lbf.filters.learned import LearnedFilter, Scores, blob_digest, freeze_model

ROW_FIELDS = [
    "experiment", "dataset", "variant", "model", "model_bytes", "target_fpr", "params", "seed",
    "eval_set", "n_keys", "n_eval", "memory_bytes", "bits_per_key", "fpr", "fp_count",
    "fpr_ci_low", "fpr_ci_high", "false_negatives", "mean_query_ns", "p99_query_ns",
    "mean_reject_ns", "batch_query_ns", "build_s", "n_timing_queries", "details",
    "timestamp", "code_version", "python", "machine", "model_format", "model_config",
]
HOLDOUT_SEED = 20_260_927  # fixed, so every method is tuned and measured on the same val halves
LIVE_KEY_CHECKS = 200


AUTO = "auto"  # model format chosen by the filter (idea 1, clbf only)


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


# ------------------------------------------------------------------- data
@dataclass
class Data:
    keys: list[str]
    train: list[str]
    tune: list[str]
    evals: dict[str, list[str]]
    # How to get each set's scores: split checksum (for caching) and row indices into it.
    sources: dict[str, tuple[str | None, np.ndarray | None]] = field(default_factory=dict)
    validation: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _synthetic(spec: dict[str, Any]) -> Data:
    """Random-string dataset for smoke tests and CI (no downloads needed)."""
    rng = np.random.default_rng(spec.get("seed", 0))
    n_keys, n_neg = int(spec.get("n_keys", 10_000)), int(spec.get("n_negatives", 20_000))
    raw = rng.integers(0, 2**63, size=n_keys + 3 * n_neg, dtype=np.int64)
    strings = [f"{v:x}" for v in raw]
    keys = [f"k{s}" for s in strings[:n_keys]]
    neg = [f"n{s}" for s in strings[n_keys:]]
    return Data(keys, neg[:n_neg], neg[n_neg : 2 * n_neg], {"synthetic": neg[2 * n_neg :]})


def load_data(cfg: dict[str, Any]) -> Data:
    dataset = cfg["dataset"]
    if dataset == "synthetic":
        return _synthetic(cfg.get("synthetic", {}))
    if not splits.is_available(dataset):
        raise FileNotFoundError(f"dataset {dataset!r} is not prepared; run: python -m lbf.data.prepare {dataset}")
    keys = splits.load_keys(dataset)
    train = splits.load_negatives(dataset, "train")
    val = splits.load_negatives(dataset, "val")
    checksum = {s: file_checksum(dataset, f"processed/{dataset}/{f}")
                for s, f in [("keys", "keys.csv"), ("train", "negatives_train.csv"), ("val", "negatives_val.csv")]}
    split = cfg["eval"].get("split", "val")
    shifted = cfg["eval"].get("shifted", []) or []
    validation_proxy = cfg["eval"].get("validation_proxy")
    if validation_proxy and (split != "val" or dataset != "url" or shifted):
        raise ValueError("validation_surface_proxy is restricted to URL development runs with eval.split=val")
    if validation_proxy not in (None, "url_https_www"):
        raise ValueError(f"unknown validation proxy {validation_proxy!r}")
    if shifted == "all":
        shifted = splits.list_shifted(dataset)
    data = Data(keys, train, val, {}, {"keys": (checksum["keys"], None)}, validation=val)
    if split == "val":
        order = np.random.default_rng(HOLDOUT_SEED).permutation(len(val))
        tune_idx, hold_idx = np.sort(order[: len(val) // 2]), np.sort(order[len(val) // 2 :])
        data.tune = [val[i] for i in tune_idx]
        data.evals["val_holdout"] = [val[i] for i in hold_idx]
        data.sources.update(tune=(checksum["val"], tune_idx), val_holdout=(checksum["val"], hold_idx))
        if validation_proxy:
            proxy, proxy_metadata = validation_surface_proxy(
                data.evals["val_holdout"], keys, train, val
            )
            data.evals["val_shift_proxy"] = proxy
            data.metadata["validation_proxy"] = proxy_metadata
    elif split == "test":
        data.sources["tune"] = (checksum["val"], None)
    else:
        raise ValueError("eval.split must be 'val' (development) or 'test' (final benchmark)")
    if split == "test" or shifted:
        reason = f"benchmark {cfg['name']}: split={split} shifted={shifted}"
        with splits.test_set_access(reason):
            if split == "test":
                data.evals["test"] = splits.load_negatives(dataset, "test")
            for name in shifted:
                data.evals[f"shift:{name}"] = splits.load_shifted(dataset, name)
    return data


# ------------------------------------------------------------------ models
@dataclass
class ModelContext:
    spec: dict[str, Any]
    model: Any  # the fitted model, as trained
    frozen: Any  # restored from `blob`: the representation filters score with
    blob: bytes  # its bytes in the configured format
    scores: dict[str, np.ndarray]  # "keys", "tune", and every eval set, under the frozen model
    fit_s: float
    data: Data
    _staged: dict[str, np.ndarray] | None = None
    _staged_eval: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def format(self) -> str:
        return self.spec.get("format", "native")

    def staged(self) -> dict[str, np.ndarray]:
        """Per-tree raw scores (n, trees) of the keys and tuning negatives, for planning cascades."""
        if self._staged is None:
            if not hasattr(self.frozen, "staged_raw_scores"):
                raise ValueError(f"model family {self.spec['family']!r} has no per-tree scores (clbf needs gbdt)")
            self._staged = {"keys": self.frozen.staged_raw_scores(self.data.keys),
                            "tune": self.frozen.staged_raw_scores(self.data.tune)}
        return self._staged

    def staged_eval(self, name: str, depth: int) -> np.ndarray:
        """Per-tree scores of an evaluation set, only as many trees as a cascade uses (saves memory)."""
        cached = self._staged_eval.get(name)
        if cached is None or cached.shape[1] < depth:
            strings = self.data.evals[name]
            cached = (self.frozen.staged_raw_scores(strings, depth) if depth else np.zeros((len(strings), 0)))
            self._staged_eval[name] = cached
        return cached[:, :depth]


def prepare_model(cfg: dict[str, Any], spec: dict[str, Any], data: Data) -> ModelContext:
    t0 = time.perf_counter()
    model = fitted_model(cfg["dataset"], spec, data.keys, data.train, validation=data.validation)
    if spec.get("format") == AUTO:  # the filter picks (and freezes) the format itself
        return ModelContext(dict(spec), model, model, b"", {}, time.perf_counter() - t0, data)
    frozen, blob = freeze_model(model, spec.get("format", "native"))
    digest = blob_digest(blob)
    full_val: dict[str, np.ndarray] = {}

    def scores_for(name: str, strings: list[str]) -> np.ndarray:
        checksum, idx = data.sources.get(name, (None, None))
        if checksum is None:
            return np.asarray(frozen.score_batch(strings), dtype=np.float64)
        if idx is None:
            return cached_scores(frozen, digest, checksum, strings)
        if checksum not in full_val:  # val halves are slices of one cached val score array
            full_val[checksum] = cached_scores(frozen, digest, checksum, splits.load_negatives(cfg["dataset"], "val"))
        return full_val[checksum][idx]

    scores = {"keys": scores_for("keys", data.keys), "tune": scores_for("tune", data.tune)}
    for name, strings in data.evals.items():
        scores[name] = scores_for(name, strings)
    return ModelContext(dict(spec), model, frozen, blob, scores, time.perf_counter() - t0, data)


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


# -------------------------------------------------------------------- runs
def run_one(
    cfg: dict[str, Any],
    params: dict[str, Any],
    seed: int,
    data: Data,
    ctx: ModelContext | None,
    overhead_ns: float,
    timed: bool = True,
) -> list[dict[str, Any]]:
    filter_cls = get_filter(cfg["variant"])
    learned = issubclass(filter_cls, LearnedFilter)
    if learned and ctx is None:
        raise ValueError(f"variant {cfg['variant']!r} needs a `model` in the config")
    config = {**params, "seed": seed}
    staged = learned and getattr(filter_cls, "score_kind", "final") == "staged"
    auto = learned and ctx.format == AUTO
    if auto and not staged:
        raise ValueError(f"model format {AUTO!r} is only for clbf (idea 1), not {cfg['variant']!r}")
    scores = {} if auto else ctx.staged() if staged else (ctx.scores if learned else {})
    if auto:
        config.update(model=ctx.model, model_format=AUTO)
    elif learned:
        given = Scores(blob_digest(ctx.blob), scores["keys"], scores["tune"])
        config.update(model=ctx.model, model_format=ctx.format, **{"staged_scores" if staged else "scores": given})
    t0 = time.perf_counter()
    filt = filter_cls().build(data.keys, data.tune, config)
    build_s = time.perf_counter() - t0

    if auto:
        fn = int((~filt.contains_batch(data.keys)).sum())
        rng = np.random.default_rng(seed)
        spot = rng.choice(len(data.keys), size=min(LIVE_KEY_CHECKS, len(data.keys)), replace=False)
        fn += sum(not filt.contains(data.keys[i]) for i in spot)
    elif learned:
        fn = int((~filt.contains_scored_batch(data.keys, scores["keys"])).sum())
        rng = np.random.default_rng(seed)
        spot = rng.choice(len(data.keys), size=min(LIVE_KEY_CHECKS, len(data.keys)), replace=False)
        fn += sum(not filt.contains(data.keys[i]) for i in spot)
    else:
        fn = false_negatives(filt, data.keys)
    if fn:
        raise FalseNegativeError(f"{cfg['variant']} {params} seed={seed}: {fn} false negatives on the key set")

    memory = filt.size_bytes()
    desc = filt.describe()
    planned = desc.get("planned_bits")
    if planned and cfg["variant"] == "adabf":  # Ada-BF plans its bit array only; CLBF plans model + filters
        planned += 8 * desc.get("model_bytes", 0)
    if planned and memory > 1.05 * planned / 8 + 1024:  # e.g. keys duplicated across a threshold
        print(f"WARNING {cfg['variant']} {params} seed={seed}: built {memory:,} B vs planned {planned / 8:,.0f} B",
              file=sys.stderr, flush=True)
    n_timing = int(cfg["timing"].get("n_queries", 10_000))
    repeats = int(cfg["timing"].get("repeats", 3))
    base = {
        "experiment": cfg["name"],
        "dataset": cfg["dataset"],
        "variant": cfg["variant"],
        "model": ctx.spec["family"] if ctx else "none",
        "model_bytes": filt.model_bytes if learned else 0,
        "model_format": ctx.format if ctx else "",
        "model_config": json.dumps(ctx.spec, sort_keys=True) if ctx else "",
        "target_fpr": params.get("fpr", ""),
        "params": json.dumps(params, sort_keys=True),
        "seed": seed,
        "n_keys": len(data.keys),
        "memory_bytes": memory,
        "bits_per_key": 8 * memory / len(data.keys),
        "false_negatives": fn,
        "build_s": build_s,
        "details": json.dumps({**filt.describe(), "development_data": data.metadata,
                               **({"model_fit_and_score_s": ctx.fit_s,
                               "candidate_model_bytes": len(ctx.blob),
                               "training": getattr(ctx.model, 'training_metadata', {})} if ctx else {})},
                              sort_keys=True, default=float),
        "code_version": _code_version(),
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()} {platform.processor()}",
    }
    rows = []
    rng = np.random.default_rng(seed)
    for name, negatives in data.evals.items():
        if auto:
            fp = int(filt.contains_batch(negatives).sum())
        elif learned:
            given = ctx.staged_eval(name, filt.depth) if staged else scores[name]
            fp = int(filt.contains_scored_batch(negatives, given).sum())
        else:
            fp = false_positive_count(filt, negatives)
        lo, hi = wilson_interval(fp, len(negatives))
        timing = {"mean_query_ns": np.nan, "p99_query_ns": np.nan, "mean_reject_ns": np.nan,
                  "batch_query_ns": np.nan, "n_timing_queries": 0}
        if timed:
            pick = rng.choice(len(negatives), size=min(n_timing, len(negatives)), replace=False)
            sample = [negatives[i] for i in pick]
            times, answers = per_query_times_ns(filt.contains, sample, warmup=min(50, len(sample)))
            timing = {**summarize_query_times(times, answers, overhead_ns),
                      "batch_query_ns": batched_time_ns(filt.contains_batch, sample, repeats),
                      "n_timing_queries": len(sample)}
        rows.append({
            **base,
            "eval_set": name,
            "n_eval": len(negatives),
            "fpr": fp / len(negatives),
            "fp_count": fp,
            "fpr_ci_low": lo,
            "fpr_ci_high": hi,
            **timing,
            "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        })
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


def _runs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [{**cfg, **run} for run in cfg.get("runs") or [{}]]


def _model_specs(run: dict[str, Any]) -> list[dict[str, Any] | None]:
    if not issubclass(get_filter(run["variant"]), LearnedFilter):
        return [None]
    specs = run.get("models") or ([run["model"]] if run.get("model") else [])
    if not specs:
        raise ValueError(f"variant {run['variant']!r} needs `model` or `models` in the config")
    return specs


def run_config(cfg: dict[str, Any], overwrite: bool = False, output: str | None = None) -> pd.DataFrame:
    data = load_data(cfg)
    overhead = timer_overhead_ns()
    contexts: dict[str, ModelContext] = {}
    runs = _runs(cfg)
    last_use = {json.dumps(spec, sort_keys=True): i for i, run in enumerate(runs)
                for spec in _model_specs(run) if spec is not None}
    rows = []
    for run_index, run in enumerate(runs):
        timing_seeds = set(run["timing"].get("seeds", run["seeds"]))
        for spec in _model_specs(run):
            ctx = None
            key = json.dumps(spec, sort_keys=True) if spec is not None else None
            if spec is not None:
                if key not in contexts:
                    contexts[key] = prepare_model(cfg, spec, data)
                ctx = contexts[key]
            for point in expand_grid(run["grid"]):
                params = {**run["params"], **point}
                for seed in run["seeds"]:
                    rows.extend(run_one(run, params, int(seed), data, ctx, overhead, timed=seed in timing_seeds))
                label = f"{spec['family']}/{spec.get('format', 'native')} {spec.get('params', {})}" if spec else "-"
                print(f"[{cfg['name']}] {run['variant']} {label} {params} done", file=sys.stderr, flush=True)
            if key is not None and last_use[key] == run_index:
                del contexts[key]  # free scores (CLBF's per-tree matrices are ~0.5 GB) once no later run needs them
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
        cfg["timing"]["n_queries"] = min(1_000, int(cfg["timing"].get("n_queries", 1_000)))
        for run in cfg.get("runs") or []:
            run.pop("seeds", None)
    df = run_config(cfg, overwrite=args.overwrite, output=args.output)
    summary = df.groupby(["variant", "model", "model_format", "target_fpr", "eval_set"], dropna=False)[
        ["memory_bytes", "fpr", "mean_query_ns"]].mean()
    print(summary.to_string())


if __name__ == "__main__":
    main()
