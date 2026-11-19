"""Disk caches for fitted models and their scores, so benchmarks stay fast.

Fitting a model and scoring ~300k URLs takes about a minute; building a filter
from cached scores takes well under a second.

* Models: data/cache/models/<key>.bin holds the fitted model's native bytes.
  The key hashes the checksums of the training files (from the dataset
  manifest), the model family, parameters and seed, and the source of
  lbf/models/, so editing a model invalidates its cache.
* Scores: data/cache/scores/<model digest>/<split checksum>.npy, aligned with
  the split file's row order. Only keys, train and val are cached; test and
  shift-set scores are recomputed inside the guarded block on every run.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from lbf.data import splits
from lbf.filters.learned import model_blob, model_registry, restore_model
from lbf.models.base import Model

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def cache_dir() -> Path:
    return splits.data_dir() / "cache"


def build_model(spec: Mapping[str, Any]) -> Model:
    registry = model_registry()
    family = spec["family"]
    if family not in registry:
        raise ValueError(f"unknown model family {family!r}; known: {sorted(registry)}")
    return registry[family](seed=int(spec.get("seed", 0)), **dict(spec.get("params", {})))


def _source_hash() -> str:
    h = hashlib.sha256()
    for path in sorted(MODELS_DIR.glob("*.py")):
        h.update(path.name.encode() + path.read_bytes())
    return h.hexdigest()


def _augmentation_source_hash() -> str:
    path = Path(__file__).resolve().parents[1] / "data" / "augmentation.py"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_checksum(dataset: str, relative: str) -> str:
    return splits.load_manifest(dataset)["files"][relative]["sha256"]


def model_cache_key(dataset: str, spec: Mapping[str, Any]) -> str:
    payload = {
        "keys": file_checksum(dataset, f"processed/{dataset}/keys.csv"),
        "train": file_checksum(dataset, f"processed/{dataset}/negatives_train.csv"),
        "family": spec["family"], "params": dict(spec.get("params", {})), "seed": int(spec.get("seed", 0)),
        "source": _source_hash(),
    }
    augmentation = spec.get("training_augmentation")
    if augmentation is not None:
        payload["training_augmentation"] = dict(augmentation)
        payload["validation"] = file_checksum(dataset, f"processed/{dataset}/negatives_val.csv")
        payload["augmentation_source"] = _augmentation_source_hash()
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def fitted_model(
    dataset: str,
    spec: Mapping[str, Any],
    keys: Sequence[str],
    train: Sequence[str],
    validation: Sequence[str] | None = None,
) -> Model:
    """Fit on keys + training negatives, or reuse the cached fit for this exact setup."""
    training_negatives = list(train)
    augmentation_metadata: dict[str, Any] = {}
    augmentation = spec.get("training_augmentation")
    if augmentation is not None:
        if dataset != "url":
            raise ValueError("training_augmentation currently supports only the URL dataset")
        if validation is None:
            raise ValueError("URL training augmentation needs the full validation split for collision checks")
        if augmentation.get("method") != "url_surface_v1":
            raise ValueError(f"unknown training augmentation {augmentation.get('method')!r}")
        from lbf.data.augmentation import randomize_url_training_negatives

        training_negatives, augmentation_metadata = randomize_url_training_negatives(
            train, keys, validation, int(augmentation.get("seed", 0))
        )
        if len(training_negatives) != len(train):
            raise AssertionError("URL augmentation must preserve the negative training row count")
    if dataset == "synthetic":
        return build_model(spec).fit(keys, training_negatives)
    path = cache_dir() / "models" / f"{spec['family']}-{model_cache_key(dataset, spec)}.bin"
    if path.exists():
        model = restore_model(spec["family"], path.read_bytes())
        metadata = path.with_suffix('.json')
        if metadata.exists():
            model.training_metadata = json.loads(metadata.read_text())
        else:
            model.training_metadata = dict(n_keys=len(keys), n_negatives=len(train), fit_s=None, history=[])
        return model
    start = time.perf_counter()
    model = build_model(spec).fit(keys, training_negatives)
    model.training_metadata = dict(n_keys=len(keys), n_negatives=len(train),
                                   fit_s=time.perf_counter() - start,
                                   history=getattr(model, 'training_history', []),
                                   **({"training_augmentation": augmentation_metadata}
                                      if augmentation is not None else {}))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(model_blob(model, "native"))
    temporary.replace(path)
    path.with_suffix('.json').write_text(json.dumps(model.training_metadata, sort_keys=True))
    return model


def cached_scores(model: Model, digest: str, checksum: str | None, strings: Sequence[str]) -> np.ndarray:
    """Scores of a split under one frozen model; cached when the split has a checksum."""
    if checksum is None:
        return np.asarray(model.score_batch(strings), dtype=np.float64)
    path = cache_dir() / "scores" / digest[:24] / f"{checksum[:24]}.npy"
    if path.exists():
        scores = np.load(path)
        if len(scores) == len(strings):
            return scores
    scores = np.asarray(model.score_batch(strings), dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, scores)
    return scores
