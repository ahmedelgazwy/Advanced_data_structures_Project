"""Shared machinery for learned filters.

A learned filter scores a query with a classifier, then uses the score to decide
which backup Bloom filter to consult (or to answer directly). Two rules keep
every variant free of false negatives:

1. **Score with exactly the stored model.** `freeze_model` serializes the model
   in the chosen format (native or compact) and restores it, and only the
   restored copy is used, both when building and when answering queries.
   Compact formats may round weights (INT8 neural models move scores by up to
   about 0.56), so building with the unrounded model could strand a key below
   its threshold.
2. **Cover decision boundaries.** A key whose score lies within `SCORE_MARGIN`
   of a boundary is stored on both sides of it, so tiny floating-point
   differences between batched and single-query scoring cannot turn a key into
   a false negative.

Memory is `len(to_bytes())`, which includes the serialized model. Benchmarks
can pass precomputed `Scores` to skip re-scoring; they are accepted only when
their digest matches the frozen model's bytes.
"""

from __future__ import annotations

import hashlib
import struct
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from lbf.filters.base import Filter
from lbf.models.base import Model
from lbf.utils.hashing import Key

SCORE_MARGIN = 1e-6


def model_registry() -> dict[str, type[Model]]:
    """Model classes by their `name`, for restoring serialized filters."""
    from lbf.models import CharacterCNN, CharacterGRU, CharGBDTModel, GBDTModel, HashStubModel, TinyTransformer

    registry = {cls.name: cls for cls in (HashStubModel, GBDTModel, CharGBDTModel, CharacterCNN, CharacterGRU,
                                          TinyTransformer)}
    registry.update(_EXTRA_MODELS)
    return registry


_EXTRA_MODELS: dict[str, type[Model]] = {}


def register_model(cls: type[Model]) -> type[Model]:
    """Make a model class restorable by learned filters (e.g. test doubles)."""
    _EXTRA_MODELS[cls.name] = cls
    return cls


def model_blob(model: Model, fmt: str | None) -> bytes:
    """Serialized model in `fmt` ("native", "compact" or None for the model's default)."""
    try:
        return model.to_bytes(fmt) if fmt else model.to_bytes()
    except TypeError:  # models with a single format take no argument
        if fmt in (None, "native"):
            return model.to_bytes()
        raise ValueError(f"model {model.name!r} has no {fmt!r} format") from None


def restore_model(name: str, blob: bytes) -> Model:
    registry = model_registry()
    if name not in registry:
        raise ValueError(f"unknown model {name!r}; known: {sorted(registry)}")
    return registry[name].from_bytes(blob)


def freeze_model(model: Model, fmt: str | None) -> tuple[Model, bytes]:
    """(restored model, its bytes): the representation a filter must score with."""
    blob = model_blob(model, fmt)
    return restore_model(model.name, blob), blob


def blob_digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class Scores:
    """Scores of the build keys and tuning negatives under one serialized model."""

    digest: str
    keys: np.ndarray
    negatives: np.ndarray


def compute_scores(model: Model, blob: bytes, keys: Sequence[Key], negatives: Sequence[Key]) -> Scores:
    return Scores(blob_digest(blob), np.asarray(model.score_batch(keys)), np.asarray(model.score_batch(negatives)))


# ------------------------------------------------------------------ framing
def pack_parts(parts: Sequence[bytes]) -> bytes:
    """Length-prefixed concatenation."""
    return b"".join(struct.pack("<I", len(p)) + p for p in parts)


def unpack_parts(blob: bytes, offset: int, count: int) -> tuple[list[bytes], int]:
    parts = []
    for _ in range(count):
        if len(blob) < offset + 4:
            raise ValueError("truncated filter payload")
        (size,) = struct.unpack_from("<I", blob, offset)
        offset += 4
        if len(blob) < offset + size:
            raise ValueError("truncated filter payload")
        parts.append(bytes(blob[offset : offset + size]))
        offset += size
    return parts, offset


def pack_model(model: Model, blob: bytes) -> bytes:
    return pack_parts([model.name.encode("utf-8"), blob])


def unpack_model(blob: bytes, offset: int) -> tuple[Model, bytes, int]:
    (name, model_bytes), offset = unpack_parts(blob, offset, 2)
    return restore_model(name.decode("utf-8"), model_bytes), model_bytes, offset


# --------------------------------------------------------------- base class
class LearnedFilter(Filter):
    """Base for filters that route queries by a classifier score."""

    def __init__(self) -> None:
        self.model: Model | None = None
        self.model_format: str | None = None
        self._model_blob = b""
        self.margin = SCORE_MARGIN

    def _prepare(
        self, keys: Sequence[Key], negatives: Sequence[Key] | None, config: Mapping[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Freeze the configured model and return (key scores, tuning-negative scores)."""
        if "model" not in config:
            raise ValueError(f"{self.name} needs config['model'] (a fitted lbf.models.Model)")
        if not negatives:
            raise ValueError(f"{self.name} needs tuning negatives to choose its thresholds")
        self.model_format = config.get("model_format")
        self.model, self._model_blob = freeze_model(config["model"], self.model_format)
        self.margin = float(config.get("score_margin", SCORE_MARGIN))
        scores = config.get("scores")
        if scores is None:
            return np.asarray(self.model.score_batch(keys)), np.asarray(self.model.score_batch(negatives))
        if scores.digest != blob_digest(self._model_blob):
            raise ValueError("precomputed scores were made by a different model or model format")
        if len(scores.keys) != len(keys) or len(scores.negatives) != len(negatives):
            raise ValueError("precomputed scores do not match the keys/negatives given")
        return np.asarray(scores.keys, dtype=np.float64), np.asarray(scores.negatives, dtype=np.float64)

    @property
    def model_bytes(self) -> int:
        return len(self._model_blob)

    # ---------------------------------------------------------------- queries
    @abstractmethod
    def contains_scored(self, x: Key, score: float) -> bool:
        """Membership answer for x given its model score."""

    @abstractmethod
    def contains_scored_batch(self, xs: Sequence[Key], scores: np.ndarray) -> np.ndarray:
        """Vectorized `contains_scored`."""

    def contains(self, x: Key) -> bool:
        return self.contains_scored(x, self.model.score(x))

    def contains_batch(self, xs: Sequence[Key]) -> np.ndarray:
        xs = xs if isinstance(xs, (list, tuple)) else list(xs)
        if not xs:
            return np.zeros(0, dtype=bool)
        return self.contains_scored_batch(xs, np.asarray(self.model.score_batch(xs)))

    def describe(self) -> dict[str, Any]:
        return {"model": self.model.name if self.model else None, "model_format": self.model_format,
                "model_bytes": self.model_bytes}


def separate_thresholds(thresholds: np.ndarray, scores: np.ndarray, ties: str) -> np.ndarray:
    """Move thresholds into the middle of the gap between the distinct scores around them.

    The partition of `scores` is unchanged, but no score sits on a boundary
    unless two distinct scores are closer than the gap allows. This matters
    because models on coarse features (20 count features for URLs) give
    thousands of keys the *same* score as a tuning negative; a threshold taken
    from that score would put all of them within `SCORE_MARGIN` of the boundary
    and duplicate them into both sides' filters.

    ties="left":  a score equal to the threshold belongs to the lower side (s <= t),
                  as in region lookups and CLBF branching (s > t exits).
    ties="right": it belongs to the upper side (s >= t), as in the LBF rule s >= tau.
    """
    t = np.array(thresholds, dtype=np.float64, copy=True)
    u = np.unique(np.asarray(scores, dtype=np.float64))
    if not len(u):
        return t
    # A threshold at or beyond the extreme scores has no gap on one side: move it half the
    # outermost gap outside the range. (A CLBF branch threshold taken from the top tied score
    # once stored 190k keys on both paths.)
    below = u[0] - (u[1] - u[0] if len(u) > 1 else max(abs(u[0]), 1.0)) / 2
    above = u[-1] + (u[-1] - u[-2] if len(u) > 1 else max(abs(u[-1]), 1.0)) / 2
    for i, x in enumerate(t):
        if not np.isfinite(x):
            continue
        if ties == "left":
            j = int(np.searchsorted(u, x, side="right")) - 1  # u[j] <= x < u[j+1]
            if j < 0:
                t[i] = below if below < u[0] else x
            elif j == len(u) - 1:
                t[i] = above if above > u[-1] else x
            else:
                mid = (u[j] + u[j + 1]) / 2
                t[i] = mid if u[j] <= mid < u[j + 1] else u[j]
        else:
            j = int(np.searchsorted(u, x, side="left"))  # u[j-1] < x <= u[j]
            if j == 0:
                t[i] = below if below < u[0] else x
            elif j == len(u):
                t[i] = above if above > u[-1] else x
            else:
                mid = (u[j - 1] + u[j]) / 2
                t[i] = mid if u[j - 1] < mid <= u[j] else u[j]
    return t


def region_index(boundaries: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """1-based region of each score for boundaries t_0 = 0 < ... < t_k = 1 (score in (t_{i-1}, t_i])."""
    idx = np.searchsorted(boundaries, scores, side="left")
    return np.clip(idx, 1, len(boundaries) - 1)


def covered_regions(boundaries: np.ndarray, scores: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest region each key must be stored in, given the score margin."""
    lo = region_index(boundaries, np.clip(scores - margin, 0.0, 1.0))
    hi = region_index(boundaries, np.clip(scores + margin, 0.0, 1.0))
    return lo, hi
