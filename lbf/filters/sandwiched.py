"""Sandwiched learned Bloom filter (Mitzenmacher 2018).

    initial Bloom filter (all keys)  --miss-->  "not in set"
    score(x) >= tau                  -->        "in set"
    otherwise                        -->        backup Bloom filter (keys below tau)

The initial and backup FPRs come from Mitzenmacher's optimum (Eq. 2), applied
at every candidate threshold on the tuning negatives
(`lbf.optimize.threshold.optimize_sandwich`). When the initial filter does not
pay off it gets no bits and the structure reduces to the basic LBF.

config: as for `LearnedBloomFilter`.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Mapping, Sequence

import numpy as np

from lbf.filters.bloom import EMPTY, BloomFilter
from lbf.filters.learned import (
    LearnedFilter,
    pack_model,
    pack_parts,
    separate_thresholds,
    unpack_model,
    unpack_parts,
)
from lbf.optimize.threshold import optimize_sandwich
from lbf.utils.hashing import Key
from lbf.utils.serialization import check_header, pack_header

_PARAMS = struct.Struct("<dd")  # threshold, score margin


class SandwichedLBF(LearnedFilter):
    name = "sandwiched"
    MAGIC = b"LBFS"
    VERSION = 1

    def __init__(self) -> None:
        super().__init__()
        self.threshold = math.inf
        self.initial = BloomFilter.always_true()
        self.backup = BloomFilter(mode=EMPTY)
        self.plan = None

    def build(
        self,
        keys: Sequence[Key],
        negatives: Sequence[Key] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> "SandwichedLBF":
        config = dict(config or {})
        target = float(config["fpr"])
        seed = int(config.get("seed", 0))
        key_scores, neg_scores = self._prepare(keys, negatives, config)
        self.plan = optimize_sandwich(key_scores, neg_scores, target)
        # Same split of the build data, but no tied score sits on the threshold.
        self.threshold = float(separate_thresholds([self.plan.threshold], np.r_[key_scores, neg_scores], "right")[0])
        # Distinct seeds keep the two filters' hash positions independent.
        self.initial = BloomFilter().build(keys, config={"fpr": self.plan.initial_fpr, "seed": seed})
        backup_fpr = self.plan.backup_fpr if self.plan.n_backup else target
        stored = [k for k, s in zip(keys, key_scores) if s < self.threshold + self.margin]
        self.backup = BloomFilter().build(stored, config={"fpr": backup_fpr, "seed": seed + 1})
        return self

    def contains_scored(self, x: Key, score: float) -> bool:
        if not self.initial.contains(x):
            return False
        return score >= self.threshold or self.backup.contains(x)

    def contains(self, x: Key) -> bool:
        if not self.initial.contains(x):
            return False
        return self.model.score(x) >= self.threshold or self.backup.contains(x)

    def contains_batch(self, xs: Sequence[Key]) -> np.ndarray:
        xs = list(xs)
        out = self.initial.contains_batch(xs)
        active = np.flatnonzero(out)
        if active.size:
            scores = self.model.score_batch([xs[i] for i in active])
            ask = active[scores < self.threshold]
            if ask.size:
                out[ask] = self.backup.contains_batch([xs[i] for i in ask])
        return out

    def contains_scored_batch(self, xs: Sequence[Key], scores: np.ndarray) -> np.ndarray:
        out = self.initial.contains_batch(xs)
        scores = np.asarray(scores)
        ask = np.flatnonzero(out & (scores < self.threshold))
        if ask.size:
            out[ask] = self.backup.contains_batch([xs[i] for i in ask])
        return out

    def to_bytes(self) -> bytes:
        return (pack_header(self.MAGIC, self.VERSION) + pack_model(self.model, self._model_blob)
                + _PARAMS.pack(self.threshold, self.margin)
                + pack_parts([self.initial.to_bytes(), self.backup.to_bytes()]))

    @classmethod
    def from_bytes(cls, blob: bytes) -> "SandwichedLBF":
        off = check_header(blob, cls.MAGIC, cls.VERSION)
        f = cls()
        f.model, f._model_blob, off = unpack_model(blob, off)
        f.threshold, f.margin = _PARAMS.unpack_from(blob, off)
        (initial, backup), off = unpack_parts(blob, off + _PARAMS.size, 2)
        f.initial, f.backup = BloomFilter.from_bytes(initial), BloomFilter.from_bytes(backup)
        return f

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(threshold=self.threshold, initial_bytes=self.initial.size_bytes(),
                 backup_keys=self.backup.n, backup_bytes=self.backup.size_bytes())
        if self.plan is not None:
            d.update(initial_fpr=self.plan.initial_fpr, backup_fpr=self.plan.backup_fpr,
                     model_fpr=self.plan.model_fpr, key_recall=self.plan.key_recall,
                     expected_fpr=self.plan.expected_fpr)
        return d
