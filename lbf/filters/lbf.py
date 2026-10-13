"""Basic learned Bloom filter (Kraska et al. 2018).

    score(x) >= tau  ->  "in set"
    otherwise        ->  ask the backup Bloom filter, which holds every key below tau

tau and the backup FPR are chosen on tuning negatives to minimise memory for
the target FPR (`lbf.optimize.threshold.optimize_lbf`).

config: model (fitted lbf.models.Model), fpr (target), optional model_format
("native" / "compact"), seed (backup hashing), scores (precomputed `Scores`),
score_margin.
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
from lbf.optimize.threshold import optimize_lbf
from lbf.utils.hashing import Key
from lbf.utils.serialization import check_header, pack_header

_PARAMS = struct.Struct("<dd")  # threshold, score margin


class LearnedBloomFilter(LearnedFilter):
    name = "lbf"
    MAGIC = b"LBFL"
    VERSION = 1

    def __init__(self) -> None:
        super().__init__()
        self.threshold = math.inf
        self.backup = BloomFilter(mode=EMPTY)
        self.plan = None

    def build(
        self,
        keys: Sequence[Key],
        negatives: Sequence[Key] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> "LearnedBloomFilter":
        config = dict(config or {})
        target = float(config["fpr"])
        key_scores, neg_scores = self._prepare(keys, negatives, config)
        self.plan = optimize_lbf(key_scores, neg_scores, target)
        # Same split of the build data, but no tied score sits on the threshold.
        self.threshold = float(separate_thresholds([self.plan.threshold], np.r_[key_scores, neg_scores], "right")[0])
        # Keys just above tau are stored too (score margin), so they need a real backup FPR.
        backup_fpr = self.plan.backup_fpr if self.plan.n_backup else target
        stored = [k for k, s in zip(keys, key_scores) if s < self.threshold + self.margin]
        self.backup = BloomFilter().build(stored, config={"fpr": backup_fpr, "seed": int(config.get("seed", 0))})
        return self

    def contains_scored(self, x: Key, score: float) -> bool:
        return score >= self.threshold or self.backup.contains(x)

    def contains_scored_batch(self, xs: Sequence[Key], scores: np.ndarray) -> np.ndarray:
        out = np.asarray(scores) >= self.threshold
        ask = np.flatnonzero(~out)
        if ask.size:
            out[ask] = self.backup.contains_batch([xs[i] for i in ask])
        return out

    def to_bytes(self) -> bytes:
        return (pack_header(self.MAGIC, self.VERSION) + pack_model(self.model, self._model_blob)
                + _PARAMS.pack(self.threshold, self.margin) + pack_parts([self.backup.to_bytes()]))

    @classmethod
    def from_bytes(cls, blob: bytes) -> "LearnedBloomFilter":
        off = check_header(blob, cls.MAGIC, cls.VERSION)
        f = cls()
        f.model, f._model_blob, off = unpack_model(blob, off)
        f.threshold, f.margin = _PARAMS.unpack_from(blob, off)
        (backup,), off = unpack_parts(blob, off + _PARAMS.size, 1)
        f.backup = BloomFilter.from_bytes(backup)
        return f

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(threshold=self.threshold, backup_keys=self.backup.n, backup_bytes=self.backup.size_bytes())
        if self.plan is not None:
            d.update(backup_fpr=self.plan.backup_fpr, model_fpr=self.plan.model_fpr,
                     key_recall=self.plan.key_recall, expected_fpr=self.plan.expected_fpr)
        return d
