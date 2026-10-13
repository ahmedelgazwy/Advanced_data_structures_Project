"""Partitioned learned Bloom filter (PLBF; Vaidya et al. 2021, built with fast PLBF).

The score range is split into k regions with thresholds t_0 = 0 < ... < t_k = 1.
Region i has its own backup Bloom filter at FPR f_i, holding the keys whose
score falls in (t_{i-1}, t_i]. Regions with f_i = 1 need no bits and answer
"in set". Thresholds and FPRs come from `lbf.optimize.partition`, fitted on the
tuning negatives.

config: model, and either fpr (target FPR; minimise memory) or backup_bits
(budget; minimise FPR, the Fast PLBF paper's framework). Optional: segments
(N, default 1000), regions (k, default 5), smoothing (default 0, paper-era raw
counts), model_format, seed, scores, score_margin.
"""

from __future__ import annotations

import struct
from typing import Any, Mapping, Sequence

import numpy as np

from lbf.filters.bloom import EMPTY, BloomFilter
from lbf.filters.learned import (
    LearnedFilter,
    covered_regions,
    pack_model,
    pack_parts,
    region_index,
    separate_thresholds,
    unpack_model,
    unpack_parts,
)
from lbf.optimize.partition import optimize_partition
from lbf.utils.hashing import Key
from lbf.utils.serialization import check_header, pack_header

_PARAMS = struct.Struct("<dI")  # score margin, number of regions
_MIN_FPR = 1e-12  # floor for regions planned at f = 0 that still receive margin keys


class PartitionedLBF(LearnedFilter):
    name = "plbf"
    MAGIC = b"LBFP"
    VERSION = 1

    def __init__(self) -> None:
        super().__init__()
        self.boundaries = np.array([0.0, 1.0])
        self.filters: list[BloomFilter] = [BloomFilter(mode=EMPTY)]
        self.plan = None

    def build(
        self,
        keys: Sequence[Key],
        negatives: Sequence[Key] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> "PartitionedLBF":
        config = dict(config or {})
        target = config.get("fpr")
        budget = config.get("backup_bits")
        key_scores, neg_scores = self._prepare(keys, negatives, config)
        self.plan = optimize_partition(
            key_scores, neg_scores,
            n_segments=int(config.get("segments", 1000)), n_regions=int(config.get("regions", 5)),
            target_fpr=None if target is None else float(target),
            memory_bits=None if budget is None else float(budget),
            smoothing=float(config.get("smoothing", 0.0)),
        )
        self.boundaries = np.asarray(self.plan.boundaries, dtype=np.float64).copy()
        self.boundaries[1:-1] = separate_thresholds(self.boundaries[1:-1], np.r_[key_scores, neg_scores], "left")
        lo, hi = covered_regions(self.boundaries, key_scores, self.margin)
        seed = int(config.get("seed", 0))
        self.filters = []
        for region, fpr in enumerate(self.plan.region_fpr, start=1):
            members = [keys[i] for i in np.flatnonzero((lo <= region) & (hi >= region))]
            if fpr >= 1:
                bf = BloomFilter.always_true(seed + region)
            else:
                bf = BloomFilter().build(members, config={"fpr": max(float(fpr), _MIN_FPR), "seed": seed + region})
            self.filters.append(bf)
        return self

    @property
    def regions(self) -> int:
        return len(self.filters)

    def contains_scored(self, x: Key, score: float) -> bool:
        region = int(region_index(self.boundaries, np.array([score]))[0])
        return self.filters[region - 1].contains(x)

    def contains_scored_batch(self, xs: Sequence[Key], scores: np.ndarray) -> np.ndarray:
        region = region_index(self.boundaries, np.asarray(scores, dtype=np.float64))
        out = np.zeros(len(xs), dtype=bool)
        for r, bf in enumerate(self.filters, start=1):
            idx = np.flatnonzero(region == r)
            if idx.size:
                out[idx] = bf.contains_batch([xs[i] for i in idx])
        return out

    def to_bytes(self) -> bytes:
        return (pack_header(self.MAGIC, self.VERSION) + pack_model(self.model, self._model_blob)
                + _PARAMS.pack(self.margin, self.regions) + self.boundaries.astype("<f8").tobytes()
                + pack_parts([bf.to_bytes() for bf in self.filters]))

    @classmethod
    def from_bytes(cls, blob: bytes) -> "PartitionedLBF":
        off = check_header(blob, cls.MAGIC, cls.VERSION)
        f = cls()
        f.model, f._model_blob, off = unpack_model(blob, off)
        f.margin, k = _PARAMS.unpack_from(blob, off)
        off += _PARAMS.size
        f.boundaries = np.frombuffer(blob, dtype="<f8", count=k + 1, offset=off).astype(np.float64)
        parts, _ = unpack_parts(blob, off + 8 * (k + 1), k)
        f.filters = [BloomFilter.from_bytes(p) for p in parts]
        return f

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(boundaries=[round(float(t), 6) for t in self.boundaries],
                 region_keys=[bf.n for bf in self.filters],
                 backup_bytes=sum(bf.size_bytes() for bf in self.filters))
        if self.plan is not None:
            d.update(region_fpr=[float(f) for f in self.plan.region_fpr], expected_fpr=self.plan.expected_fpr,
                     planned_backup_bits=self.plan.bits, segments=self.plan.segments)
        return d
