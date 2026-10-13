"""Adaptive learned Bloom filter (Ada-BF; Dai & Shrivastava, NeurIPS 2020).

One shared bit array of m bits. Scores are split into g groups; a key in group
j is inserted with K_j hash probes, and a query in group j checks the same K_j
probes. Low-score groups (mostly negatives) use many probes, high-score groups
few, and the top group uses K = 0, answering "in set" directly.

As in the paper, consecutive groups hold a constant ratio c of tuning
negatives (p_j / p_{j+1} = c), and K_j = K_max - (j - 1), so g = K_max + 1.
For a target FPR the bit count is the smallest m with

    E[FPR] = sum_j p_j * (1 - exp(-sum_i n_i K_i / m)) ** K_j  <=  F,

where p_j is the tuning-negative share of group j and n_i the keys in group i.
(K_max, c) is chosen by grid search for the least memory. Double-hashing
probes are nested (the first K' probes of a key are a prefix of its first K),
so a key near a group boundary is inserted with the larger probe count and is
found from either side.

config: model, fpr (target). Optional: k_max (list or int, default 1..16),
c (list or float), model_format, seed, scores, score_margin.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Mapping, Sequence

import numpy as np
import xxhash

from lbf.filters.learned import (
    LearnedFilter,
    covered_regions,
    pack_model,
    region_index,
    separate_thresholds,
    unpack_model,
)
from lbf.utils.hashing import MASK64, Key, hash_pairs, probe_positions_batch, to_bytes
from lbf.utils.serialization import check_header, pack_header

_PARAMS = struct.Struct("<dQQI")  # score margin, m bits, seed, groups
K_MAX_GRID = tuple(range(1, 17))
C_GRID = (1.05, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0)


def group_boundaries(neg_scores: np.ndarray, groups: int, ratio: float) -> np.ndarray:
    """Score thresholds t_0 = 0 < ... < t_g = 1 with negative shares decaying by `ratio`."""
    shares = ratio ** -np.arange(groups, dtype=np.float64)
    cum = np.clip(np.cumsum(shares / shares.sum())[:-1], 0.0, 1.0)  # rounding can overshoot 1
    inner = np.quantile(np.asarray(neg_scores, dtype=np.float64), cum)
    return np.r_[0.0, np.maximum.accumulate(inner), 1.0]


def expected_fpr(m: float, neg_share: np.ndarray, key_counts: np.ndarray, probes: np.ndarray) -> float:
    fill = 1.0 - math.exp(-float((key_counts * probes).sum()) / m)
    return float((neg_share * fill ** probes).sum())


def min_bits(neg_share: np.ndarray, key_counts: np.ndarray, probes: np.ndarray, target: float) -> float:
    """Smallest m with expected FPR <= target (inf if the K = 0 groups alone exceed it)."""
    if neg_share[probes == 0].sum() > target:
        return math.inf
    if (key_counts * probes).sum() == 0:
        return 0.0
    lo, hi = 1.0, float(max(1.0, (key_counts * probes).sum()))
    while expected_fpr(hi, neg_share, key_counts, probes) > target:
        lo, hi = hi, hi * 2
        if hi > 1e13:
            return math.inf
    for _ in range(64):
        mid = (lo + hi) / 2
        if expected_fpr(mid, neg_share, key_counts, probes) > target:
            lo = mid
        else:
            hi = mid
    return math.ceil(hi)


class AdaptiveLBF(LearnedFilter):
    name = "adabf"
    MAGIC = b"LBFA"
    VERSION = 1

    def __init__(self) -> None:
        super().__init__()
        self.boundaries = np.array([0.0, 1.0])
        self.probes = np.array([0], dtype=np.uint8)
        self.m = 0
        self.seed = 0
        self._bits = bytearray()
        self.plan: dict[str, Any] = {}

    def build(
        self,
        keys: Sequence[Key],
        negatives: Sequence[Key] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> "AdaptiveLBF":
        config = dict(config or {})
        target = float(config["fpr"])
        key_scores, neg_scores = self._prepare(keys, negatives, config)
        k_grid = np.atleast_1d(config.get("k_max", K_MAX_GRID)).astype(int)
        c_grid = np.atleast_1d(config.get("c", C_GRID)).astype(float)

        best = None
        for k_max in k_grid:
            groups = int(k_max) + 1
            probes = k_max - np.arange(groups)
            for c in c_grid:
                t = group_boundaries(neg_scores, groups, float(c))
                neg_share = np.bincount(region_index(t, neg_scores), minlength=groups + 1)[1:] / len(neg_scores)
                key_counts = np.bincount(region_index(t, key_scores), minlength=groups + 1)[1:].astype(np.float64)
                bits = min_bits(neg_share, key_counts, probes.astype(np.float64), target)
                if best is None or bits < best[0]:
                    best = (bits, t, probes, float(c), int(k_max), neg_share, key_counts)
        if best is None or not math.isfinite(best[0]):
            raise ValueError("no (K_max, c) setting reaches the target FPR")
        bits, t, probes, c, k_max, neg_share, key_counts = best
        t = t.copy()
        t[1:-1] = separate_thresholds(t[1:-1], np.r_[key_scores, neg_scores], "left")
        self.boundaries, self.probes = t, probes.astype(np.uint8)
        self.m, self.seed = max(int(bits), 1), int(config.get("seed", 0))
        self.plan = dict(k_max=k_max, c=c, planned_bits=bits,
                         expected_fpr=expected_fpr(self.m, neg_share, key_counts, probes.astype(np.float64)))
        self._insert(keys, key_scores)
        return self

    def _insert(self, keys: Sequence[Key], key_scores: np.ndarray) -> None:
        lo, _ = covered_regions(self.boundaries, key_scores, self.margin)
        k_key = self.probes[lo - 1].astype(np.int64)  # lowest covered group has the most probes
        bits = np.zeros(self.m, dtype=np.uint8)
        for start in range(0, len(keys), 1 << 17):
            chunk = slice(start, start + (1 << 17))
            h1, h2 = hash_pairs(keys[chunk], self.seed)
            pos = probe_positions_batch(h1, h2, self.m, int(self.probes.max()))
            use = np.arange(pos.shape[1])[None, :] < k_key[chunk][:, None]
            bits[pos[use]] = 1
        self._bits = bytearray(np.packbits(bits, bitorder="little").tobytes())

    def contains_scored(self, x: Key, score: float) -> bool:
        k = int(self.probes[int(region_index(self.boundaries, np.array([score]))[0]) - 1])
        if k == 0:
            return True
        d = xxhash.xxh3_128_intdigest(x.encode() if isinstance(x, str) else to_bytes(x), seed=self.seed)
        m = self.m
        a = (d & MASK64) % m
        b = 1 + (d >> 64) % (m - 1) if m > 1 else 0
        bits = self._bits
        for _ in range(k):
            if not (bits[a >> 3] >> (a & 7)) & 1:
                return False
            a += b
            if a >= m:
                a -= m
        return True

    def contains_scored_batch(self, xs: Sequence[Key], scores: np.ndarray) -> np.ndarray:
        k_q = self.probes[region_index(self.boundaries, np.asarray(scores, dtype=np.float64)) - 1].astype(np.int64)
        out = np.ones(len(xs), dtype=bool)
        ask = np.flatnonzero(k_q > 0)
        if ask.size:
            arr = np.frombuffer(self._bits, dtype=np.uint8)
            h1, h2 = hash_pairs([xs[i] for i in ask], self.seed)
            pos = probe_positions_batch(h1, h2, self.m, int(self.probes.max()))
            hit = (arr[pos >> np.uint64(3)] >> (pos & np.uint64(7)).astype(np.uint8)) & 1
            need = np.arange(pos.shape[1])[None, :] < k_q[ask][:, None]
            out[ask] = (hit.astype(bool) | ~need).all(axis=1)
        return out

    def to_bytes(self) -> bytes:
        return (pack_header(self.MAGIC, self.VERSION) + pack_model(self.model, self._model_blob)
                + _PARAMS.pack(self.margin, self.m, self.seed, len(self.probes))
                + self.boundaries.astype("<f8").tobytes() + self.probes.astype(np.uint8).tobytes()
                + bytes(self._bits))

    @classmethod
    def from_bytes(cls, blob: bytes) -> "AdaptiveLBF":
        off = check_header(blob, cls.MAGIC, cls.VERSION)
        f = cls()
        f.model, f._model_blob, off = unpack_model(blob, off)
        f.margin, f.m, f.seed, groups = _PARAMS.unpack_from(blob, off)
        off += _PARAMS.size
        f.boundaries = np.frombuffer(blob, dtype="<f8", count=groups + 1, offset=off).astype(np.float64)
        off += 8 * (groups + 1)
        f.probes = np.frombuffer(blob, dtype=np.uint8, count=groups, offset=off).copy()
        f._bits = bytearray(blob[off + groups :])
        if len(f._bits) != (f.m + 7) // 8:
            raise ValueError("Ada-BF bit array has the wrong length")
        return f

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(m_bits=self.m, groups=len(self.probes), boundaries=[round(float(t), 6) for t in self.boundaries],
                 **{k: v for k, v in self.plan.items()})
        return d
