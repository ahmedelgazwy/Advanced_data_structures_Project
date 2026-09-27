"""Classic Bloom filter: a real bit array probed by XXH3-128 double hashing.

Sizing for n keys at target false-positive rate p (Bloom 1970):

    m = ceil(n * ln(1/p) / ln(2)^2) bits,   k = max(1, round((m / n) * ln 2)),

about 1.44 * log2(1/p) bits per key. Besides the normal mode the filter has two
degenerate modes that learned variants need for their backup filters:
EMPTY (no keys; rejects everything, 0 bits) and ALL (target FPR >= 1; accepts
everything, 0 bits).
"""

from __future__ import annotations

import math
import struct
from typing import Any, Mapping, Sequence

import numpy as np
import xxhash

from lbf.filters.base import Filter
from lbf.utils.hashing import (
    MASK64,
    Key,
    hash_pairs,
    probe_positions_batch,
    to_bytes,
)
from lbf.utils.serialization import check_header, pack_header

NORMAL, EMPTY, ALL = 0, 1, 2
_MODES = {NORMAL: "normal", EMPTY: "empty", ALL: "all"}
_BODY = struct.Struct("<BHQQQ")  # mode, k, seed, m_bits, n_inserted
_CHUNK = 1 << 17  # keys hashed per vectorised step (bounds temporary memory)
_LN2 = math.log(2.0)


def optimal_params(n: int, fpr: float) -> tuple[int, int]:
    """(m_bits, k) minimising memory for n keys at target FPR `fpr`."""
    if n < 0:
        raise ValueError("n must be >= 0")
    if not fpr > 0:
        raise ValueError("target FPR must be > 0")
    if n == 0 or fpr >= 1:
        return 0, 0
    m = math.ceil(n * math.log(1.0 / fpr) / _LN2**2)
    return m, max(1, round(m / n * _LN2))


def theoretical_fpr(m: int, k: int, n: int) -> float:
    """Standard approximation (1 - e^{-kn/m})^k of a filter's FPR."""
    if n == 0:
        return 0.0
    if m == 0:
        return 1.0
    return (1.0 - math.exp(-k * n / m)) ** k


class BloomFilter(Filter):
    name = "bloom"
    MAGIC = b"LBFB"
    VERSION = 1

    def __init__(self, m_bits: int = 0, k: int = 0, seed: int = 0, *, mode: int | None = None):
        if m_bits < 0 or k < 0:
            raise ValueError("m_bits and k must be >= 0")
        if mode is None:
            mode = NORMAL if m_bits > 0 else EMPTY
        if mode not in _MODES:
            raise ValueError(f"unknown mode {mode}")
        if mode == NORMAL:
            if m_bits <= 0 or k <= 0:
                raise ValueError("a normal Bloom filter needs m_bits > 0 and k > 0")
            if m_bits >= 1 << 40 or k >= 1 << 16:
                raise ValueError("m_bits must be < 2**40 and k < 2**16")
        else:
            m_bits, k = 0, 0
        self.m = int(m_bits)
        self.k = int(k)
        self.seed = int(seed) & MASK64
        self.mode = mode
        self.n = 0
        self._bits = bytearray((self.m + 7) // 8)

    # ------------------------------------------------------------ constructors
    @classmethod
    def for_fpr(cls, n: int, fpr: float, seed: int = 0) -> "BloomFilter":
        if fpr >= 1:
            return cls(seed=seed, mode=ALL)
        m, k = optimal_params(n, fpr)
        return cls(m, k, seed) if m else cls(seed=seed, mode=EMPTY)

    @classmethod
    def for_bits(cls, n: int, bits_per_key: float, seed: int = 0) -> "BloomFilter":
        """Filter with round(n * bits_per_key) bits and the matching optimal k."""
        if bits_per_key < 0:
            raise ValueError("bits_per_key must be >= 0")
        m = round(n * bits_per_key)
        if n == 0:
            return cls(seed=seed, mode=EMPTY)
        if m == 0:
            return cls(seed=seed, mode=ALL)
        return cls(m, max(1, round(m / n * _LN2)), seed)

    def build(
        self,
        keys: Sequence[Key],
        negatives: Sequence[Key] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> "BloomFilter":
        """Size the filter from `config` and insert every key.

        config takes exactly one of `fpr`, `bits_per_key` or `m_bits` (with an
        optional `k`), plus an optional `seed`. Without a sizing key the
        filter keeps its current size. Negatives are ignored.
        """
        config = dict(config or {})
        seed = int(config.get("seed", self.seed))
        sizing = [s for s in ("fpr", "bits_per_key", "m_bits") if s in config]
        if len(sizing) > 1:
            raise ValueError(f"give only one of fpr / bits_per_key / m_bits, got {sizing}")
        n = len(keys)
        if sizing == ["fpr"]:
            fresh = BloomFilter.for_fpr(n, float(config["fpr"]), seed)
        elif sizing == ["bits_per_key"]:
            fresh = BloomFilter.for_bits(n, float(config["bits_per_key"]), seed)
        elif sizing == ["m_bits"]:
            m = int(config["m_bits"])
            if n == 0:
                fresh = BloomFilter(seed=seed, mode=EMPTY)  # nothing to store: no bits needed
            elif m == 0:
                fresh = BloomFilter(seed=seed, mode=ALL)
            else:
                fresh = BloomFilter(m, int(config.get("k") or max(1, round(m / n * _LN2))), seed)
        else:
            fresh = BloomFilter(self.m, self.k, seed, mode=self.mode)
        self.__dict__.update(fresh.__dict__)
        self.add_batch(keys)
        return self

    @classmethod
    def always_true(cls, seed: int = 0) -> "BloomFilter":
        return cls(seed=seed, mode=ALL)

    # ---------------------------------------------------------------- inserts
    def add(self, key: Key) -> None:
        self.add_batch([key])

    def add_batch(self, keys: Sequence[Key]) -> None:
        keys = keys if isinstance(keys, (list, tuple)) else list(keys)
        if not keys:
            return
        if self.mode == EMPTY:
            raise ValueError("cannot insert into an EMPTY Bloom filter (it has no bits); size it first")
        self.n += len(keys)
        if self.mode == ALL:
            return
        bits = np.unpackbits(np.frombuffer(self._bits, dtype=np.uint8), count=self.m, bitorder="little")
        for start in range(0, len(keys), _CHUNK):
            h1, h2 = hash_pairs(keys[start : start + _CHUNK], self.seed)
            bits[probe_positions_batch(h1, h2, self.m, self.k).ravel()] = 1
        self._bits[:] = np.packbits(bits, bitorder="little").tobytes()

    # ---------------------------------------------------------------- queries
    def contains(self, x: Key) -> bool:
        if self.mode != NORMAL:
            return self.mode == ALL
        d = xxhash.xxh3_128_intdigest(x.encode() if isinstance(x, str) else to_bytes(x), seed=self.seed)
        m = self.m
        a = (d & MASK64) % m
        b = 1 + (d >> 64) % (m - 1) if m > 1 else 0
        bits = self._bits
        for _ in range(self.k):
            if not (bits[a >> 3] >> (a & 7)) & 1:
                return False
            a += b
            if a >= m:
                a -= m
        return True

    def contains_batch(self, xs: Sequence[Key]) -> np.ndarray:
        xs = xs if isinstance(xs, (list, tuple)) else list(xs)
        if self.mode != NORMAL:
            return np.full(len(xs), self.mode == ALL, dtype=bool)
        arr = np.frombuffer(self._bits, dtype=np.uint8)
        out = np.empty(len(xs), dtype=bool)
        for start in range(0, len(xs), _CHUNK):
            h1, h2 = hash_pairs(xs[start : start + _CHUNK], self.seed)
            pos = probe_positions_batch(h1, h2, self.m, self.k)
            hit = (arr[pos >> np.uint64(3)] >> (pos & np.uint64(7)).astype(np.uint8)) & 1
            out[start : start + len(h1)] = hit.all(axis=1)
        return out

    def __contains__(self, x: Key) -> bool:
        return self.contains(x)

    # ------------------------------------------------------------------ stats
    @property
    def bits_per_key(self) -> float:
        return self.m / self.n if self.n else float("inf") if self.m else 0.0

    def fill_ratio(self) -> float:
        if not self.m:
            return 0.0
        ones = int(np.unpackbits(np.frombuffer(self._bits, dtype=np.uint8)).sum())
        return ones / self.m

    def expected_fpr(self) -> float:
        if self.mode != NORMAL:
            return 1.0 if self.mode == ALL else 0.0
        return theoretical_fpr(self.m, self.k, self.n)

    def describe(self) -> dict[str, Any]:
        return {"m_bits": self.m, "k": self.k, "mode": _MODES[self.mode], "expected_fpr": self.expected_fpr()}

    # ---------------------------------------------------------- serialization
    def to_bytes(self) -> bytes:
        return (
            pack_header(self.MAGIC, self.VERSION)
            + _BODY.pack(self.mode, self.k, self.seed, self.m, self.n)
            + bytes(self._bits)
        )

    @classmethod
    def from_bytes(cls, blob: bytes) -> "BloomFilter":
        off = check_header(blob, cls.MAGIC, cls.VERSION)
        mode, k, seed, m, n = _BODY.unpack_from(blob, off)
        payload = blob[off + _BODY.size :]
        if len(payload) != (m + 7) // 8:
            raise ValueError(f"bit array has {len(payload)} bytes, expected {(m + 7) // 8}")
        bf = cls(m, k, seed, mode=mode)
        bf.n = n
        bf._bits[:] = payload
        return bf

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BloomFilter) and self.to_bytes() == other.to_bytes()

    def __repr__(self) -> str:
        return f"BloomFilter(m={self.m}, k={self.k}, n={self.n}, mode={_MODES[self.mode]}, seed={self.seed})"
