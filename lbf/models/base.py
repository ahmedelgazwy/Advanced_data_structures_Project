"""Interface every classifier implements, plus a no-signal stub model.

The stub lets filter code (Phase 4) be developed and property-tested before
the real classifiers exist: an LBF driven by `HashStubModel` sees scores that
carry no information, so it must never beat a plain Bloom filter.
"""

from __future__ import annotations

import struct
from abc import ABC, abstractmethod
from typing import ClassVar, Sequence

import numpy as np

from lbf.utils.hashing import Key, uniform_hash
from lbf.utils.serialization import check_header, pack_header


class Model(ABC):
    name: ClassVar[str] = "model"

    @abstractmethod
    def fit(self, keys: Sequence[Key], negatives: Sequence[Key]) -> "Model":
        """Train on the key set (label 1) and training negatives (label 0)."""

    @abstractmethod
    def score_batch(self, xs: Sequence[Key]) -> np.ndarray:
        """Scores in [0, 1] for many inputs (float64 array)."""

    def score(self, x: Key) -> float:
        return float(self.score_batch([x])[0])

    @abstractmethod
    def to_bytes(self) -> bytes:
        """Serialized weights after any quantization; this is what memory counts."""

    def size_bytes(self) -> int:
        return len(self.to_bytes())

    def latency_ns(self, queries: Sequence[Key], batched: bool = False) -> float:
        """Mean wall-clock ns per query, one at a time or as one batch."""
        from lbf.eval.metrics import batched_time_ns, per_query_times_ns

        if batched:
            return batched_time_ns(self.score_batch, queries)
        times, _ = per_query_times_ns(self.score, queries)
        return float(times.mean())


class HashStubModel(Model):
    """Scores are a keyed hash of the input: uniform on [0, 1), no signal."""

    name = "hash_stub"
    MAGIC = b"LBFM"
    VERSION = 1

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, keys: Sequence[Key], negatives: Sequence[Key]) -> "HashStubModel":
        return self

    def score_batch(self, xs: Sequence[Key]) -> np.ndarray:
        return uniform_hash(list(xs), self.seed)

    def to_bytes(self) -> bytes:
        return pack_header(self.MAGIC, self.VERSION) + struct.pack("<Q", self.seed)

    @classmethod
    def from_bytes(cls, blob: bytes) -> "HashStubModel":
        off = check_header(blob, cls.MAGIC, cls.VERSION)
        return cls(struct.unpack_from("<Q", blob, off)[0])
