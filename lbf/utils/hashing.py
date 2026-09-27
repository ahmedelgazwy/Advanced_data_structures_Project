"""Hashing shared by every filter in the library.

Fairness rule from the evaluation protocol: every method uses the same hash
function. A key is encoded to bytes and hashed once with 128-bit XXH3; the two
64-bit halves (h1, h2) drive Kirsch-Mitzenmacher double hashing,

    g_i(x) = (a + i * b) mod m,   a = h1 mod m,   b = 1 + h2 mod (m - 1),

for i = 0..k-1. Reducing h1 and h2 modulo m first keeps every intermediate
below 2**64 (m < 2**40 and k < 2**16), so the scalar path (Python ints) and the
vectorised path (numpy uint64) produce identical positions. Forcing b >= 1
guarantees the k probes are not all the same bit.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Union

import numpy as np
import xxhash

Key = Union[str, bytes, bytearray, memoryview]

MASK64 = (1 << 64) - 1


def to_bytes(key: Key) -> bytes:
    """Canonical byte encoding of a key (UTF-8 for str)."""
    if isinstance(key, str):
        return key.encode("utf-8")
    if isinstance(key, (bytes, bytearray, memoryview)):
        return bytes(key)
    raise TypeError(f"keys must be str or bytes-like, got {type(key).__name__}")


def hash_pair(key: Key, seed: int) -> tuple[int, int]:
    """(h1, h2) for one key: low and high 64-bit halves of XXH3-128."""
    d = xxhash.xxh3_128_intdigest(to_bytes(key), seed=seed)
    return d & MASK64, d >> 64


def hash_pairs(keys: Iterable[Key], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised `hash_pair`: returns (h1, h2) as uint64 arrays."""
    digest = xxhash.xxh3_128_digest
    raw = b"".join([digest(to_bytes(k), seed=seed) for k in keys])
    # The canonical digest is big-endian: bytes 0..7 are the high half.
    halves = np.frombuffer(raw, dtype=">u8").reshape(-1, 2).astype(np.uint64)
    return halves[:, 1], halves[:, 0]


def probe_positions(h1: int, h2: int, m: int, k: int) -> list[int]:
    """The k bit positions probed for one key (scalar path)."""
    if m <= 0 or k <= 0:
        return []
    a = h1 % m
    b = 1 + h2 % (m - 1) if m > 1 else 0
    return [(a + i * b) % m for i in range(k)]


def probe_positions_batch(h1: np.ndarray, h2: np.ndarray, m: int, k: int) -> np.ndarray:
    """Probe positions for many keys, shape (len(h1), k), dtype uint64."""
    if m <= 0 or k <= 0:
        return np.empty((len(h1), 0), dtype=np.uint64)
    m64 = np.uint64(m)
    a = h1 % m64
    b = np.uint64(1) + h2 % np.uint64(m - 1) if m > 1 else np.zeros_like(h1)
    steps = np.arange(k, dtype=np.uint64)
    return (a[:, None] + steps[None, :] * b[:, None]) % m64


def uniform_hash(keys: Sequence[Key], seed: int) -> np.ndarray:
    """Deterministic pseudo-random floats in [0, 1) per key (used by stub models)."""
    h1, _ = hash_pairs(keys, seed)
    return (h1 >> np.uint64(11)).astype(np.float64) / float(1 << 53)
