"""Interface every membership filter implements.

A filter is built from the full key set (and, for learned variants, from
training negatives) and must never produce a false negative on those keys.
`size_bytes()` is the length of `to_bytes()`: bit arrays plus any model
weights, exactly as they would be stored.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Mapping, Sequence

import numpy as np

from lbf.utils.hashing import Key


class Filter(ABC):
    name: ClassVar[str] = "filter"

    @abstractmethod
    def build(
        self,
        keys: Sequence[Key],
        negatives: Sequence[Key] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> "Filter":
        """Construct the filter in place from the key set; returns self."""

    @abstractmethod
    def contains(self, x: Key) -> bool:
        """True if x may be in the set; False means x is definitely not."""

    def contains_batch(self, xs: Sequence[Key]) -> np.ndarray:
        """Vectorised `contains`; subclasses override when they can do better."""
        return np.fromiter((self.contains(x) for x in xs), dtype=bool, count=len(xs))

    @abstractmethod
    def to_bytes(self) -> bytes:
        """Self-contained serialized form."""

    def size_bytes(self) -> int:
        return len(self.to_bytes())

    def describe(self) -> dict[str, Any]:
        """Variant-specific fields added to benchmark rows (e.g. m, k)."""
        return {}
