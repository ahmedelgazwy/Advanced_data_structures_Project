"""Membership filters. Every variant is registered here by its config name."""

from lbf.filters.adabf import AdaptiveLBF
from lbf.filters.base import Filter
from lbf.filters.bloom import BloomFilter
from lbf.filters.clbf import CascadedLBF
from lbf.filters.learned import LearnedFilter
from lbf.filters.lbf import LearnedBloomFilter
from lbf.filters.plbf import PartitionedLBF
from lbf.filters.sandwiched import SandwichedLBF

REGISTRY: dict[str, type[Filter]] = {
    cls.name: cls for cls in (BloomFilter, LearnedBloomFilter, SandwichedLBF, PartitionedLBF, AdaptiveLBF, CascadedLBF)
}


def get_filter(name: str) -> type[Filter]:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown filter variant {name!r}; available: {sorted(REGISTRY)}") from None


__all__ = [
    "Filter", "BloomFilter", "LearnedFilter", "LearnedBloomFilter", "SandwichedLBF", "PartitionedLBF",
    "AdaptiveLBF", "CascadedLBF", "REGISTRY", "get_filter",
]
