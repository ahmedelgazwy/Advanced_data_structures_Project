"""Membership filters. Every variant is registered here by its config name."""

from lbf.filters.base import Filter
from lbf.filters.bloom import BloomFilter

REGISTRY: dict[str, type[Filter]] = {
    BloomFilter.name: BloomFilter,
}


def get_filter(name: str) -> type[Filter]:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown filter variant {name!r}; available: {sorted(REGISTRY)}") from None


__all__ = ["Filter", "BloomFilter", "REGISTRY", "get_filter"]
