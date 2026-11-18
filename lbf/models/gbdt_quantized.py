"""Quantized tree encodings for GBDT models (idea 1: compression-aware optimization).

Three formats beyond Ruben's "compact" (float64 thresholds and leaves, 18 bytes per split):

    q32  leaves float32
    q16  leaves float16
    q8   leaves int8 with one float32 scale per tree

Thresholds never lose a split decision:

- **Integral features** (`integral=True`, e.g. the 20 URL counts): thresholds are stored as
  floor(t) in the smallest unsigned integer that holds them (1, 2 or 4 bytes). For an integer
  v, v <= t <=> v <= floor(t). This is the idea behind the `quantized` format in gbdt.py; here it
  is combined with each leaf precision.
- **Other features** (float32, e.g. character statistics): thresholds are rounded DOWN to
  float32. For any float32 v, v <= t <=> v <= t32 when t32 is the largest float32 not above t.

Every split stores feature (uint8), flags (uint8), threshold, and left and right child (int8,
or int16 for trees with more than 127 splits); each tree stores its split count as uint16.
Only the leaves lose precision: about 1e-7 relative error for q32, about 5e-4 for q16, and
max|leaf| / 254 for q8.

Decoding restores float64 arrays in the compact layout, so scoring, staged scores and
truncation work unchanged. Re-encoding a decoded model gives the same bytes.
"""

from __future__ import annotations

import struct

import numpy as np

from lbf.utils.serialization import check_header, pack_header

FORMATS = {"q32": b"LBQ4", "q16": b"LBQ2", "q8": b"LBQ1"}
VERSION = 2
_MAGIC_TO_FORMAT = {magic: fmt for fmt, magic in FORMATS.items()}
# child index width (1 or 2 bytes), threshold width (0 = float32, else unsigned bytes), number of trees
_HEAD = struct.Struct("<BBI")


def is_quantized(blob: bytes) -> bool:
    return bytes(blob[:4]) in _MAGIC_TO_FORMAT


def _split_dtype(width: int, threshold_width: int) -> np.dtype:
    child = "<i1" if width == 1 else "<i2"
    threshold = "<f4" if threshold_width == 0 else f"<u{threshold_width}"
    return np.dtype([("feature", "u1"), ("flags", "u1"), ("threshold", threshold), ("left", child), ("right", child)])


def round_down_f32(values: np.ndarray) -> np.ndarray:
    """Largest float32 <= each value (finite values beyond float32 range are clipped)."""
    big = float(np.finfo(np.float32).max)
    v = np.clip(np.asarray(values, dtype=np.float64), -big, big)
    out = v.astype(np.float32)
    too_high = out.astype(np.float64) > v
    out[too_high] = np.nextafter(out[too_high], np.float32(-np.inf))
    return out


def _widths(trees, integral: bool) -> tuple[int, int]:
    """(child index width, threshold width) shared by all trees of a blob."""
    width = 1 if all(len(s) <= 127 for s, _ in trees) else 2
    if not integral:
        return width, 0
    floors = [np.floor(s["threshold"]) for s, _ in trees if len(s)]
    if not floors:
        return width, 1
    lo, hi = min(float(f.min()) for f in floors), max(float(f.max()) for f in floors)
    if lo < 0 or hi > np.iinfo(np.uint32).max:
        return width, 0
    return width, 1 if hi <= 255 else 2 if hi <= 65535 else 4


def _tree_bytes(splits: np.ndarray, leaves: np.ndarray, fmt: str, width: int, threshold_width: int) -> bytes:
    q = np.zeros(len(splits), dtype=_split_dtype(width, threshold_width))
    for name in ("feature", "flags", "left", "right"):
        q[name] = splits[name]
    q["threshold"] = np.floor(splits["threshold"]) if threshold_width else round_down_f32(splits["threshold"])
    if fmt == "q32":
        leaf = leaves.astype("<f4").tobytes()
    elif fmt == "q16":
        leaf = leaves.astype("<f2").tobytes()
    else:
        scale = np.float32(max(float(np.max(np.abs(leaves))) / 127.0, np.finfo(np.float32).tiny))
        leaf = struct.pack("<f", scale) + np.rint(leaves / scale).clip(-127, 127).astype("<i1").tobytes()
    return struct.pack("<H", len(splits)) + q.tobytes() + leaf


def _leaf_size(fmt: str, n_leaves: int) -> int:
    return {"q32": 4 * n_leaves, "q16": 2 * n_leaves, "q8": 4 + n_leaves}[fmt]


def encode(trees, fmt: str, integral: bool = False) -> bytes:
    if fmt not in FORMATS:
        raise ValueError(f"unknown quantized format {fmt!r}")
    width, tw = _widths(trees, integral)
    body = b"".join(_tree_bytes(s, leaves, fmt, width, tw) for s, leaves in trees)
    return pack_header(FORMATS[fmt], VERSION) + _HEAD.pack(width, tw, len(trees)) + body


def _prefix_bytes(trees, formats: list[str], integral: bool, per_tree: int) -> np.ndarray:
    """Body bytes of every prefix, each with the widths `_widths` picks for that prefix alone
    (a CLBF stores a truncated model, which may need narrower fields than the whole model)."""
    n = np.array([len(s) for s, _ in trees], dtype=np.int64)
    width = np.where(np.maximum.accumulate(n) <= 127, 1, 2)
    tw = np.zeros(len(trees), dtype=np.int64)
    if integral:
        lo = np.minimum.accumulate([float(np.floor(s["threshold"]).min()) if len(s) else 0.0 for s, _ in trees])
        hi = np.maximum.accumulate([float(np.floor(s["threshold"]).max()) if len(s) else 0.0 for s, _ in trees])
        tw = np.where(hi <= 255, 1, np.where(hi <= 65535, 2, 4))
        tw = np.where((lo < 0) | (hi > np.iinfo(np.uint32).max), 0, tw)
    split_bytes = 2 + np.where(tw == 0, 4, tw) + 2 * width
    leaf = np.cumsum([_leaf_size(f, len(s) + 1) for (s, _), f in zip(trees, formats)])
    d = np.arange(1, len(trees) + 1)
    return (2 + per_tree) * d + np.cumsum(n) * split_bytes + leaf


def prefix_sizes(trees, fmt: str, integral: bool = False) -> np.ndarray:
    """Encoded bytes of the 1-, 2-, ..., T-tree prefixes (exactly `len(encode(trees[:d], ...))`)."""
    head = len(pack_header(FORMATS[fmt], VERSION)) + _HEAD.size
    return head + _prefix_bytes(trees, [fmt] * len(trees), integral, per_tree=0)


def _decode_tree(blob: bytes, off: int, fmt: str, qdtype: np.dtype, split_dtype: np.dtype, n_features: int):
    (n_splits,) = struct.unpack_from("<H", blob, off)
    off += 2
    q = np.frombuffer(blob, dtype=qdtype, count=n_splits, offset=off)
    off += q.nbytes
    n_leaves = n_splits + 1
    if fmt == "q8":
        (scale,) = struct.unpack_from("<f", blob, off)
        leaves = np.frombuffer(blob, dtype="<i1", count=n_leaves, offset=off + 4).astype(np.float64) * scale
    else:
        leaves = np.frombuffer(blob, dtype="<f4" if fmt == "q32" else "<f2", count=n_leaves,
                               offset=off).astype(np.float64)
    off += _leaf_size(fmt, n_leaves)
    splits = np.zeros(n_splits, dtype=split_dtype)
    for name in ("feature", "flags", "left", "right"):
        splits[name] = q[name]
    splits["threshold"] = q["threshold"].astype(np.float64)
    if (splits["feature"] >= n_features).any() or (splits["flags"] > 3).any():
        raise ValueError("invalid quantized split")
    for children in (splits["left"], splits["right"]):
        if ((children < -n_leaves) | (children >= n_splits)).any():
            raise ValueError("invalid quantized child index")
    return (splits, leaves), off


def _head(blob: bytes, off: int) -> tuple[int, int, int, int]:
    width, tw, n_trees = _HEAD.unpack_from(blob, off)
    if width not in (1, 2) or tw not in (0, 1, 2, 4):
        raise ValueError("invalid quantized widths")
    return width, tw, n_trees, off + _HEAD.size


def decode(blob: bytes, split_dtype: np.dtype, n_features: int):
    """(format, trees) with trees in the float64 compact layout."""
    fmt = _MAGIC_TO_FORMAT.get(bytes(blob[:4]))
    if fmt is None:
        raise ValueError("not a quantized GBDT blob")
    width, tw, n_trees, off = _head(blob, check_header(blob, FORMATS[fmt], VERSION))
    qdtype = _split_dtype(width, tw)
    trees = []
    for _ in range(n_trees):
        tree, off = _decode_tree(blob, off, fmt, qdtype, split_dtype, n_features)
        trees.append(tree)
    if off != len(blob):
        raise ValueError("trailing bytes in quantized GBDT blob")
    return fmt, trees


# ------------------------------------------------------------- mixed per-tree formats
MIXED_MAGIC = b"LBQM"
_CODE = {"q32": 0, "q16": 1, "q8": 2}
_FROM_CODE = {v: k for k, v in _CODE.items()}


def encode_mixed(trees, formats: list[str], integral: bool = False) -> bytes:
    """Each tree in its own quantized format (one format byte per tree)."""
    if len(formats) != len(trees) or any(f not in _CODE for f in formats):
        raise ValueError("need one of q32/q16/q8 per tree")
    width, tw = _widths(trees, integral)
    body = b"".join(bytes([_CODE[f]]) + _tree_bytes(s, leaves, f, width, tw) for (s, leaves), f in zip(trees, formats))
    return pack_header(MIXED_MAGIC, VERSION) + _HEAD.pack(width, tw, len(trees)) + body


def mixed_prefix_sizes(trees, formats: list[str], integral: bool = False) -> np.ndarray:
    head = len(pack_header(MIXED_MAGIC, VERSION)) + _HEAD.size
    return head + _prefix_bytes(trees, formats, integral, per_tree=1)  # + one format byte per tree


def quantize_trees(trees, formats: list[str], integral: bool = False):
    """The float64 trees a decoder returns for these per-tree formats (same widths as the mixed blob)."""
    return decode_mixed(encode_mixed(trees, formats, integral), trees[0][0].dtype, 256)[1]


def decode_mixed(blob: bytes, split_dtype: np.dtype, n_features: int):
    """(per-tree formats, trees) of a mixed blob."""
    width, tw, n_trees, off = _head(blob, check_header(blob, MIXED_MAGIC, VERSION))
    qdtype = _split_dtype(width, tw)
    formats, trees = [], []
    for _ in range(n_trees):
        fmt = _FROM_CODE.get(blob[off])
        if fmt is None:
            raise ValueError("invalid per-tree format code")
        tree, off = _decode_tree(blob, off + 1, fmt, qdtype, split_dtype, n_features)
        formats.append(fmt)
        trees.append(tree)
    if off != len(blob):
        raise ValueError("trailing bytes in mixed GBDT blob")
    return formats, trees
