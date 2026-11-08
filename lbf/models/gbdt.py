"""LightGBM baseline on the Phase 0 lexical URL features."""

from __future__ import annotations

import struct
from typing import Sequence

import numpy as np

from lbf.models.base import Model
from lbf.models import gbdt_quantized as quantized
from lbf.models.features import (CHAR_FEATURE_NAMES, char_features, char_features_one, url_features,
                                 url_features_one)
from lbf.utils.hashing import Key, to_bytes
from lbf.utils.serialization import check_header, pack_header

_TREE_HEADER = struct.Struct("<II")  # number of splits, number of leaves
_QUANT_TREE_HEADER = struct.Struct("<IIBB")  # splits, leaves, threshold width, child width
_SPLIT_DTYPE = np.dtype([
    ("feature", "u1"), ("flags", "u1"), ("threshold", "<f8"),
    ("left", "<i4"), ("right", "<i4"),
])


def _quant_dtype(threshold_width: int, child_width: int) -> np.dtype:
    if threshold_width not in (1, 2, 4, 8) or child_width not in (2, 4):
        raise ValueError("invalid quantized tree widths")
    threshold = '<f8' if threshold_width == 8 else f'<u{threshold_width}'
    return np.dtype([('feature', 'u1'), ('flags', 'u1'), ('threshold', threshold),
                     ('left', f'<i{child_width}'), ('right', f'<i{child_width}')])


def _quant_tree(splits: np.ndarray, leaves: np.ndarray) -> bytes:
    """Integer cut points are exact for the 20 nonnegative, integral URL features.

    Thresholds outside the unsigned range retain float64 storage. Leaf values
    are lossy float16; callers must restore the model before filter calibration.
    """
    thresholds = np.floor(splits['threshold'])
    width = 8
    if not len(splits) or (thresholds.min() >= 0 and thresholds.max() <= np.iinfo(np.uint32).max):
        maximum = float(thresholds.max()) if len(splits) else 0
        width = 1 if maximum <= 255 else 2 if maximum <= 65535 else 4
    child_width = 2 if len(leaves) <= 32767 else 4
    packed = np.empty(len(splits), dtype=_quant_dtype(width, child_width))
    for name in packed.dtype.names:
        packed[name] = thresholds if name == 'threshold' and width != 8 else splits[name]
    with np.errstate(over='ignore'):
        small_leaves = leaves.astype('<f2')
    if not np.isfinite(small_leaves).all():
        raise ValueError("leaf value cannot be represented as float16")
    return (_QUANT_TREE_HEADER.pack(len(splits), len(leaves), width, child_width)
            + packed.tobytes() + small_leaves.tobytes())


class GBDTModel(Model):
    name = "gbdt"
    MAGIC = b"LBFG"
    COMPACT_MAGIC = b"LBFC"
    QUANT_MAGIC = b"LBFQ"
    VERSION = 1
    # Feature functions (batch and one row) and width; subclasses swap these for other key types.
    FEATURES = staticmethod(url_features)
    FEATURE_ROW = staticmethod(url_features_one)
    N_FEATURES = 20
    # Every URL feature is a whole number, so integer (floored) thresholds keep every split decision.
    INTEGRAL_FEATURES = True

    def __init__(self, seed: int = 0, n_estimators: int = 100, num_leaves: int = 31, learning_rate: float = 0.1):
        self.seed = seed
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self._booster = None
        self._trees = None
        self._scalar_trees = None
        self._format = "native"

    def fit(self, keys: Sequence[Key], negatives: Sequence[Key]) -> "GBDTModel":
        import lightgbm as lgb

        if not len(keys) or not len(negatives):
            raise ValueError("GBDT training needs both keys and negatives")
        urls = [to_bytes(x).decode("utf-8") for x in [*keys, *negatives]]
        x = self.FEATURES(urls)
        y = np.r_[np.ones(len(keys)), np.zeros(len(negatives))]
        model = lgb.LGBMClassifier(
            n_estimators=self.n_estimators, num_leaves=self.num_leaves,
            learning_rate=self.learning_rate, random_state=self.seed, verbose=-1,
            n_jobs=1, deterministic=True, force_col_wise=True,
        )
        model.fit(x, y)
        self._booster = model.booster_
        self._trees = None
        self._scalar_trees = None
        self._format = "native"
        return self

    def score_batch(self, xs: Sequence[Key]) -> np.ndarray:
        return self.score_prefix_batch(xs, self.num_trees)

    @property
    def num_trees(self) -> int:
        if self._booster is None and self._trees is None:
            raise ValueError("GBDT model is not fitted")
        return self._booster.num_trees() if self._booster is not None else len(self._trees)

    def score_prefix(self, x: Key, d: int) -> float:
        raw = 0.0
        for raw in self.iter_raw_scores(x, d):
            pass
        return float(1.0 / (1.0 + np.exp(-raw)))

    def score(self, x: Key) -> float:
        return self.score_prefix(x, self.num_trees)

    def iter_raw_scores(self, x: Key, d: int | None = None):
        """Yield prefix logits lazily, extracting features only on the first advance.

        Native and exported models use the same numerical trees. Each advance
        evaluates one additional tree, including the initial bias in tree one.
        """
        d = self.num_trees if d is None else d
        if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or not 1 <= d <= self.num_trees:
            raise ValueError("prefix must be an integer in [1, num_trees]")
        if self._trees is None:
            self._export_trees()
        if self._scalar_trees is None:
            self._scalar_trees = [(s.tolist(), leaves.tolist()) for s, leaves in self._trees]
        features = self.FEATURE_ROW(to_bytes(x).decode("utf-8"))
        raw = 0.0
        for splits, leaves in self._scalar_trees[:d]:
            node = 0 if splits else -1
            while node >= 0:
                feature, flags, threshold, left, right = splits[node]
                value = float(features[feature])
                missing = np.isnan(value) or (flags & 2 and value == 0)
                go_left = bool(flags & 1) if missing else value <= threshold
                node = left if go_left else right
            raw += leaves[-node - 1]
            yield raw

    def score_prefix_batch(self, xs: Sequence[Key], d: int) -> np.ndarray:
        """Probability after the first d boosting trees, including the initial bias."""
        if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or not 1 <= d <= self.num_trees:
            raise ValueError("prefix must be an integer in [1, num_trees]")
        if not len(xs):
            return np.empty(0, dtype=np.float64)
        urls = [to_bytes(x).decode("utf-8") for x in xs]
        features = self.FEATURES(urls)
        if self._booster is not None:
            scores = self._booster.predict(features, num_iteration=int(d), num_threads=1)
        else:
            x = features.to_numpy()
            raw = np.zeros(len(xs), dtype=np.float64)
            for splits, leaves in self._trees[:d]:
                nodes = np.full(len(xs), 0 if len(splits) else -1, dtype=np.int32)
                while (nodes >= 0).any():
                    active = np.flatnonzero(nodes >= 0)
                    branch = splits[nodes[active]]
                    values = x[active, branch["feature"]]
                    missing = np.isnan(values) | (((branch["flags"] & 2) != 0) & (values == 0))
                    left = np.where(missing, (branch["flags"] & 1) != 0, values <= branch["threshold"])
                    nodes[active] = np.where(left, branch["left"], branch["right"])
                raw += leaves[-nodes - 1]
            scores = 1.0 / (1.0 + np.exp(-raw))
        return np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)

    def staged_raw_scores(self, xs: Sequence[Key], d: int | None = None) -> np.ndarray:
        """Raw (logit) score after each of the first d trees, shape (len(xs), d).

        Column j-1 is the raw score of the j-tree prefix (initial bias included), so
        sigmoid(column j-1) equals `score_prefix_batch(xs, j)`. Used by the cascaded
        LBF, which reads one tree per stage.
        """
        d = self.num_trees if d is None else int(d)
        if not 1 <= d <= self.num_trees:
            raise ValueError("prefix must be an integer in [1, num_trees]")
        if self._trees is None:
            self._export_trees()
        out = np.zeros((len(xs), d), dtype=np.float64)
        if not len(xs):
            return out
        x = self.features_batch(xs)
        raw = np.zeros(len(xs), dtype=np.float64)
        for j in range(d):
            raw += self.tree_raw_scores(x, j)
            out[:, j] = raw
        return out

    def features_batch(self, xs: Sequence[Key]) -> np.ndarray:
        """Extract reusable feature rows for incremental batch tree evaluation."""
        return self.FEATURES([to_bytes(v).decode("utf-8") for v in xs]).to_numpy()

    def tree_raw_scores(self, features: np.ndarray, index: int) -> np.ndarray:
        """Contribution of zero-based tree `index`, without re-extracting features."""
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < self.num_trees:
            raise ValueError("tree index must be in [0, num_trees)")
        if self._trees is None:
            self._export_trees()
        features = np.asarray(features)
        if features.ndim != 2 or features.shape[1] != self.N_FEATURES:
            raise ValueError(f"features must have shape (n, {self.N_FEATURES})")
        splits, leaves = self._trees[index]
        nodes = np.full(len(features), 0 if len(splits) else -1, dtype=np.int32)
        while (nodes >= 0).any():
            active = np.flatnonzero(nodes >= 0)
            branch = splits[nodes[active]]
            values = features[active, branch["feature"]]
            missing = np.isnan(values) | (((branch["flags"] & 2) != 0) & (values == 0))
            left = np.where(missing, (branch["flags"] & 1) != 0, values <= branch["threshold"])
            nodes[active] = np.where(left, branch["left"], branch["right"])
        return leaves[-nodes - 1]

    def truncate(self, d: int) -> "GBDTModel":
        """A model made of the first d trees (same format as this one)."""
        if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or not 1 <= d <= self.num_trees:
            raise ValueError("prefix must be an integer in [1, num_trees]")
        model = type(self)(self.seed, int(d), self.num_leaves, self.learning_rate)
        if self._booster is not None:
            import lightgbm as lgb

            model._booster = lgb.Booster(model_str=self._booster.model_to_string(num_iteration=int(d)))
        if self._trees is not None:
            model._trees = self._trees[: int(d)]
        if self._format == "mixed":
            model._tree_formats = self._tree_formats[: int(d)]
        model._format = self._format
        return model

    def prefix_sizes(self, fmt: str | None = None) -> np.ndarray:
        """Serialized bytes of the 1-, 2-, ..., T-tree prefix models in `fmt`."""
        fmt = fmt or self._format
        if fmt == "mixed":
            return quantized.mixed_prefix_sizes(self._trees, self._tree_formats, self.INTEGRAL_FEATURES)
        if fmt not in ("native", "compact", "quantized", *quantized.FORMATS):
            raise ValueError(f"unknown GBDT format {fmt!r}")
        if fmt in quantized.FORMATS:
            if self._trees is None:
                self._export_trees()
            return quantized.prefix_sizes(self._trees, fmt, self.INTEGRAL_FEATURES)
        if fmt == "native":
            if self._booster is None:
                raise ValueError("a compact-only model has no native LightGBM dump")
            header = len(pack_header(self.MAGIC, self.VERSION))
            return np.array([header + len(self._booster.model_to_string(num_iteration=d).encode("utf-8"))
                             for d in range(1, self.num_trees + 1)])
        if self._trees is None:
            self._export_trees()
        if fmt == 'quantized':
            self._require_integral()
            return 9 + np.cumsum([len(_quant_tree(s, leaves)) for s, leaves in self._trees])
        tree_sizes = [_TREE_HEADER.size + s.nbytes + leaves.nbytes for s, leaves in self._trees]
        return len(pack_header(self.COMPACT_MAGIC, self.VERSION)) + 4 + np.cumsum(tree_sizes)

    def with_tree_formats(self, formats: list[str]) -> "GBDTModel":
        """The first len(formats) trees, tree i stored in formats[i] (q32 / q16 / q8): the "mixed" format."""
        if self._trees is None:
            self._export_trees()
        if not 1 <= len(formats) <= len(self._trees):
            raise ValueError("need between 1 and num_trees formats")
        model = type(self)(self.seed, len(formats), self.num_leaves, self.learning_rate)
        model._trees = quantized.quantize_trees(self._trees[: len(formats)], list(formats),
                                                self.INTEGRAL_FEATURES)
        model._tree_formats, model._format = list(formats), "mixed"
        return model

    def _export_trees(self) -> None:
        trees = []
        dump = self._booster.dump_model()
        if dump["objective"] != "binary sigmoid:1" or dump["average_output"]:
            raise ValueError("compact export requires a binary GBDT with sigmoid 1")
        for tree in dump["tree_info"]:
            leaves = np.empty(tree["num_leaves"], dtype="<f8")
            splits = np.empty(len(leaves) - 1, dtype=_SPLIT_DTYPE)

            def visit(node):
                if "leaf_value" in node:
                    index = node.get("leaf_index", 0)
                    leaves[index] = node["leaf_value"]
                    return -index - 1
                if node["decision_type"] != "<=":
                    raise ValueError("compact export requires numerical splits")
                index = node["split_index"]
                flags = int(node["default_left"]) | (2 if node["missing_type"] == "Zero" else 0)
                splits[index] = (
                    node["split_feature"], flags, node["threshold"],
                    visit(node["left_child"]), visit(node["right_child"]),
                )
                return index

            visit(tree["tree_structure"])
            trees.append((splits, leaves))
        self._trees = trees

    def to_bytes(self, fmt: str | None = None) -> bytes:
        """Native text, exact compact trees, or smaller lossy `quantized` trees.

        Quantized thresholds exploit integral URL features; float16 leaves
        change scores. Restore this representation before tuning any filter.
        Serialized size is not resident inference memory (arrays are expanded).
        """
        fmt = fmt or self._format
        if fmt == "mixed":  # idea 1: one quantized format per tree
            return quantized.encode_mixed(self._trees, self._tree_formats, self.INTEGRAL_FEATURES)
        if fmt in quantized.FORMATS:  # idea 1: q32 / q16 / q8 tree encodings
            if self._trees is None:
                self._export_trees()
            return quantized.encode(self._trees, fmt, self.INTEGRAL_FEATURES)
        if fmt not in ("native", "compact", "quantized"):
            raise ValueError(f"unknown GBDT format {fmt!r}")
        if self._booster is None and self._trees is None:
            raise ValueError("GBDT model is not fitted")
        if fmt == "native":
            if self._booster is None:
                raise ValueError("a compact-only model has no native LightGBM dump")
            return pack_header(self.MAGIC, self.VERSION) + self._booster.model_to_string().encode("utf-8")
        if self._trees is None:
            self._export_trees()
        if fmt == 'quantized':
            self._require_integral()
            return (pack_header(self.QUANT_MAGIC, self.VERSION) + struct.pack('<I', len(self._trees))
                    + b''.join(_quant_tree(s, leaves) for s, leaves in self._trees))
        parts = [pack_header(self.COMPACT_MAGIC, self.VERSION), struct.pack("<I", len(self._trees))]
        for splits, leaves in self._trees:
            parts.extend((_TREE_HEADER.pack(len(splits), len(leaves)), splits.tobytes(), leaves.tobytes()))
        return b"".join(parts)

    def _require_integral(self) -> None:
        if not self.INTEGRAL_FEATURES:
            raise ValueError(f"the 'quantized' format floors thresholds, which is exact only for integral "
                             f"features; {self.name!r} has fractional ones (use q32 / q16 / q8)")

    def size_bytes(self, fmt: str | None = None) -> int:
        return len(self.to_bytes(fmt))

    @classmethod
    def from_bytes(cls, blob: bytes) -> "GBDTModel":
        model = cls()
        if blob[:4] == quantized.MIXED_MAGIC:
            model._tree_formats, model._trees = quantized.decode_mixed(blob, _SPLIT_DTYPE, cls.N_FEATURES)
            model._format = "mixed"
            return model
        if quantized.is_quantized(blob):
            model._format, model._trees = quantized.decode(blob, _SPLIT_DTYPE, cls.N_FEATURES)
            return model
        if blob[:4] in (cls.COMPACT_MAGIC, cls.QUANT_MAGIC):
            is_quant = blob[:4] == cls.QUANT_MAGIC
            off = check_header(blob, blob[:4], cls.VERSION)
            if len(blob) < off + 4:
                raise ValueError("truncated compact GBDT")
            n_trees = struct.unpack_from("<I", blob, off)[0]
            off += 4
            trees = []
            for _ in range(n_trees):
                header = _QUANT_TREE_HEADER if is_quant else _TREE_HEADER
                if len(blob) < off + header.size:
                    raise ValueError("truncated compact tree header")
                params = header.unpack_from(blob, off)
                n_splits, n_leaves = params[:2]
                dtype = _quant_dtype(*params[2:]) if is_quant else _SPLIT_DTYPE
                leaf_dtype = '<f2' if is_quant else '<f8'
                off += header.size
                end = off + n_splits * dtype.itemsize + n_leaves * np.dtype(leaf_dtype).itemsize
                if n_leaves != n_splits + 1 or len(blob) < end:
                    raise ValueError("invalid compact tree size")
                stored = np.frombuffer(blob, dtype=dtype, count=n_splits, offset=off)
                splits = stored.astype(_SPLIT_DTYPE)
                off += n_splits * dtype.itemsize
                leaves = np.frombuffer(blob, dtype=leaf_dtype, count=n_leaves, offset=off).astype('<f8')
                off = end
                if not np.isfinite(splits["threshold"]).all() or not np.isfinite(leaves).all():
                    raise ValueError("non-finite compact tree value")
                if (splits["feature"] >= cls.N_FEATURES).any() or (splits["flags"] > 3).any():
                    raise ValueError("invalid compact split")
                for children in (splits["left"], splits["right"]):
                    if ((children < -n_leaves) | (children >= n_splits)).any():
                        raise ValueError("invalid compact child index")
                seen = set()

                def visit(index):
                    if index < 0:
                        return
                    if index in seen:
                        raise ValueError("compact tree has a cycle or shared child")
                    seen.add(index)
                    visit(int(splits[index]["left"]))
                    visit(int(splits[index]["right"]))

                visit(0 if n_splits else -1)
                if len(seen) != n_splits:
                    raise ValueError("compact tree has unreachable splits")
                trees.append((splits, leaves))
            if not trees or off != len(blob):
                raise ValueError("invalid compact GBDT payload")
            model._trees = trees
            model._format = "quantized" if is_quant else "compact"
        else:
            import lightgbm as lgb

            off = check_header(blob, cls.MAGIC, cls.VERSION)
            model._booster = lgb.Booster(model_str=blob[off:].decode("utf-8"))
        return model


class CharGBDTModel(GBDTModel):
    """The same GBDT on generic character statistics, for word-like keys (`features.char_features`)."""

    name = "gbdt_chars"
    MAGIC = b"LBFW"
    COMPACT_MAGIC = b"LBFV"
    QUANT_MAGIC = b"LBFR"
    FEATURES = staticmethod(char_features)
    FEATURE_ROW = staticmethod(char_features_one)
    N_FEATURES = len(CHAR_FEATURE_NAMES)
    INTEGRAL_FEATURES = False  # frequencies and ratios: thresholds must stay (rounded-down) floats
