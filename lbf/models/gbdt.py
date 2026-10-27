"""LightGBM baseline on the Phase 0 lexical URL features."""

from __future__ import annotations

import struct
from typing import Sequence

import numpy as np

from lbf.models.base import Model
from lbf.models.features import url_features, url_features_one
from lbf.utils.hashing import Key, to_bytes
from lbf.utils.serialization import check_header, pack_header

_TREE_HEADER = struct.Struct("<II")  # number of splits, number of leaves
_SPLIT_DTYPE = np.dtype([
    ("feature", "u1"), ("flags", "u1"), ("threshold", "<f8"),
    ("left", "<i4"), ("right", "<i4"),
])


class GBDTModel(Model):
    name = "gbdt"
    MAGIC = b"LBFG"
    COMPACT_MAGIC = b"LBFC"
    VERSION = 1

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
        x = url_features(urls)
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
        features = url_features_one(to_bytes(x).decode("utf-8"))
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
        features = url_features(urls)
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
        return url_features([to_bytes(v).decode("utf-8") for v in xs]).to_numpy()

    def tree_raw_scores(self, features: np.ndarray, index: int) -> np.ndarray:
        """Contribution of zero-based tree `index`, without re-extracting features."""
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < self.num_trees:
            raise ValueError("tree index must be in [0, num_trees)")
        if self._trees is None:
            self._export_trees()
        features = np.asarray(features)
        if features.ndim != 2 or features.shape[1] != 20:
            raise ValueError("features must have shape (n, 20)")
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
        if not 1 <= int(d) <= self.num_trees:
            raise ValueError("prefix must be an integer in [1, num_trees]")
        model = GBDTModel(self.seed, int(d), self.num_leaves, self.learning_rate)
        if self._booster is not None:
            import lightgbm as lgb

            model._booster = lgb.Booster(model_str=self._booster.model_to_string(num_iteration=int(d)))
        if self._trees is not None:
            model._trees = self._trees[: int(d)]
        model._format = self._format
        return model

    def prefix_sizes(self, fmt: str | None = None) -> np.ndarray:
        """Serialized bytes of the 1-, 2-, ..., T-tree prefix models in `fmt`."""
        fmt = fmt or self._format
        if fmt == "native":
            if self._booster is None:
                raise ValueError("a compact-only model has no native LightGBM dump")
            header = len(pack_header(self.MAGIC, self.VERSION))
            return np.array([header + len(self._booster.model_to_string(num_iteration=d).encode("utf-8"))
                             for d in range(1, self.num_trees + 1)])
        if self._trees is None:
            self._export_trees()
        tree_sizes = [_TREE_HEADER.size + s.nbytes + leaves.nbytes for s, leaves in self._trees]
        return len(pack_header(self.COMPACT_MAGIC, self.VERSION)) + 4 + np.cumsum(tree_sizes)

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
        """Native LightGBM text or compact binary trees, with versioned framing."""
        fmt = fmt or self._format
        if fmt not in ("native", "compact"):
            raise ValueError(f"unknown GBDT format {fmt!r}")
        if self._booster is None and self._trees is None:
            raise ValueError("GBDT model is not fitted")
        if fmt == "native":
            if self._booster is None:
                raise ValueError("a compact-only model has no native LightGBM dump")
            return pack_header(self.MAGIC, self.VERSION) + self._booster.model_to_string().encode("utf-8")
        if self._trees is None:
            self._export_trees()
        parts = [pack_header(self.COMPACT_MAGIC, self.VERSION), struct.pack("<I", len(self._trees))]
        for splits, leaves in self._trees:
            parts.extend((_TREE_HEADER.pack(len(splits), len(leaves)), splits.tobytes(), leaves.tobytes()))
        return b"".join(parts)

    def size_bytes(self, fmt: str | None = None) -> int:
        return len(self.to_bytes(fmt))

    @classmethod
    def from_bytes(cls, blob: bytes) -> "GBDTModel":
        model = cls()
        if blob[:4] == cls.COMPACT_MAGIC:
            off = check_header(blob, cls.COMPACT_MAGIC, cls.VERSION)
            if len(blob) < off + 4:
                raise ValueError("truncated compact GBDT")
            n_trees = struct.unpack_from("<I", blob, off)[0]
            off += 4
            trees = []
            for _ in range(n_trees):
                if len(blob) < off + _TREE_HEADER.size:
                    raise ValueError("truncated compact tree header")
                n_splits, n_leaves = _TREE_HEADER.unpack_from(blob, off)
                off += _TREE_HEADER.size
                end = off + n_splits * _SPLIT_DTYPE.itemsize + n_leaves * 8
                if n_leaves != n_splits + 1 or len(blob) < end:
                    raise ValueError("invalid compact tree size")
                splits = np.frombuffer(blob, dtype=_SPLIT_DTYPE, count=n_splits, offset=off).copy()
                off += n_splits * _SPLIT_DTYPE.itemsize
                leaves = np.frombuffer(blob, dtype="<f8", count=n_leaves, offset=off).copy()
                off = end
                if not np.isfinite(splits["threshold"]).all() or not np.isfinite(leaves).all():
                    raise ValueError("non-finite compact tree value")
                if (splits["feature"] >= 20).any() or (splits["flags"] > 3).any():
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
            model._format = "compact"
        else:
            import lightgbm as lgb

            off = check_header(blob, cls.MAGIC, cls.VERSION)
            model._booster = lgb.Booster(model_str=blob[off:].decode("utf-8"))
        return model
