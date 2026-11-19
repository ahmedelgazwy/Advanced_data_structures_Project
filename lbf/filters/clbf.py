"""Cascaded learned Bloom filter (CLBF; Sato & Matsui, arXiv 2502.03696).

A query walks up to d stages; stage i uses boosting tree i:

    trunk filter i (FPR t_i)  --miss-->  "not in set"   (early rejection)
    raw score += tree i
    i < d-1 and score > th_b[i]  -->  branch filter i (FPR b_i) answers
    i = d-1                      -->  final filter of the score's region answers

Keys are inserted along the same path. The plan (d, all FPRs and thresholds)
comes from `lbf.optimize.cascade.optimize_cascade` on the staged raw scores of
the keys and the tuning negatives. Only the first d trees are stored, so memory
counts exactly the part of the model the filter uses. d = 0 means a plain Bloom
filter (no model at all).

The model must provide `staged_raw_scores`, `truncate` and `prefix_sizes`
(lbf.models.GBDTModel does). Models with incremental scoring evaluate only
trees reached after trunk filtering. Legacy staged models retain the eager path.

config: model, fpr, lam (memory vs reject-time weight, default 1 = memory
only), mu (0), model_format, seed, staged_scores (`Scores` with 2-D arrays),
regions (8), segments (100), score_margin, tree_time / bf_time (otherwise
measured when lam < 1), fixed_costs (True: the optimizer charges each stored
filter's framing; False reproduces the reference objective), and the ablation
switches branches / trunks (True), fixed_depth (None) and allow_bloom (True).

Serialization (version 2) stores the internal filters compactly: one mode byte
for an accept-all or empty filter, mode + k + m (6 bytes) plus the bit array
otherwise. Hash seeds follow from one stored base seed, so a deep cascade does
not pay a full Bloom-filter header (36 bytes with framing) per stage.
"""

from __future__ import annotations

import struct
import time
from typing import Any, Mapping, Sequence

import numpy as np

from lbf.filters.bloom import NORMAL, BloomFilter
from lbf.filters.learned import (
    LearnedFilter,
    blob_digest,
    freeze_model,
    pack_model,
    separate_thresholds,
    unpack_model,
)
from lbf.optimize.cascade import FixedCosts, evaluate_structure, optimize_cascade, optimize_cascade_formats
from lbf.utils.hashing import Key
from lbf.utils.serialization import check_header, pack_header

_PARAMS = struct.Struct("<dIIQ")  # score margin, depth d, final regions k, base hash seed
_FILTER = struct.Struct("<BBI")  # mode, k, m_bits of a filter that stores bits
# What each stored filter / threshold costs beyond its bit array, for the optimizer.
FIXED_COSTS = FixedCosts(filter=_FILTER.size, trivial=1, threshold=8)
# Hash-seed offsets of the trunk, branch and final filters from the base seed.
_TRUNK_SEED, _BRANCH_SEED, _FINAL_SEED = 0, 1000, 2000


def _pack_filter(bf: BloomFilter) -> bytes:
    if bf.mode != NORMAL:
        return bytes([bf.mode])
    if bf.k > 255 or bf.m >= 1 << 32:
        raise ValueError("CLBF filters need k <= 255 and m < 2**32 bits")
    return _FILTER.pack(bf.mode, bf.k, bf.m) + bytes(bf._bits)


def _unpack_filter(blob: bytes, off: int, seed: int) -> tuple[BloomFilter, int]:
    if off >= len(blob):
        raise ValueError("truncated CLBF filter")
    mode = blob[off]
    if mode != NORMAL:
        return BloomFilter(seed=seed, mode=mode), off + 1
    if len(blob) < off + _FILTER.size:
        raise ValueError("truncated CLBF filter header")
    _, k, m = _FILTER.unpack_from(blob, off)
    off += _FILTER.size
    size = (m + 7) // 8
    if len(blob) < off + size:
        raise ValueError("truncated CLBF filter bits")
    bf = BloomFilter(m, k, seed)
    bf._bits[:] = blob[off : off + size]
    return bf, off + size
_MIN_FPR = 1e-12
_STAGED_CACHE: dict[tuple, np.ndarray] = {}  # per-format staged scores, reused across builds (idea 1)


def _staged(model, digest: str, xs: Sequence[Key], depth: int) -> np.ndarray:
    key = (digest, id(xs), len(xs), xs[0] if len(xs) else None, depth)
    if key not in _STAGED_CACHE:
        if len(_STAGED_CACHE) >= 12:
            _STAGED_CACHE.clear()
        _STAGED_CACHE[key] = model.staged_raw_scores(xs, depth)
    return _STAGED_CACHE[key]


def _bf(keys: Sequence[Key], fpr: float, seed: int) -> BloomFilter:
    if fpr >= 1 - 1e-9:
        return BloomFilter.always_true(seed)
    return BloomFilter().build(keys, config={"fpr": max(float(fpr), _MIN_FPR), "seed": seed})


class CascadedLBF(LearnedFilter):
    name = "clbf"
    MAGIC = b"LBFX"
    VERSION = 2
    score_kind = "staged"

    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.branch_thresholds = np.zeros(0)
        self.final_thresholds = np.zeros(0)
        self.trunks: list[BloomFilter] = []
        self.branches: list[BloomFilter] = []
        self.finals: list[BloomFilter] = []
        self.plan = None

    def build(
        self,
        keys: Sequence[Key],
        negatives: Sequence[Key] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> "CascadedLBF":
        config = dict(config or {})
        if "model" not in config:
            raise ValueError("clbf needs config['model'] (a fitted model with staged scores)")
        if not negatives:
            raise ValueError("clbf needs tuning negatives to choose its thresholds")
        target = float(config["fpr"])
        seed = int(config.get("seed", 0))
        self.model_format = config.get("model_format")
        self.margin = float(config.get("score_margin", self.margin))
        self.tree_formats: list[str] = []
        self.format_report: dict[str, float] = {}
        self.seed = seed
        self._fixed = FIXED_COSTS if config.get("fixed_costs", True) else FixedCosts()
        if self.model_format == "auto":
            return self._build_auto(keys, negatives, config, target, seed)
        full, full_blob = freeze_model(config["model"], self.model_format)
        for method in ("staged_raw_scores", "truncate", "prefix_sizes"):
            if not hasattr(full, method):
                raise ValueError(f"clbf needs a boosted model with `{method}` (e.g. lbf.models.GBDTModel)")

        pre = config.get("staged_scores")
        if pre is not None:
            if pre.digest != blob_digest(full_blob):
                raise ValueError("precomputed staged scores were made by a different model or model format")
            key_stats, neg_stats = np.asarray(pre.keys), np.asarray(pre.negatives)
        else:
            key_stats, neg_stats = full.staged_raw_scores(keys), full.staged_raw_scores(negatives)
        tree_bits = 8.0 * np.diff(np.r_[0, full.prefix_sizes(self.model_format)])

        lam, mu = float(config.get("lam", 1.0)), float(config.get("mu", 0.0))
        tree_time, bf_time = config.get("tree_time"), config.get("bf_time")
        if lam < 1 and (tree_time is None or bf_time is None):
            tree_time, bf_time = self._measure_times(full, keys, negatives, target)
        self.plan = optimize_cascade(
            key_stats, neg_stats, target, tree_bits, lam=lam, mu=mu,
            tree_time=float(tree_time or 1.0), bf_time=float(bf_time or 1.0),
            regions=int(config.get("regions", 8)), segments=int(config.get("segments", 100)),
            fixed=self._fixed, branches=bool(config.get("branches", True)), trunks=bool(config.get("trunks", True)),
            fixed_depth=config.get("fixed_depth"), allow_bloom=bool(config.get("allow_bloom", True)),
        )
        self._assemble(keys, key_stats, neg_stats, full, seed)
        return self

    def _build_auto(self, keys, negatives, config, target: float, seed: int) -> "CascadedLBF":
        """Idea 1: choose each tree's storage format inside the cascade optimisation.

        Candidates: every single format (exact plans), the best mixed per-tree plans from
        `optimize_cascade_formats` re-planned exactly on the real mixed model, and a plain
        Bloom filter. The cheapest objective wins.
        """
        base = config["model"]
        formats = list(config.get("formats", ["q32", "q16", "q8"]))
        depth = min(int(config.get("max_depth", 100)), base.num_trees)
        lam, mu = float(config.get("lam", 1.0)), float(config.get("mu", 0.0))
        tree_time, bf_time = config.get("tree_time"), config.get("bf_time")
        regions, segments = int(config.get("regions", 8)), int(config.get("segments", 100))
        stats, bits, frozen = {}, {}, {}
        for fm in formats:
            fz, blob = freeze_model(base, fm)
            stats[fm] = (_staged(fz, blob_digest(blob), keys, depth), _staged(fz, blob_digest(blob), negatives, depth))
            sizes = 8.0 * np.diff(np.r_[0, fz.prefix_sizes(fm)])[:depth]
            bits[fm], frozen[fm] = sizes, fz
        if lam < 1 and (tree_time is None or bf_time is None):  # all formats decode to the same float64 trees
            tree_time, bf_time = self._measure_times(frozen[formats[0]], keys, negatives, target)
        common = dict(lam=lam, mu=mu, tree_time=float(tree_time or 1.0), bf_time=float(bf_time or 1.0),
                      regions=regions, segments=segments, fixed=self._fixed)
        options = []  # (objective, plan, label, model, key_stats, neg_stats)
        for fm in formats:
            plan = optimize_cascade(stats[fm][0], stats[fm][1], target, bits[fm], **common)
            options.append((plan.objective, plan, f"uniform:{fm}", frozen[fm], stats[fm][0], stats[fm][1]))
        mixed_bits = {fm: b + 8.0 for fm, b in bits.items()}  # one format byte per tree in a mixed blob
        for _, ai, steps, fmts in optimize_cascade_formats(stats, mixed_bits, target, **common)[: int(config.get("mixed_candidates", 2))]:
            if len(set(fmts)) == 1:
                continue  # same as a uniform plan
            mixed = base.with_tree_formats(fmts)
            ks, ns = mixed.staged_raw_scores(keys), mixed.staged_raw_scores(negatives)
            plan = evaluate_structure(ks, ns, target, 8.0 * np.diff(np.r_[0, mixed.prefix_sizes("mixed")]), steps, ai,
                                      **common)
            if plan is not None:
                options.append((plan.objective, plan, "mixed:" + ",".join(fmts), mixed, ks, ns))
        self.format_report = {label: float(obj) for obj, _, label, *_ in options}
        _, self.plan, label, model, ks, ns = min(options, key=lambda o: o[0])
        if self.plan.kind == "bloom":
            self.model_format = formats[0]
        elif label.startswith("mixed"):
            self.model_format, self.tree_formats = "mixed", label.split(":")[1].split(",")
        else:
            self.model_format = label.split(":")[1]
            self.tree_formats = [self.model_format] * self.plan.depth
        self._assemble(keys, ks, ns, model, seed)
        return self

    @staticmethod
    def _measure_times(full, keys, negatives, target) -> tuple[float, float]:
        """Batched seconds per tree evaluation and per Bloom-filter query (reject-time weights)."""
        sample = list(negatives[:2000])
        t0 = time.perf_counter()
        full.staged_raw_scores(sample)
        tree_time = (time.perf_counter() - t0) / (len(sample) * full.num_trees)
        bf = BloomFilter().build(keys, config={"fpr": target})
        t0 = time.perf_counter()
        bf.contains_batch(sample)
        return tree_time, (time.perf_counter() - t0) / len(sample)

    def _assemble(self, keys: Sequence[Key], key_stats: np.ndarray, neg_stats: np.ndarray, full, seed: int) -> None:
        plan = self.plan
        self.depth = d = plan.depth
        self.trunks, self.branches, self.finals = [], [], []
        if d == 0:  # the plan is a plain Bloom filter: no model is stored
            self.model, self._model_blob = None, b""
            self.trunks = [_bf(keys, float(plan.trunk_fpr[0]), seed + _TRUNK_SEED)]
            return
        self.model, self._model_blob = freeze_model(full.truncate(d), self.model_format)
        # Same split of the build data, but no tied score sits on a threshold (duplicates were costly).
        self.branch_thresholds = np.array([
            separate_thresholds([th], np.r_[key_stats[:, j], neg_stats[:, j]], "left")[0]
            for j, th in enumerate(plan.branch_thresholds)], dtype=np.float64)
        self.final_thresholds = separate_thresholds(
            plan.final_thresholds, np.r_[key_stats[:, d - 1], neg_stats[:, d - 1]], "left")
        alive = np.ones(len(keys), dtype=bool)
        m = self.margin
        for j in range(d):
            s = key_stats[:, j]
            self.trunks.append(_bf([keys[i] for i in np.flatnonzero(alive)], plan.trunk_fpr[j],
                                   seed + _TRUNK_SEED + j))
            if j < d - 1:
                th = self.branch_thresholds[j]
                branch = alive & (s > th - m)  # keys this close to th are stored on both paths
                self.branches.append(_bf([keys[i] for i in np.flatnonzero(branch)], plan.branch_fpr[j],
                                         seed + _BRANCH_SEED + j))
                alive &= s <= th + m
            else:
                lo = np.searchsorted(self.final_thresholds, s - m, side="left")
                hi = np.searchsorted(self.final_thresholds, s + m, side="left")
                for r, fpr in enumerate(plan.final_fpr):
                    members = np.flatnonzero(alive & (lo <= r) & (hi >= r))
                    self.finals.append(_bf([keys[i] for i in members], fpr, seed + _FINAL_SEED + r))

    # ---------------------------------------------------------------- queries
    def contains_scored_batch(self, xs: Sequence[Key], staged: np.ndarray) -> np.ndarray:
        if self.depth == 0:
            return self.trunks[0].contains_batch(xs)
        staged = np.asarray(staged, dtype=np.float64).reshape(len(xs), -1)[:, : self.depth]
        out = np.zeros(len(xs), dtype=bool)
        active = np.arange(len(xs))
        for j in range(self.depth):
            if not active.size:
                break
            active = active[self.trunks[j].contains_batch([xs[i] for i in active])]
            s = staged[active, j]
            if j < self.depth - 1:
                exits = s > self.branch_thresholds[j]
                idx = active[exits]
                if idx.size:
                    out[idx] = self.branches[j].contains_batch([xs[i] for i in idx])
                active = active[~exits]
            else:
                region = np.searchsorted(self.final_thresholds, s, side="left")
                for r, bf in enumerate(self.finals):
                    idx = active[region == r]
                    if idx.size:
                        out[idx] = bf.contains_batch([xs[i] for i in idx])
        return out

    def contains_scored(self, x: Key, staged_row) -> bool:
        return bool(self.contains_scored_batch([x], np.asarray(staged_row, dtype=np.float64)[None, :])[0])

    def contains_batch(self, xs: Sequence[Key]) -> np.ndarray:
        xs = xs if isinstance(xs, (list, tuple)) else list(xs)
        if not xs:
            return np.zeros(0, dtype=bool)
        if self.depth == 0:
            return self.trunks[0].contains_batch(xs)
        if not all(hasattr(self.model, name) for name in ("features_batch", "tree_raw_scores")):
            return self.contains_scored_batch(xs, self.model.staged_raw_scores(xs, self.depth))
        out = np.zeros(len(xs), dtype=bool)
        active = np.arange(len(xs))
        features = None
        raw = np.zeros(len(xs), dtype=np.float64)
        for j in range(self.depth):
            keep = self.trunks[j].contains_batch([xs[i] for i in active])
            active, raw = active[keep], raw[keep]
            if features is not None:
                features = features[keep]
            if not active.size:
                break
            if features is None:
                features = self.model.features_batch([xs[i] for i in active])
            raw += self.model.tree_raw_scores(features, j)
            if j < self.depth - 1:
                exits = raw > self.branch_thresholds[j]
                idx = active[exits]
                if idx.size:
                    out[idx] = self.branches[j].contains_batch([xs[i] for i in idx])
                active, raw, features = active[~exits], raw[~exits], features[~exits]
            else:
                regions = np.searchsorted(self.final_thresholds, raw, side="left")
                for r, bf in enumerate(self.finals):
                    idx = active[regions == r]
                    if idx.size:
                        out[idx] = bf.contains_batch([xs[i] for i in idx])
            if not active.size:
                break
        return out

    def contains(self, x: Key) -> bool:
        if self.depth == 0:
            return self.trunks[0].contains(x)
        if not hasattr(self.model, "iter_raw_scores"):
            return bool(self.contains_batch([x])[0])
        scores = self.model.iter_raw_scores(x, self.depth)
        for j in range(self.depth):
            if not self.trunks[j].contains(x):
                return False
            raw = next(scores)
            if j < self.depth - 1:
                if raw > self.branch_thresholds[j]:
                    return self.branches[j].contains(x)
            else:
                r = int(np.searchsorted(self.final_thresholds, raw, side="left"))
                return self.finals[r].contains(x)
        raise AssertionError("cascade has no terminal stage")

    # ---------------------------------------------------------- serialization
    def to_bytes(self) -> bytes:
        k = len(self.finals)
        filters = b"".join(_pack_filter(bf) for bf in (*self.trunks, *self.branches, *self.finals))
        body = _PARAMS.pack(self.margin, self.depth, k, getattr(self, "seed", 0))
        if self.depth:
            body = (pack_model(self.model, self._model_blob) + body
                    + self.branch_thresholds.astype("<f8").tobytes() + self.final_thresholds.astype("<f8").tobytes())
        return pack_header(self.MAGIC, self.VERSION) + struct.pack("<B", self.depth > 0) + body + filters

    @classmethod
    def from_bytes(cls, blob: bytes) -> "CascadedLBF":
        off = check_header(blob, cls.MAGIC, cls.VERSION)
        f = cls()
        has_model = blob[off]
        off += 1
        if has_model:
            f.model, f._model_blob, off = unpack_model(blob, off)
        f.margin, f.depth, k, f.seed = _PARAMS.unpack_from(blob, off)
        off += _PARAMS.size
        d = f.depth
        if d:
            f.branch_thresholds = np.frombuffer(blob, dtype="<f8", count=d - 1, offset=off).astype(np.float64)
            off += 8 * (d - 1)
            f.final_thresholds = np.frombuffer(blob, dtype="<f8", count=k - 1, offset=off).astype(np.float64)
            off += 8 * (k - 1)
            seeds = ([f.seed + _TRUNK_SEED + j for j in range(d)] + [f.seed + _BRANCH_SEED + j for j in range(d - 1)]
                     + [f.seed + _FINAL_SEED + r for r in range(k)])
        else:
            seeds = [f.seed + _TRUNK_SEED]
        bfs = []
        for seed in seeds:
            bf, off = _unpack_filter(blob, off, seed)
            bfs.append(bf)
        if off != len(blob):
            raise ValueError("trailing bytes in CLBF payload")
        f.trunks, f.branches, f.finals = (bfs[:d], bfs[d : 2 * d - 1], bfs[2 * d - 1 :]) if d else (bfs, [], [])
        return f

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        filters = (*self.trunks, *self.branches, *self.finals)
        d.update(depth=self.depth, filter_bytes=sum(len(_pack_filter(bf)) for bf in filters),
                 trunk_keys=[bf.n for bf in self.trunks], branch_keys=[bf.n for bf in self.branches],
                 final_keys=[bf.n for bf in self.finals])
        if self.plan is not None:
            p = self.plan
            d.update(kind=p.kind, alpha=p.alpha, objective=p.objective, planned_bits=p.bits,
                     expected_trees=p.expected_trees, tree_formats=getattr(self, "tree_formats", []),
                     format_report=getattr(self, "format_report", {}),
                     expected_fpr=p.expected_fpr, trunk_fpr=[float(x) for x in p.trunk_fpr],
                     branch_fpr=[float(x) for x in p.branch_fpr], final_fpr=[float(x) for x in p.final_fpr])
        return d
