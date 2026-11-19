"""Cascade optimizer for the cascaded learned Bloom filter (CLBF; Sato & Matsui, arXiv 2502.03696).

Port of the authors' C++ `find_optimal_parameters`
(third_party/CascadedLBF/src/clbf/find_optimal_parameters.h, commit 5927949).

A CLBF has up to D stages, one boosting tree each. Stage i has a trunk Bloom
filter (FPR t_i; a miss rejects early), then adds tree i's score. If i < d-1 and
the running raw score is above th_b[i], the query exits to branch filter i
(FPR b_i); after the last stage d-1 it goes to one of k final filters (FPR f_l)
by score region. Inputs are the staged raw scores of the keys and of the tuning
negatives, shape (n, D).

Search, as in the reference:
1. Branch-threshold candidates: for alpha in {0.1, 0.01, 0.001, 1e-4, 0, off},
   th_b[i] is the score exceeded by an alpha share of tuning negatives at stage i.
2. Per candidate, stage statistics: the shares of keys / negatives reaching
   each stage (g, h), branching at each stage, and per final region if the
   cascade ended there (k = 8 regions from a KL dynamic program over N = 100
   equal-width segments). A 1e-3 pseudo-count is added like the reference.
3. A DP over (stage i, cumulative trunk FPR p^j, p = 0.5, j < P = 20) chooses
   every trunk FPR and the last stage d. It minimises
   lambda * memory / M_BF + (1 - lambda) * reject_time / R_BF,
   where M_BF / R_BF are a plain Bloom filter's memory and time at F.
4. Branch and final FPRs follow f proportional to g/h, with regions saturating
   at f = 1 removed iteratively (water-filling).
5. The best candidate is compared with the PLBF special case (no trunks or
   branches, final regions at stage d) and with a plain Bloom filter (d = 0).

All filter sizes here use the Bloom formula n * ln(1/f) / ln^2 2. On top of that,
`FixedCosts` (idea 1, round 2) charges the bytes every stored filter and threshold
costs regardless of its size. The reference ignores them, which made deep cascades
(many cheap trees, each with a trunk and a branch filter) come out several percent
over plan. With the CLBF's own costs passed in, the plan matches the built filter.

Ablation switches (all on by default, as in the reference): `branches` (exit
filters), `trunks` (early-reject filters), `fixed_depth` (force d instead of
choosing it) and `allow_bloom` (the plain Bloom-filter fallback).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LN2_SQ = np.log(2.0) ** 2
ALPHAS = (0.1, 0.01, 0.001, 0.0001, 0.0, -1.0)  # -1: never branch
PSEUDO = 1e-3


@dataclass(frozen=True)
class FixedCosts:
    """Bytes a cascade pays per stored filter and threshold, beyond the filters' bit arrays.

    filter: framing of a filter that stores bits; trivial: an accept-all (FPR 1) or empty
    filter; threshold: one branch or final-region threshold. All zero reproduces the reference.
    """

    filter: float = 0.0
    trivial: float = 0.0
    threshold: float = 0.0

    def filters(self, n_keys, fpr) -> np.ndarray:
        """Fixed bits of filters holding n_keys keys at FPR fpr (trivial when f >= 1 or no keys)."""
        trivial = (np.asarray(fpr) >= 1) | (np.asarray(n_keys) <= 0)
        return 8.0 * np.where(trivial, self.trivial, self.filter)

    def plan_bits(self, n, trunk_fpr, trunk_g, branch_fpr, branch_g, final_fpr, final_g) -> float:
        """Exact fixed bits of a finished plan."""
        d, k = len(trunk_fpr), len(final_fpr)
        return float(self.filters(n * np.asarray(trunk_g), trunk_fpr).sum()
                     + self.filters(n * np.asarray(branch_g), branch_fpr).sum()
                     + self.filters(n * np.asarray(final_g), final_fpr).sum()
                     + 8.0 * self.threshold * (max(d - 1, 0) + max(k - 1, 0)))


def bf_bits(n, f):
    """Reference get_mem_usage_bits_bf: 0 if n == 0 or f >= 1."""
    n = np.asarray(n, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        bits = n * -np.log(f) / LN2_SQ
    return np.where((n == 0) | (f >= 1), 0.0, bits)


def tilde_f(g, h, target, g1=0.0, h1=0.0):
    """Reference tilde_f: FPR proportional to g / h, clipped to [1e-18, 1]."""
    g = np.asarray(g, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    if 1 - g1 <= 0:
        return np.ones_like(g)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.clip((target - h1) * g / ((1 - g1) * h), 1e-18, 1.0)
    f = np.where((g == 0) | (target - h1 <= 0), 1e-18, f)
    return np.where(h == 0, 1.0, f)


def branch_candidates(neg_stats: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """(alpha, th_b) pairs; th_b[i] is exceeded by an alpha share of negatives at stage i."""
    n_neg, depth = neg_stats.shape
    ordered = -np.sort(-neg_stats[:, : depth - 1], axis=0)  # descending per stage
    out = []
    for alpha in ALPHAS:
        if alpha < 0:
            out.append((alpha, np.full(depth - 1, np.inf)))
        else:
            idx = min(n_neg - 1, int(n_neg * alpha))
            out.append((alpha, ordered[idx].astype(np.float64)))
    return out


def final_regions(pos_ratio: np.ndarray, neg_ratio: np.ndarray, grid: np.ndarray, k: int):
    """Reference get_optimal_thresholds_N: k regions over N segments maximising KL (log2)."""
    n_seg = len(pos_ratio)
    acc_p = np.r_[0.0, np.cumsum(pos_ratio)]
    acc_n = np.r_[0.0, np.cumsum(neg_ratio)]
    dp = np.full((k + 1, n_seg), -np.inf)
    pre = np.full((k + 1, n_seg), -1, dtype=np.int64)
    dp[1] = acc_p[1:] * np.log2(acc_p[1:] / acc_n[1:])
    # weight[j, l] = KL term of segments l+1..j, valid for l < j (all segments at once).
    pos = acc_p[1:, None] - acc_p[None, 1:]
    neg = acc_n[1:, None] - acc_n[None, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = pos * np.log2(pos / neg)
    rows, cols = np.indices((n_seg, n_seg))
    for i in range(2, k + 1):
        valid = (cols >= i - 2) & (cols < rows) & (rows >= i - 1)
        cand = np.where(valid, dp[i - 1][None, :] + weight, -np.inf)
        cand = np.where(np.isnan(cand), -np.inf, cand)
        best = np.argmax(cand, axis=1)  # first maximum per row, like the reference's strict ">"
        value = cand[np.arange(n_seg), best]
        ok = value > -np.inf
        dp[i, ok], pre[i, ok] = value[ok], best[ok]
    best_idx = np.zeros(k + 1, dtype=np.int64)
    now = n_seg - 1
    best_idx[k] = now
    for i in range(k - 1, -1, -1):
        now = pre[i + 1, now]
        best_idx[i] = now
    if not np.all(np.diff(best_idx) >= 0):  # reference fallback
        best_idx = np.array([i - 1 for i in range(k)] + [n_seg - 1])
    th_f = np.array([grid[best_idx[i]] for i in range(1, k)], dtype=np.float64)
    g = acc_p[best_idx[1:] + 1] - acc_p[best_idx[:-1] + 1]
    h = acc_n[best_idx[1:] + 1] - acc_n[best_idx[:-1] + 1]
    return g, h, th_f


@dataclass
class StageStatistics:
    raw_g: np.ndarray  # (D,)  share of keys reaching stage i
    raw_h: np.ndarray  # (D,)  share of negatives reaching stage i
    branch_g: np.ndarray  # (D-1,) share of keys branching at stage i
    branch_h: np.ndarray  # (D-1,)
    final_g: np.ndarray  # (D, k) per region if stage i were last
    final_h: np.ndarray  # (D, k)
    th_f: np.ndarray  # (D, k-1)


def stage_statistics(pos: np.ndarray, neg: np.ndarray, th_b: np.ndarray, k: int, n_seg: int) -> StageStatistics:
    n_pos, depth = pos.shape
    n_neg = neg.shape[0]
    lo = np.minimum(pos.min(axis=0), neg.min(axis=0))
    hi = np.maximum(pos.max(axis=0), neg.max(axis=0))
    alive_p = np.ones(n_pos, dtype=bool)
    alive_n = np.ones(n_neg, dtype=bool)
    raw_g, raw_h, br_g, br_h, fin_g, fin_h, th_f = [], [], [], [], [], [], []
    for i in range(depth):
        raw_g.append((alive_p.sum() + PSEUDO) / n_pos)
        raw_h.append((alive_n.sum() + PSEUDO) / n_neg)
        grid = lo[i] + (hi[i] - lo[i]) * np.arange(1, n_seg) / n_seg
        cp = np.bincount(np.searchsorted(grid, pos[alive_p, i], side="left"), minlength=n_seg)
        cn = np.bincount(np.searchsorted(grid, neg[alive_n, i], side="left"), minlength=n_seg)
        g, h, t = final_regions((cp + PSEUDO) / n_pos, (cn + PSEUDO) / n_neg, grid, k)
        fin_g.append(g)
        fin_h.append(h)
        th_f.append(t)
        if i < depth - 1:
            bp = alive_p & (pos[:, i] > th_b[i])
            bn = alive_n & (neg[:, i] > th_b[i])
            br_g.append((bp.sum() + PSEUDO) / n_pos)
            br_h.append((bn.sum() + PSEUDO) / n_neg)
            alive_p &= ~bp
            alive_n &= ~bn
    return StageStatistics(np.array(raw_g), np.array(raw_h), np.array(br_g), np.array(br_h),
                           np.array(fin_g), np.array(fin_h), np.array(th_f))


def water_fill(branch_g, branch_h, final_g, final_h, target):
    """Branch and final FPRs: f_i = (F - H_sat) g_i / (G_rest h_i), saturating regions removed iteratively.

    Same fixed point as the reference loop, except that it normalises by the
    key share of the regions still in play (G_rest) instead of 1 - G_sat. The
    two agree when the shares sum to 1; with the reference's pseudo-counts they
    sum to slightly more, and 1 - G_sat can reach 0, which drives every region
    to FPR 1 (a plan that accepts everything). Returns None if the saturated
    regions alone exceed the target.
    """
    g = np.r_[branch_g, final_g].astype(np.float64)
    h = np.r_[branch_h, final_h].astype(np.float64)
    sat = np.zeros(len(g), dtype=bool)
    while True:
        h1, g_rest = h[sat].sum(), g[~sat].sum()
        if target - h1 <= 0 or g_rest <= 0:
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            f = (target - h1) * g / (g_rest * h)
        f = np.where(g == 0, 1e-18, f)
        f = np.where(h == 0, 1.0, np.clip(f, 1e-18, 1.0))
        f[sat] = 1.0
        newly = ~sat & (f >= 1.0)
        if not newly.any():
            return f[: len(branch_g)], f[len(branch_g):]
        sat |= newly


@dataclass
class CascadePlan:
    depth: int  # d; 0 means "plain Bloom filter"
    trunk_fpr: np.ndarray  # t, (d,)
    branch_fpr: np.ndarray  # b, (d-1,)
    final_fpr: np.ndarray  # f, (k,)
    branch_thresholds: np.ndarray  # th_b, (d-1,)
    final_thresholds: np.ndarray  # th_f, (k-1,)
    objective: float
    bits: float  # model + filters, by formula
    expected_fpr: float
    alpha: float
    kind: str  # "cascade", "plbf" or "bloom"
    expected_trees: float = 0.0  # trees evaluated per negative query (reject cost, hardware-free)
    trunk_g: np.ndarray = field(default_factory=lambda: np.zeros(0))
    branch_g: np.ndarray = field(default_factory=lambda: np.zeros(0))
    final_g: np.ndarray = field(default_factory=lambda: np.zeros(0))


def optimize_cascade(
    pos_stats: np.ndarray,
    neg_stats: np.ndarray,
    target_fpr: float,
    tree_bits: np.ndarray,
    lam: float = 1.0,
    mu: float = 0.0,
    tree_time: float = 1.0,
    bf_time: float = 1.0,
    regions: int = 8,
    segments: int = 100,
    levels: int = 20,
    p_base: float = 0.5,
    fixed: FixedCosts = FixedCosts(),
    branches: bool = True,
    trunks: bool = True,
    fixed_depth: int | None = None,
    allow_bloom: bool = True,
) -> CascadePlan:
    """Optimal cascade for staged scores pos_stats (keys) and neg_stats (tuning negatives)."""
    if not 0 < target_fpr < 1:
        raise ValueError("target FPR must be in (0, 1)")
    if not 0 <= lam <= 1 or not 0 <= mu <= 1:
        raise ValueError("lambda and mu must be in [0, 1]")
    n = len(pos_stats)
    if fixed_depth is not None:
        if not 1 <= fixed_depth <= pos_stats.shape[1]:
            raise ValueError("fixed_depth must be in [1, number of trees]")
        pos_stats, neg_stats = pos_stats[:, :fixed_depth], neg_stats[:, :fixed_depth]
    depth = pos_stats.shape[1]
    k, F = regions, target_fpr
    tree_bits = np.asarray(tree_bits, dtype=np.float64)[:depth]
    m_bf = float(bf_bits(n, F))
    pw = p_base ** np.arange(levels)
    filter_bits, threshold_bits = 8.0 * fixed.filter, 8.0 * fixed.threshold
    # the k final filters and k-1 region thresholds of whichever stage ends the cascade
    final_fixed = k * filter_bits + (k - 1) * threshold_bits

    def cost(mem_bits, time):
        return lam * mem_bits / m_bf + (1 - lam) * time / bf_time

    best: CascadePlan | None = None
    for alpha, th_b in branch_candidates(neg_stats):
        if alpha >= 0 and not branches:
            continue
        st = stage_statistics(pos_stats, neg_stats, th_b, k, segments)
        final_bits = np.array([[bf_bits(n * st.final_g[i], tilde_f(st.final_g[i], st.final_h[i] * pw[J], F)).sum()
                                for J in range(levels)] for i in range(depth)]) + final_fixed
        dp = np.full((depth + 1, levels), np.inf)
        pre = np.zeros((depth, levels, 2), dtype=np.int64)
        for i in range(depth - 1, -1, -1):
            for j in range(levels):
                js = np.arange(levels - j if trunks else 1)  # trunk exponent j_ at this stage
                trunk = (bf_bits(n * st.raw_g[i], pw[js]) + tree_bits[i]
                         + fixed.filters(n * st.raw_g[i], pw[js]))
                time = (mu * st.raw_g[i] + (1 - mu) * st.raw_h[i] * pw[j + js]) * tree_time
                end_here = cost(trunk + final_bits[i, j + js], time)
                if fixed_depth is not None and i < depth - 1:
                    end_here = np.full_like(end_here, np.inf)  # ablation: the cascade must reach stage d
                o1 = int(np.argmin(end_here))
                if i == depth - 1:
                    dp[i, j], pre[i, j] = end_here[o1], (1, o1)
                    continue
                branch = (bf_bits(n * st.branch_g[i], tilde_f(st.branch_g[i], st.branch_h[i] * pw[j + js], F))
                          + filter_bits + threshold_bits)
                go_on = cost(trunk + branch, time) + dp[i + 1, j + js]
                o2 = int(np.argmin(go_on))
                dp[i, j], pre[i, j] = (end_here[o1], (1, o1)) if end_here[o1] < go_on[o2] else (go_on[o2], (2, o2))

        steps, i, j = [], 0, 0
        while True:
            choice, j_ = pre[i, j]
            steps.append(int(j_))
            if choice == 1:
                break
            j += int(j_)
            i += 1
        d = len(steps)
        t = pw[steps]
        cum = np.cumsum(steps)
        branch_g = st.branch_g[: d - 1]
        branch_h = st.branch_h[: d - 1] * pw[cum[: d - 1]] if d > 1 else np.zeros(0)
        final_g, final_h = st.final_g[d - 1], st.final_h[d - 1] * p_base ** cum[-1]
        filled = water_fill(branch_g, branch_h, final_g, final_h, F)
        if filled is None:
            continue
        b, f = filled
        if (branch_h * b).sum() + (final_h * f).sum() > F * (1 + 1e-9):
            continue  # never accept a plan that misses the target
        mem = (tree_bits[:d].sum() + bf_bits(n * st.raw_g[:d], t).sum() + bf_bits(n * branch_g, b).sum()
               + bf_bits(n * final_g, f).sum() + fixed.plan_bits(n, t, st.raw_g[:d], b, branch_g, f, final_g))
        time = float((mu * st.raw_g[:d] + (1 - mu) * st.raw_h[:d] * np.cumprod(t)).sum() * tree_time)
        objective = cost(mem, time)
        if best is None or objective < best.objective:
            best = CascadePlan(d, t, b, f, th_b[: d - 1].copy(), st.th_f[d - 1].copy(), float(objective),
                               float(mem), float((branch_h * b).sum() + (final_h * f).sum()), alpha, "cascade",
                               float((st.raw_h[:d] * np.cumprod(t)).sum()),
                               st.raw_g[:d].copy(), branch_g.copy(), final_g.copy())

    # PLBF special case at the chosen depth: no trunk or branch filters.
    d = best.depth if best is not None else depth
    st = stage_statistics(pos_stats[:, :d], neg_stats[:, :d], np.full(max(d - 1, 0), np.inf), k, segments)
    filled = water_fill(np.zeros(0), np.zeros(0), st.final_g[d - 1], st.final_h[d - 1], F)
    f = filled[1] if filled is not None else None
    if f is not None and (st.final_h[d - 1] * f).sum() <= F * (1 + 1e-9):
        mem = (tree_bits[:d].sum() + bf_bits(n * st.final_g[d - 1], f).sum()
               + fixed.plan_bits(n, np.ones(d), np.ones(d), np.ones(d - 1), np.zeros(d - 1), f, st.final_g[d - 1]))
        objective = cost(mem, d * tree_time)
        if best is None or objective < best.objective:
            best = CascadePlan(d, np.ones(d), np.zeros(d - 1), f, np.full(d - 1, np.inf), st.th_f[d - 1].copy(),
                               float(objective), float(mem), float((st.final_h[d - 1] * f).sum()), -1.0, "plbf",
                               float(d), np.ones(d), np.zeros(d - 1), st.final_g[d - 1].copy())
    # Plain Bloom filter: memory ratio 1 (plus one filter's framing), no model time.
    m_plain = m_bf + filter_bits
    if allow_bloom and (best is None or cost(m_plain, 0.0) < best.objective):
        best = CascadePlan(0, np.array([F]), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0),
                           float(cost(m_plain, 0.0)), m_plain, F, 0.0, "bloom")
    if best is None:
        raise ValueError("no cascade meets the target under these ablation settings")
    return best


# ------------------------------------------------------------------ idea 1: per-tree formats
def evaluate_structure(
    pos_stats: np.ndarray,
    neg_stats: np.ndarray,
    target_fpr: float,
    tree_bits: np.ndarray,
    steps: list[int],
    alpha_index: int,
    lam: float = 1.0,
    mu: float = 0.0,
    tree_time: float = 1.0,
    bf_time: float = 1.0,
    regions: int = 8,
    segments: int = 100,
    p_base: float = 0.5,
    fixed: FixedCosts = FixedCosts(),
) -> CascadePlan | None:
    """Exact plan for a fixed structure (depth, trunk exponents, branch candidate) on these scores.

    Recomputes branch thresholds, statistics and FPRs from the given staged scores, so a structure
    chosen with approximate statistics is re-planned exactly on the model that will be stored.
    Returns None if the structure cannot meet the target.
    """
    n, d, F = len(pos_stats), len(steps), target_fpr
    pos, neg = pos_stats[:, :d], neg_stats[:, :d]
    alpha, th_b = branch_candidates(neg)[alpha_index] if d > 1 else (ALPHAS[alpha_index], np.zeros(0))
    st = stage_statistics(pos, neg, th_b, regions, segments)
    steps_arr = np.asarray(steps)
    t, cum = p_base ** steps_arr, np.cumsum(steps_arr)
    branch_g = st.branch_g[: d - 1]
    branch_h = st.branch_h[: d - 1] * p_base ** cum[: d - 1] if d > 1 else np.zeros(0)
    final_g, final_h = st.final_g[d - 1], st.final_h[d - 1] * p_base ** cum[-1]
    filled = water_fill(branch_g, branch_h, final_g, final_h, F)
    if filled is None:
        return None
    b, f = filled
    expected = float((branch_h * b).sum() + (final_h * f).sum())
    if expected > F * (1 + 1e-9):
        return None
    mem = (np.asarray(tree_bits, dtype=np.float64)[:d].sum() + bf_bits(n * st.raw_g[:d], t).sum()
           + bf_bits(n * branch_g, b).sum() + bf_bits(n * final_g, f).sum()
           + fixed.plan_bits(n, t, st.raw_g[:d], b, branch_g, f, final_g))
    time = float((mu * st.raw_g[:d] + (1 - mu) * st.raw_h[:d] * np.cumprod(t)).sum() * tree_time)
    objective = lam * mem / float(bf_bits(n, F)) + (1 - lam) * time / bf_time
    return CascadePlan(d, t, b, f, th_b.copy(), st.th_f[d - 1].copy(), float(objective), float(mem), expected,
                       alpha, "cascade", float((st.raw_h[:d] * np.cumprod(t)).sum()),
                       st.raw_g[:d].copy(), branch_g.copy(), final_g.copy())


def optimize_cascade_formats(
    stats: dict[str, tuple[np.ndarray, np.ndarray]],
    tree_bits: dict[str, np.ndarray],
    target_fpr: float,
    lam: float = 1.0,
    mu: float = 0.0,
    tree_time: float = 1.0,
    bf_time: float = 1.0,
    regions: int = 8,
    segments: int = 100,
    levels: int = 20,
    p_base: float = 0.5,
    fixed: FixedCosts = FixedCosts(),
) -> list[tuple[float, int, list[int], list[str]]]:
    """CLBF DP where every stage also picks its tree's storage format.

    stats[fmt] = (key staged scores, negative staged scores) of the model with *every* tree in
    fmt; tree_bits[fmt][i] = bits of tree i in fmt. Stage i's statistics are taken from the
    model in the format chosen for stage i: an approximation, since a mixed model's running
    score mixes formats (quantisation moves scores by at most ~3e-3 for q8). Callers re-plan
    the chosen structures exactly with `evaluate_structure` on the real mixed model.

    Returns (approximate objective, alpha index, trunk exponents, per-stage formats), one per
    branch candidate, best first.
    """
    fmts = list(stats)
    n = len(next(iter(stats.values()))[0])
    depth = min(s[0].shape[1] for s in stats.values())
    k, F = regions, target_fpr
    m_bf = float(bf_bits(n, F))
    pw = p_base ** np.arange(levels)
    filter_bits, threshold_bits = 8.0 * fixed.filter, 8.0 * fixed.threshold
    final_fixed = k * filter_bits + (k - 1) * threshold_bits

    def cost(mem_bits, time):
        return lam * mem_bits / m_bf + (1 - lam) * time / bf_time

    out = []
    for ai in range(len(ALPHAS)):
        st = {}
        for fm in fmts:
            pos, neg = stats[fm][0][:, :depth], stats[fm][1][:, :depth]
            st[fm] = stage_statistics(pos, neg, branch_candidates(neg)[ai][1], k, segments)
        final_bits = {fm: np.array([[bf_bits(n * st[fm].final_g[i], tilde_f(st[fm].final_g[i],
                                                                              st[fm].final_h[i] * pw[J], F)).sum()
                                     for J in range(levels)] for i in range(depth)]) + final_fixed
                      for fm in fmts}
        dp = np.full((depth + 1, levels), np.inf)
        pre: dict[tuple[int, int], tuple[int, int, str]] = {}
        for i in range(depth - 1, -1, -1):
            for j in range(levels):
                js = np.arange(levels - j)
                best = (np.inf, 1, 0, fmts[0])
                for fm in fmts:
                    s = st[fm]
                    trunk = bf_bits(n * s.raw_g[i], pw[js]) + tree_bits[fm][i] + fixed.filters(n * s.raw_g[i], pw[js])
                    time = (mu * s.raw_g[i] + (1 - mu) * s.raw_h[i] * pw[j + js]) * tree_time
                    end_here = cost(trunk + final_bits[fm][i, j + js], time)
                    o = int(np.argmin(end_here))
                    if end_here[o] < best[0]:
                        best = (end_here[o], 1, o, fm)
                    if i < depth - 1:
                        branch = (bf_bits(n * s.branch_g[i], tilde_f(s.branch_g[i], s.branch_h[i] * pw[j + js], F))
                                  + filter_bits + threshold_bits)
                        go_on = cost(trunk + branch, time) + dp[i + 1, j + js]
                        o = int(np.argmin(go_on))
                        if go_on[o] < best[0]:
                            best = (go_on[o], 2, o, fm)
                dp[i, j] = best[0]
                pre[(i, j)] = best[1:]
        steps, formats, i, j = [], [], 0, 0
        while True:
            choice, j_, fm = pre[(i, j)]
            steps.append(int(j_))
            formats.append(fm)
            if choice == 1:
                break
            j += int(j_)
            i += 1
        out.append((float(dp[0, 0]), ai, steps, formats))
    return sorted(out, key=lambda r: r[0])
