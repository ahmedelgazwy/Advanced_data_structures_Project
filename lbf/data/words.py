"""Second dataset: English words (keys) vs generated non-words (negatives).

Keys are the ~370k lowercase alphabetic words of dwyl/english-words. The
in-distribution negatives are a 50/50 mix of

* `uniform`: letters drawn uniformly, lengths drawn from the key length
  distribution (easy negatives), and
* `markov2`: strings from an order-2 character Markov chain fitted on the
  keys (pronounceable non-words, hard negatives).

The shift set `markov4` comes from an order-4 chain: non-words that look much
more like English than anything seen in training, i.e. a drift toward
key-like queries. Real words are removed from every negative set.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lbf.data import download
from lbf.data.splits import SPLITS
from lbf.data.store import write_dataset

DATASET = "words"
DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "n_negatives": 400_000,  # in-distribution negatives, half uniform, half markov2
    "n_shift": 100_000,  # markov4 shift set
    "split_fractions": [0.6, 0.2, 0.2],
    "max_len": 30,
}

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_END = 26  # output symbol that ends a word
_PAD = 26  # context symbol before the first letter
_BASE = 27


def load_words() -> list[str]:
    text = download.fetch("english_words").read_text(encoding="utf-8")
    words = {w.strip().lower() for w in text.split()}
    return sorted(w for w in words if w.isascii() and w.isalpha())


def _decode(codes: np.ndarray) -> list[str]:
    """Rows of letter codes (-1 = no letter) -> strings."""
    letters = np.array(list(ALPHABET))
    return ["".join(letters[row[row >= 0]]) for row in codes]


class CharMarkov:
    """Order-n character Markov chain with vectorized sampling."""

    def __init__(self, order: int):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order

    def fit(self, words: list[str]) -> "CharMarkov":
        top = _BASE ** (self.order - 1)
        ctx_codes, nexts = [], []
        for w in words:
            ctx = sum(_PAD * _BASE**j for j in range(self.order))
            for ch in w:
                sym = ord(ch) - 97
                ctx_codes.append(ctx)
                nexts.append(sym)
                ctx = ctx // _BASE + sym * top
            ctx_codes.append(ctx)
            nexts.append(_END)
        pairs, counts = np.unique(np.asarray(ctx_codes, np.int64) * _BASE + np.asarray(nexts), return_counts=True)
        self.contexts, row = np.unique(pairs // _BASE, return_inverse=True)
        table = np.zeros((len(self.contexts), _BASE), dtype=np.float64)
        np.add.at(table, (row, pairs % _BASE), counts)
        self.cdf = np.cumsum(table / table.sum(axis=1, keepdims=True), axis=1)
        return self

    def sample(self, n: int, rng: np.random.Generator, max_len: int) -> list[str]:
        top = _BASE ** (self.order - 1)
        ctx = np.full(n, sum(_PAD * _BASE**j for j in range(self.order)), dtype=np.int64)
        codes = np.full((n, max_len), -1, dtype=np.int64)
        alive = np.arange(n)
        for step in range(max_len):
            rows = np.searchsorted(self.contexts, ctx[alive])
            u = rng.random(len(alive))
            sym = (self.cdf[rows] < u[:, None]).sum(axis=1)
            sym = np.minimum(sym, _END)  # guard against cdf rounding just below 1
            cont = sym != _END
            codes[alive[cont], step] = sym[cont]
            ctx[alive[cont]] = ctx[alive[cont]] // _BASE + sym[cont] * top
            alive = alive[cont]
            if not len(alive):
                break
        return _decode(codes)


def uniform_strings(n: int, lengths: np.ndarray, rng: np.random.Generator) -> list[str]:
    """Uniform random letters with lengths resampled from `lengths`."""
    lens = rng.choice(lengths, size=n)
    max_len = int(lens.max())
    codes = rng.integers(0, 26, size=(n, max_len))
    codes[np.arange(max_len)[None, :] >= lens[:, None]] = -1
    return _decode(codes)


def _collect(generate, n: int, exclude: set[str], batch: int) -> list[str]:
    """Draw batches until n new distinct strings not in `exclude` are found."""
    out: dict[str, None] = {}
    rounds = 0
    while len(out) < n:
        for s in generate(batch):
            if s and s not in exclude and s not in out:
                out[s] = None
        rounds += 1
        if rounds > 200:
            raise RuntimeError(f"could only generate {len(out)} of {n} strings")
    return list(out)[:n]


def build(**overrides: Any) -> dict:
    params = {**DEFAULTS, **overrides}
    rng = np.random.default_rng(params["seed"])
    words = load_words()
    word_set = set(words)
    lengths = np.fromiter((len(w) for w in words), dtype=np.int64, count=len(words))
    stats: dict[str, Any] = {"keys": len(words), "key_length_mean": float(lengths.mean())}

    n_half = params["n_negatives"] // 2
    max_len = params["max_len"]
    markov2 = CharMarkov(2).fit(words)
    uniform = _collect(lambda b: uniform_strings(b, lengths, rng), n_half, word_set, batch=n_half)
    taken = word_set | set(uniform)
    mk2 = _collect(lambda b: markov2.sample(b, rng, max_len), params["n_negatives"] - n_half, taken, batch=n_half)
    negatives = pd.DataFrame({"key": uniform + mk2, "source": ["uniform"] * len(uniform) + ["markov2"] * len(mk2)})

    order = rng.permutation(len(negatives))
    fractions = np.asarray(params["split_fractions"], dtype=float)
    cuts = np.round(np.cumsum(fractions / fractions.sum())[:-1] * len(order)).astype(int)
    splits = {
        name: negatives.iloc[np.sort(idx)].reset_index(drop=True) for name, idx in zip(SPLITS, np.split(order, cuts))
    }

    taken |= set(mk2)
    markov4 = CharMarkov(4).fit(words)
    shift = _collect(lambda b: markov4.sample(b, rng, max_len), params["n_shift"], taken, batch=params["n_shift"])
    shifted = {"markov4": pd.DataFrame({"key": shift, "source": "markov4"})}

    stats["split_sizes"] = {name: int(len(df)) for name, df in splits.items()}
    stats["negatives_by_source"] = negatives["source"].value_counts().to_dict()
    for name, strings in [("uniform", uniform), ("markov2", mk2), ("markov4", shift)]:
        stats[f"length_mean_{name}"] = float(np.mean([len(s) for s in strings]))
    stats["sources"] = {"english_words": download.provenance("english_words")}
    return write_dataset(DATASET, pd.DataFrame({"key": words}), splits, shifted, params, stats)
