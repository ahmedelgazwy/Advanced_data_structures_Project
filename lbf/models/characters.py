"""Character representation shared by the URL models."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from lbf.utils.hashing import Key, to_bytes

PAD = 0
UNKNOWN = 1
VOCAB_SIZE = 97  # padding, unknown, printable ASCII (32..126)


def encode_characters(xs: Sequence[Key], max_length: int = 128) -> tuple[np.ndarray, np.ndarray]:
    if max_length < 1:
        raise ValueError("max_length must be positive")
    tokens = np.zeros((len(xs), max_length), dtype=np.int64)
    lengths = np.ones(len(xs), dtype=np.int64)
    for i, x in enumerate(xs):
        text = to_bytes(x).decode("utf-8")[:max_length]
        lengths[i] = max(1, len(text))
        tokens[i, :len(text)] = [ord(c) - 30 if 32 <= ord(c) <= 126 else UNKNOWN for c in text]
        if not text:
            tokens[i, 0] = UNKNOWN
    return tokens, lengths
