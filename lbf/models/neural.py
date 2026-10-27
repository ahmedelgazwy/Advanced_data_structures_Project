"""Small character models: PyTorch training, NumPy inference and INT8 storage."""

from __future__ import annotations

import io
import json
import struct
import sys
import zipfile
from typing import Sequence

import numpy as np

from lbf.models.base import Model
from lbf.models.characters import VOCAB_SIZE, encode_characters
from lbf.utils.hashing import Key
from lbf.utils.serialization import check_header, pack_header


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def _positions(length: int, width: int) -> np.ndarray:
    angles = np.arange(length)[:, None] / np.power(10000, np.arange(0, width, 2) / width)
    out = np.empty((length, width), dtype=np.float32)
    out[:, 0::2], out[:, 1::2] = np.sin(angles), np.cos(angles)
    return out


class _CharacterModel(Model):
    VERSION = 1

    def __init__(self, seed=0, max_length=128, epochs=3, batch_size=64, learning_rate=0.001,
                 verbose=False, **architecture):
        if max_length < 1 or epochs < 1 or batch_size < 1 or learning_rate <= 0:
            raise ValueError("invalid character training configuration")
        self.config = dict(seed=seed, max_length=max_length, epochs=epochs, batch_size=batch_size,
                           learning_rate=learning_rate, verbose=bool(verbose), **architecture)
        self._weights = None
        self._blob = None
        self._format = "native"
        self.training_history = []

    def _network(self):
        import torch
        from torch import nn
        from torch.nn.utils.rnn import pack_padded_sequence

        c = self.config
        family = self.name

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                width = c["embedding_dim"]
                self.embedding = nn.Embedding(VOCAB_SIZE, width, padding_idx=0)
                if family == "char_cnn":
                    self.convs = nn.ModuleList()
                    for channels in c["channels"]:
                        self.convs.append(nn.Conv1d(width, channels, 3, padding=1))
                        width = channels
                elif family == "char_gru":
                    self.gru = nn.GRU(width, c["hidden_dim"], batch_first=True)
                    width = c["hidden_dim"]
                else:
                    self.layers = nn.ModuleList([
                        nn.TransformerEncoderLayer(width, c["heads"], c["feedforward_dim"],
                                                   dropout=0, batch_first=True)
                        for _ in range(c["layers"])
                    ])
                self.output = nn.Linear(width, 1)

            def forward(self, tokens, lengths):
                x = self.embedding(tokens)
                mask = torch.arange(tokens.shape[1])[None, :] >= lengths[:, None]
                if family == "char_cnn":
                    x = x.transpose(1, 2)
                    for conv in self.convs:
                        x = torch.relu(conv(x))
                        x = x.masked_fill(mask[:, None, :], 0)
                    x = x.masked_fill(mask[:, None, :], -float("inf")).amax(dim=2)
                elif family == "char_gru":
                    packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
                    _, hidden = self.gru(packed)
                    x = hidden[0]
                else:
                    x = x + torch.from_numpy(_positions(tokens.shape[1], c["embedding_dim"]))
                    for layer in self.layers:
                        x = layer(x, src_key_padding_mask=mask)
                    x = x.masked_fill(mask[:, :, None], 0).sum(dim=1) / lengths[:, None]
                return self.output(x).squeeze(1)

        return Network()

    def fit(self, keys: Sequence[Key], negatives: Sequence[Key]) -> "_CharacterModel":
        import torch
        from torch import nn

        if not len(keys) or not len(negatives):
            raise ValueError("character training needs both keys and negatives")
        torch.manual_seed(self.config["seed"])
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        network = self._network()
        tokens, lengths = encode_characters([*keys, *negatives], self.config["max_length"])
        labels = np.r_[np.ones(len(keys)), np.zeros(len(negatives))].astype(np.float32)
        rng = np.random.default_rng(self.config["seed"])
        optimizer = torch.optim.Adam(network.parameters(), lr=self.config["learning_rate"])
        loss = nn.BCEWithLogitsLoss()
        network.train()
        self.training_history = []
        for epoch in range(self.config["epochs"]):
            order = rng.permutation(len(labels))
            total_loss = 0.0
            for start in range(0, len(order), self.config["batch_size"]):
                rows = order[start:start + self.config["batch_size"]]
                n = int(lengths[rows].max())
                optimizer.zero_grad()
                logits = network(torch.from_numpy(tokens[rows, :n]), torch.from_numpy(lengths[rows]))
                batch_loss = loss(logits, torch.from_numpy(labels[rows]))
                if not torch.isfinite(batch_loss):
                    raise ValueError("non-finite character training loss")
                batch_loss.backward()
                optimizer.step()
                total_loss += float(batch_loss.detach()) * len(rows)
            self.training_history.append(dict(epoch=epoch + 1, loss=total_loss / len(labels),
                                              examples=len(labels)))
            if self.config['verbose']:
                print(f"[{self.name}] epoch {epoch + 1}/{self.config['epochs']}: "
                      f"loss={total_loss / len(labels):.6f}, examples={len(labels)}", file=sys.stderr, flush=True)
        self._weights = {k: v.detach().numpy().copy() for k, v in network.state_dict().items()}
        self._format, self._blob = "native", None
        return self

    def _forward(self, tokens: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        w = self._weights
        x = w["embedding.weight"][tokens]
        mask = np.arange(tokens.shape[1])[None, :] >= lengths[:, None]
        if self.name == "char_cnn":
            for i in range(len(self.config["channels"])):
                kernel, bias = w[f"convs.{i}.weight"], w[f"convs.{i}.bias"]
                padded = np.pad(x, ((0, 0), (1, 1), (0, 0)))
                out = np.broadcast_to(bias, (*x.shape[:2], len(bias))).copy()
                for offset in range(3):
                    out += padded[:, offset:offset + x.shape[1]] @ kernel[:, :, offset].T
                x = np.maximum(out, 0)
                x = np.where(mask[:, :, None], 0, x)
            x = np.where(mask[:, :, None], -np.inf, x).max(axis=1)
        elif self.name == "char_gru":
            hidden = np.zeros((len(tokens), self.config["hidden_dim"]), dtype=np.float32)
            inputs = x @ w["gru.weight_ih_l0"].T + w["gru.bias_ih_l0"]
            for t in range(tokens.shape[1]):
                ir, iz, inn = np.split(inputs[:, t], 3, axis=1)
                hr, hz, hn = np.split(hidden @ w["gru.weight_hh_l0"].T + w["gru.bias_hh_l0"], 3, axis=1)
                reset, update = _sigmoid(ir + hr), _sigmoid(iz + hz)
                candidate = np.tanh(inn + reset * hn)
                next_hidden = (1 - update) * candidate + update * hidden
                hidden = np.where((t < lengths)[:, None], next_hidden, hidden)
            x = hidden
        else:
            x = x + _positions(tokens.shape[1], self.config["embedding_dim"])
            heads = self.config["heads"]
            batch, length, width = x.shape
            def norm(values, prefix):
                mean = values.mean(axis=-1, keepdims=True)
                var = ((values - mean) ** 2).mean(axis=-1, keepdims=True)
                return (values - mean) / np.sqrt(var + 1e-5) * w[prefix + ".weight"] + w[prefix + ".bias"]
            for i in range(self.config["layers"]):
                p = f"layers.{i}"
                qkv = x @ w[p + ".self_attn.in_proj_weight"].T + w[p + ".self_attn.in_proj_bias"]
                q, k, v = [a.reshape(batch, length, heads, width // heads).transpose(0, 2, 1, 3)
                           for a in np.split(qkv, 3, axis=-1)]
                logits = q @ k.transpose(0, 1, 3, 2) / np.sqrt(width // heads)
                logits = np.where(mask[:, None, None, :], -np.inf, logits)
                attention = np.exp(logits - logits.max(axis=-1, keepdims=True))
                attention /= attention.sum(axis=-1, keepdims=True)
                attended = (attention @ v).transpose(0, 2, 1, 3).reshape(batch, length, width)
                attended = attended @ w[p + ".self_attn.out_proj.weight"].T + w[p + ".self_attn.out_proj.bias"]
                x = norm(x + attended, p + ".norm1")
                ff = np.maximum(x @ w[p + ".linear1.weight"].T + w[p + ".linear1.bias"], 0)
                ff = ff @ w[p + ".linear2.weight"].T + w[p + ".linear2.bias"]
                x = norm(x + ff, p + ".norm2")
            x = np.where(mask[:, :, None], 0, x).sum(axis=1) / lengths[:, None]
        return _sigmoid((x @ w["output.weight"].T + w["output.bias"]).ravel())

    def score_batch(self, xs: Sequence[Key]) -> np.ndarray:
        if self._weights is None:
            raise ValueError("character model is not fitted")
        scores = []
        # Bound attention and convolution working memory independently of query count.
        for start in range(0, len(xs), 32):
            tokens, lengths = encode_characters(xs[start:start + 32], self.config["max_length"])
            scores.extend(self._forward(tokens[:, :int(lengths.max())], lengths))
        return np.asarray(scores, dtype=np.float64)

    def to_bytes(self, fmt: str | None = None) -> bytes:
        import torch

        fmt = fmt or self._format
        if fmt not in ("native", "compact"):
            raise ValueError("unknown character model format")
        if self._weights is None:
            raise ValueError("character model is not fitted")
        if self._blob is not None and fmt == self._format:
            return self._blob
        metadata = json.dumps(self.config, sort_keys=True, separators=(",", ":")).encode()
        header = pack_header(self.MAGIC, self.VERSION) + bytes([fmt == "compact"]) + struct.pack("<I", len(metadata)) + metadata
        stream = io.BytesIO()
        if fmt == "native":
            torch.save({k: torch.from_numpy(v.copy()) for k, v in self._weights.items()}, stream)
        else:
            arrays = {}
            for k, v in self._weights.items():
                if v.ndim >= 2:
                    scale = np.float32(max(float(np.max(np.abs(v))) / 127, np.finfo(np.float32).tiny))
                    arrays[k] = np.rint(v / scale).clip(-127, 127).astype(np.int8)
                    arrays[k + "/scale"] = scale
                else:
                    arrays[k] = v
            np.savez(stream, **arrays)
        return header + stream.getvalue()

    def size_bytes(self, fmt: str | None = None) -> int:
        return len(self.to_bytes(fmt))

    @classmethod
    def from_bytes(cls, blob: bytes) -> "_CharacterModel":
        import torch

        try:
            off = check_header(blob, cls.MAGIC, cls.VERSION)
            fmt = blob[off]
            size = struct.unpack_from("<I", blob, off + 1)[0]
            off += 5
            config = json.loads(blob[off:off + size])
            model = cls(**config)
            stream = io.BytesIO(blob[off + size:])
            if fmt == 0:
                state = torch.load(stream, map_location="cpu", weights_only=True)
                weights = {k: v.numpy().copy() for k, v in state.items()}
            elif fmt == 1:
                with np.load(stream, allow_pickle=False) as state:
                    weights = {k: (state[k].astype(np.float32) * state[k + "/scale"] if state[k].dtype == np.int8
                                   else state[k].copy()) for k in state.files if not k.endswith("/scale")}
            else:
                raise ValueError("invalid format")
            with torch.random.fork_rng():
                expected = model._network().state_dict()
            if weights.keys() != expected.keys() or any(
                weights[k].shape != tuple(v.shape) or weights[k].dtype != np.float32 or not np.isfinite(weights[k]).all()
                for k, v in expected.items()
            ):
                raise ValueError("invalid weights")
            model._weights, model._blob = weights, blob
            model._format = "compact" if fmt else "native"
            return model
        except (ValueError, KeyError, IndexError, RuntimeError, EOFError, struct.error, TypeError, zipfile.BadZipFile) as exc:
            raise ValueError("invalid character model payload") from exc

    def prune(self, fraction: float) -> "_CharacterModel":
        """Zero the smallest matrix weights globally; dense storage remains dense."""
        if self._weights is None:
            raise ValueError("character model is not fitted")
        if not 0 <= fraction <= 1:
            raise ValueError("pruning fraction must be in [0, 1]")
        arrays = [v for v in self._weights.values() if v.ndim >= 2]
        magnitudes = np.concatenate([np.abs(v).ravel() for v in arrays])
        count = int(fraction * len(magnitudes))
        selected = np.zeros(len(magnitudes), dtype=bool)
        selected[np.argsort(magnitudes, kind="stable")[:count]] = True
        off = 0
        for v in arrays:
            v.ravel()[selected[off:off + v.size]] = 0
            off += v.size
        self._blob, self._format = None, "native"
        return self


class CharacterCNN(_CharacterModel):
    name = "char_cnn"
    MAGIC = b"LBCN"

    def __init__(self, embedding_dim=16, channels=(32,), **kwargs):
        if embedding_dim < 1 or not channels or any(x < 1 for x in channels):
            raise ValueError("invalid CNN architecture")
        super().__init__(embedding_dim=embedding_dim, channels=list(channels), **kwargs)


class CharacterGRU(_CharacterModel):
    name = "char_gru"
    MAGIC = b"LBGR"

    def __init__(self, embedding_dim=32, hidden_dim=16, **kwargs):
        if embedding_dim < 1 or hidden_dim < 1:
            raise ValueError("invalid GRU architecture")
        super().__init__(embedding_dim=embedding_dim, hidden_dim=hidden_dim, **kwargs)


class TinyTransformer(_CharacterModel):
    name = "tiny_transformer"
    MAGIC = b"LBTR"

    def __init__(self, embedding_dim=32, heads=2, layers=1, feedforward_dim=64, **kwargs):
        if embedding_dim < 2 or heads < 1 or embedding_dim % heads or embedding_dim % 2 or layers < 1 or feedforward_dim < 1:
            raise ValueError("invalid Transformer architecture")
        super().__init__(embedding_dim=embedding_dim, heads=heads, layers=layers, feedforward_dim=feedforward_dim, **kwargs)
