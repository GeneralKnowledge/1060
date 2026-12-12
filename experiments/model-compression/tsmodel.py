"""TinyStories (GPT-Neo) in plain numpy: loading, tokenizer, forward pass.

No torch needed. Weights load from model.safetensors, or from pytorch_model.bin
through a small torch-free unpickler. Every linear layer is an object with
.apply(x), so a packed or factorised matrix runs without being expanded.

GPT-Neo details that matter (HF modeling_gpt_neo):
- attention scores are NOT scaled by 1/sqrt(head_dim);
- layers alternate global / local attention (local: only the last window_size
  positions, i - j < window_size);
- q/k/v have no bias, out_proj has a bias; MLP is c_fc -> gelu_new -> c_proj;
- lm_head is tied to wte.
"""
from __future__ import annotations

import io
import json
import math
import os
import pickle
import zipfile

import numpy as np


# ---------------------------------------------------------------- loading

def _load_torch_bin(path: str) -> dict[str, np.ndarray]:
    """Read a torch zip checkpoint without torch (fp32/fp16/bf16 tensors)."""
    zf = zipfile.ZipFile(path)
    names = zf.namelist()
    pkl = next(n for n in names if n.endswith("data.pkl"))
    prefix = pkl[: -len("data.pkl")]
    dtypes = {"FloatStorage": np.float32, "HalfStorage": np.float16,
              "BFloat16Storage": "bf16", "DoubleStorage": np.float64,
              "LongStorage": np.int64, "IntStorage": np.int32,
              "BoolStorage": np.bool_, "ByteStorage": np.uint8}
    storages: dict[str, np.ndarray] = {}

    def storage(kind: str, key: str) -> np.ndarray:
        if key not in storages:
            raw = zf.read(f"{prefix}data/{key}")
            dt = dtypes[kind]
            if dt == "bf16":
                u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                storages[key] = u.view(np.float32)
            else:
                storages[key] = np.frombuffer(raw, dtype=dt)
        return storages[key]

    class _StorageType:
        def __init__(self, name):
            self.name = name

    def rebuild(stor, offset, size, stride, *_args):
        size, stride = tuple(size), tuple(stride)
        if not size:
            return stor[offset:offset + 1].reshape(())
        item = stor.itemsize
        return np.lib.stride_tricks.as_strided(
            stor[offset:], shape=size, strides=tuple(s * item for s in stride)).copy()

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return rebuild
            if module == "torch" and name.endswith("Storage"):
                return _StorageType(name)
            if module == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            if module == "torch._utils" and name == "_rebuild_parameter":
                return lambda t, *_a: t
            raise pickle.UnpicklingError(f"refusing {module}.{name}")

        def persistent_load(self, pid):
            _tag, stype, key, _loc, _numel = pid
            name = stype.name if isinstance(stype, _StorageType) else str(stype)
            return storage(name, key)

    return dict(_Unpickler(io.BytesIO(zf.read(pkl))).load())


def load_state(model_dir: str) -> dict[str, np.ndarray]:
    st = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(st):
        from safetensors.numpy import load_file
        return load_file(st)
    return _load_torch_bin(os.path.join(model_dir, "pytorch_model.bin"))


def stored_file(model_dir: str) -> str:
    for n in ("model.safetensors", "pytorch_model.bin"):
        p = os.path.join(model_dir, n)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(model_dir)


class Config:
    def __init__(self, d: dict):
        self.d = d
        self.hidden = d["hidden_size"]
        self.layers = d["num_layers"]
        self.heads = d["num_heads"]
        self.vocab = d["vocab_size"]
        self.window = d.get("window_size", 256)
        self.eps = d.get("layer_norm_epsilon", 1e-5)
        self.inner = d.get("intermediate_size") or 4 * self.hidden
        att = []
        for kinds, n in d.get("attention_types", [[["global"], self.layers]]):
            for _ in range(n):
                att += kinds
        self.attention = att[: self.layers]
        self.max_pos = d.get("max_position_embeddings", 2048)


def load_config(model_dir: str) -> Config:
    with open(os.path.join(model_dir, "config.json")) as f:
        return Config(json.load(f))


def load_tokenizer(model_dir: str):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers import decoders, pre_tokenizers
    tj = os.path.join(model_dir, "tokenizer.json")
    if os.path.exists(tj):
        return Tokenizer.from_file(tj)
    tok = Tokenizer(BPE.from_file(os.path.join(model_dir, "vocab.json"),
                                  os.path.join(model_dir, "merges.txt")))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


# ---------------------------------------------------------------- linear ops

class Dense:
    """y = x @ W.T (+ b). W stored (out, in) as in the checkpoint."""

    def __init__(self, w: np.ndarray, b: np.ndarray | None = None):
        self.w = np.ascontiguousarray(w, dtype=np.float32)
        self.wt = np.ascontiguousarray(self.w.T)
        self.b = None if b is None else b.astype(np.float32)

    def apply(self, x: np.ndarray) -> np.ndarray:
        y = x @ self.wt
        return y if self.b is None else y + self.b

    def rows(self, idx: np.ndarray) -> np.ndarray:
        return self.w[idx]

    def nbytes(self) -> int:
        return self.w.nbytes


def gelu_new(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def layer_norm(x, g, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


LINEARS = ("attn.attention.q_proj", "attn.attention.k_proj", "attn.attention.v_proj",
           "attn.attention.out_proj", "mlp.c_fc", "mlp.c_proj")


def matrix_names(cfg: Config) -> list[str]:
    """Every 2-D weight that a format may replace, with its part label."""
    out = ["transformer.wte.weight", "transformer.wpe.weight"]
    for i in range(cfg.layers):
        out += [f"transformer.h.{i}.{n}.weight" for n in LINEARS]
    return out


def part_of(name: str) -> str:
    if name.endswith("attn.attention.bias") or name.endswith("masked_bias"):
        return "buffer"  # causal/local mask and its fill value: derivable from the config
    if ".wte." in name or name.startswith("lm_head"):
        return "embed"
    if ".wpe." in name:
        return "pos"
    if name.endswith(".weight") and any(k in name for k in LINEARS) and "ln_" not in name:
        return "attn" if ".attn." in name else "mlp"
    return "small"  # layer norms and biases


class GPTNeo:
    """ops: name -> object with .apply(x) (and .rows(idx) for wte/wpe)."""

    def __init__(self, cfg: Config, state: dict[str, np.ndarray], ops: dict | None = None):
        self.cfg = cfg
        self.s = {k: v.astype(np.float32) for k, v in state.items() if v.ndim == 1}
        ops = ops or {}
        self.ops = {}
        for n in matrix_names(cfg):
            if n in ops:
                self.ops[n] = ops[n]
            else:
                bias = n[: -len("weight")] + "bias"
                self.ops[n] = Dense(state[n], state.get(bias))
        # biases for replaced ops are applied here, so a format only stores the matrix
        self.bias = {n: self.s.get(n[: -len("weight")] + "bias") for n in matrix_names(cfg)}

    def _lin(self, name, x):
        op = self.ops[name]
        y = op.apply(x)
        if getattr(op, "b", None) is None and self.bias.get(name) is not None:
            y = y + self.bias[name]
        return y

    def forward(self, ids: np.ndarray, cache: list | None = None, pos0: int = 0) -> np.ndarray:
        """ids: (T,) -> logits (T, vocab). cache: list per layer of (K, V) to extend."""
        c = self.cfg
        T = len(ids)
        pos = np.arange(pos0, pos0 + T)
        x = self.ops["transformer.wte.weight"].rows(ids) + self.ops["transformer.wpe.weight"].rows(pos)
        hd = c.hidden // c.heads
        for i in range(c.layers):
            p = f"transformer.h.{i}."
            h = layer_norm(x, self.s[p + "ln_1.weight"], self.s[p + "ln_1.bias"], c.eps)
            q = self._lin(p + "attn.attention.q_proj.weight", h).reshape(T, c.heads, hd).transpose(1, 0, 2)
            k = self._lin(p + "attn.attention.k_proj.weight", h).reshape(T, c.heads, hd).transpose(1, 0, 2)
            v = self._lin(p + "attn.attention.v_proj.weight", h).reshape(T, c.heads, hd).transpose(1, 0, 2)
            if cache is not None:
                if cache[i] is not None:
                    k = np.concatenate([cache[i][0], k], axis=1)
                    v = np.concatenate([cache[i][1], v], axis=1)
                cache[i] = (k, v)
            S = k.shape[1]
            qi = np.arange(S - T, S)[:, None]
            kj = np.arange(S)[None, :]
            allow = kj <= qi
            if c.attention[i] == "local":
                allow &= (qi - kj) < c.window
            a = q @ k.transpose(0, 2, 1)  # GPT-Neo: no 1/sqrt(d) scaling
            a = np.where(allow[None], a, np.float32(np.finfo(np.float32).min))
            a = a - a.max(-1, keepdims=True)
            a = np.exp(a)
            a /= a.sum(-1, keepdims=True)
            o = (a @ v).transpose(1, 0, 2).reshape(T, c.hidden)
            x = x + self._lin(p + "attn.attention.out_proj.weight", o)
            h = layer_norm(x, self.s[p + "ln_2.weight"], self.s[p + "ln_2.bias"], c.eps)
            h = gelu_new(self._lin(p + "mlp.c_fc.weight", h))
            x = x + self._lin(p + "mlp.c_proj.weight", h)
        x = layer_norm(x, self.s["transformer.ln_f.weight"], self.s["transformer.ln_f.bias"], c.eps)
        return self.ops["transformer.wte.weight"].apply(x)  # tied lm_head

    def generate(self, ids: list[int], n: int, eos: int | None = None) -> list[int]:
        cache = [None] * self.cfg.layers
        logits = self.forward(np.array(ids), cache, 0)
        out = []
        pos = len(ids)
        for _ in range(n):
            t = int(np.argmax(logits[-1]))
            out.append(t)
            if eos is not None and t == eos:
                break
            logits = self.forward(np.array([t]), cache, pos)
            pos += 1
        return out


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    m = z.max(-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))
