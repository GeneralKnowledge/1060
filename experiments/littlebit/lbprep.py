#!/usr/bin/env python3
"""LittleBit single-layer expedition: everything that runs on the CPU.

Subcommands
  list     PTQ1_0 tensors in a GGUF, their shapes, and the whole model's size
           if every PTQ1_0 tensor became LittleBit at 0.3 / 0.55 / 0.7 BPW.
  prepare  Take one PTQ1_0 tensor, build LittleBit factors at each BPW, measure
           the representation error against the ternary weights, and write
           .lbf factor files for littlebit_bench.
  report   Merge the JSON lines from prepare, littlebit_bench and
           ptq1_0_bench into one Markdown table.

Needs numpy only. Nothing here touches the GPU.

The LittleBit maths follows Lee et al., "LittleBit: Ultra Low-Bit
Quantization via Latent Factorization" (NeurIPS 2025, arXiv 2506.13771) and
LittleBit-2 (arXiv 2603.00042). It is written from the papers and checked
against the behaviour of SamsungLabs/LittleBit (CC BY-NC 4.0); no code is
copied from it.

    W ~= diag(u1) sign(U) diag(l) sign(V) diag(v2)      l = v1 * u2
    y  = u1 * (sign(U) @ (l * (sign(V) @ (v2 * x))))

Bit accounting matches the paper: one bit per factor entry and 16 bits per
scale entry, so a layer with in=a, out=b and rank s costs
s*(a+b+16) + 16*(a+b) bits (twice the first term with a residual pair).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time

import numpy as np

# ---------------------------------------------------------------- GGUF ----

PTQ1_0_WIRE_ID = 143  # public GGUF id (PrismML; buun-llama-cpp docs/bonsai.md)
PTQ1_0_BLOCK = 128
PTQ1_0_BYTES = 28  # qs[24], qh[2], fp16 d

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Gguf:
    """Just enough of GGUF v2/v3 to find tensors and their bytes."""

    def __init__(self, path: str):
        self.path = path
        self.kv: dict[str, object] = {}
        self.tensors: list[dict] = []
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"{path} is not a GGUF file")
            (version,) = struct.unpack("<I", f.read(4))
            if version not in (2, 3):
                raise ValueError(f"GGUF version {version} not supported")
            n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
            for _ in range(n_kv):
                key = self._str(f)
                (vtype,) = struct.unpack("<I", f.read(4))
                self.kv[key] = self._value(f, vtype)
            self.kv_end = f.tell()  # header + KV bytes, copied verbatim by ternary_repack.py
            for _ in range(n_tensors):
                name = self._str(f)
                (n_dims,) = struct.unpack("<I", f.read(4))
                dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
                ttype, offset = struct.unpack("<IQ", f.read(12))
                self.tensors.append({"name": name, "dims": list(dims),
                                     "type": ttype, "offset": offset})
            align = int(self.kv.get("general.alignment", 32))
            pos = f.tell()
            self.data_start = (pos + align - 1) // align * align
        file_size = os.path.getsize(path)
        # Byte size of each tensor from the gap to the next one, so tensors of
        # types this script doesn't know still count towards the model size.
        order = sorted(range(len(self.tensors)), key=lambda i: self.tensors[i]["offset"])
        for n, i in enumerate(order):
            end = (self.tensors[order[n + 1]]["offset"] if n + 1 < len(order)
                   else file_size - self.data_start)
            self.tensors[i]["nbytes_padded"] = end - self.tensors[i]["offset"]

    @staticmethod
    def _str(f) -> str:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", errors="replace")

    def _value(self, f, vtype):
        if vtype in _SCALAR:
            fmt = _SCALAR[vtype]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        if vtype == 8:
            return self._str(f)
        if vtype == 9:
            etype, n = struct.unpack("<IQ", f.read(12))
            if etype in _SCALAR:  # skip big arrays (token lists) cheaply
                size = struct.calcsize(_SCALAR[etype])
                if n > 64:
                    f.seek(size * n, 1)
                    return f"<array of {n}>"
                return [self._value(f, etype) for _ in range(n)]
            values = [self._value(f, etype) for _ in range(n)]  # strings: must read to skip
            return values if n <= 64 else f"<array of {n}>"
        raise ValueError(f"unknown GGUF value type {vtype}")

    def tensor(self, name: str) -> dict:
        for t in self.tensors:
            if t["name"] == name:
                return t
        raise KeyError(f"tensor {name} not in {self.path}")

    def raw(self, t: dict, nbytes: int) -> np.ndarray:
        return np.memmap(self.path, dtype=np.uint8, mode="r",
                         offset=self.data_start + t["offset"], shape=(nbytes,))


def ptq1_0_shape(t: dict) -> tuple[int, int]:
    """(out, in): ggml's ne[0] is the contiguous row length."""
    if len(t["dims"]) != 2:
        raise ValueError(f"{t['name']} is not 2-D")
    k, n = t["dims"]
    return int(n), int(k)


# ---------------------------------------------------------- PTQ1_0 codec ----
# Port of buun-llama-cpp ggml/src/ggml-quants.c {quantize,dequantize}_row_ptq1_0.
# Within a block of 128: values 0..79 come from qs[0:16] (5 trits each, value
# index n*16+m from byte m, trit n), 80..119 from qs[16:24] (n*8+m), and
# 120..127 from qh[0:2] (4 trits each, n*2+h).

_POW3 = np.array([1, 3, 9, 27, 81, 243], dtype=np.uint16)


def _trits(q: np.ndarray, n: int) -> np.ndarray:
    v = (q.astype(np.uint16) * _POW3[n]) & 0xFF
    return ((v * 3) >> 8).astype(np.int8) - 1


def ptq1_0_decode(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """blocks: (..., 28) uint8 -> (trits (..., 128) int8, d (...,) float32)."""
    qs, qh = blocks[..., 0:24], blocks[..., 24:26]
    d = blocks[..., 26:28].copy().view(np.float16)[..., 0].astype(np.float32)
    parts = []
    for lo, c in ((0, 16), (16, 8)):
        for n in range(5):
            parts.append(_trits(qs[..., lo:lo + c], n))
    for n in range(4):
        parts.append(_trits(qh, n))
    return np.concatenate(parts, axis=-1), d


def ptq1_0_dequantize(raw: np.ndarray, out: int, inp: int) -> np.ndarray:
    blocks = np.asarray(raw).reshape(out, inp // PTQ1_0_BLOCK, PTQ1_0_BYTES)
    trits, d = ptq1_0_decode(blocks)
    return (trits.astype(np.float32) * d[..., None]).reshape(out, inp)


def ptq1_0_encode(w: np.ndarray) -> np.ndarray:
    """(out, in) float -> (out, in/128, 28) uint8, like quantize_row_ptq1_0_ref."""
    out, inp = w.shape
    x = w.reshape(out, inp // PTQ1_0_BLOCK, PTQ1_0_BLOCK).astype(np.float32)
    d = np.abs(x).max(axis=-1)
    idv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0).astype(np.float32)
    xi = (np.floor(np.abs(x * idv[..., None]) + 0.5) * np.sign(x)).astype(np.int32)
    return ptq1_0_pack(xi, d.astype(np.float16))


def ptq1_0_pack(codes: np.ndarray, d16: np.ndarray) -> np.ndarray:
    """codes (..., 128) in -1..1, d16 (...,) float16 -> (..., 28) uint8 PTQ1_0 blocks."""
    xi = codes.astype(np.int32) + 1
    res = np.zeros(xi.shape[:-1] + (PTQ1_0_BYTES,), dtype=np.uint8)

    def pack(vals):  # vals: (..., k, c) -> (..., c) base-3 bytes, ceil-scaled
        q = np.zeros(vals.shape[:-2] + vals.shape[-1:], dtype=np.uint16)
        for n in range(vals.shape[-2]):
            q = q * 3 + vals[..., n, :]
        if vals.shape[-2] == 4:
            q = q * 3
        return ((q * 256 + 242) // 243).astype(np.uint8)

    res[..., 0:16] = pack(xi[..., 0:80].reshape(*xi.shape[:-1], 5, 16))
    res[..., 16:24] = pack(xi[..., 80:120].reshape(*xi.shape[:-1], 5, 8))
    res[..., 24:26] = pack(xi[..., 120:128].reshape(*xi.shape[:-1], 4, 2))
    res[..., 26:28] = np.ascontiguousarray(d16.astype(np.float16))[..., None].view(np.uint8)
    return res


# ------------------------------------------------------------ Q2_0 codec ----
# Ternary-Bonsai 4B/9B: 64 weights in 18 bytes, fp16 d first, then 2 bits per
# weight (element j: byte j/4, bits 2*(j%4)); value = (q - 1) * d, q in 0..3
# (Bonsai only uses 0..2). Matches experiments/llmasm/bonsai/ref_qwen35.py.

Q2_0_WIRE_ID = 42
TERNARY_TYPES = {PTQ1_0_WIRE_ID: ("PTQ1_0", PTQ1_0_BLOCK, PTQ1_0_BYTES), Q2_0_WIRE_ID: ("Q2_0", 64, 18)}


def q2_0_decode(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """blocks: (..., 18) uint8 -> (codes (..., 64) int8 in -1..2, d (...,) float32)."""
    d = blocks[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float32)
    qs = blocks[..., 2:18]
    q = np.stack([(qs >> (2 * k)) & 3 for k in range(4)], axis=-1)
    return q.reshape(*qs.shape[:-1], 64).astype(np.int8) - 1, d


def ternary_decode(raw: np.ndarray, ttype: int, out: int, inp: int) -> tuple[np.ndarray, np.ndarray]:
    """-> codes (out, in/B, B) int8, d (out, in/B) float32."""
    _, bs, nb = TERNARY_TYPES[ttype]
    blocks = np.asarray(raw).reshape(out, inp // bs, nb)
    return ptq1_0_decode(blocks) if ttype == PTQ1_0_WIRE_ID else q2_0_decode(blocks)


def tensor_bytes(ttype: int, out: int, inp: int) -> int:
    _, bs, nb = TERNARY_TYPES[ttype]
    return out * inp // bs * nb


# ------------------------------------------------------ lossless bounds ----
# How small could the same ternary weights get with no change at all? Order-0
# and order-1 (previous weight in the row) empirical entropies give the size an
# ideal entropy coder would reach. With LittleBit factors as side information,
# H(code | binned W_hat/d) says how many bits the exact residual still needs:
# lossless LittleBit = factor bits + that residual + the block scales.


def entropy_bits(sym: np.ndarray, ctx: np.ndarray | None = None, nctx: int = 1, nsym: int = 4) -> float:
    """Empirical (conditional) entropy in bits per symbol; sym in 0..nsym-1, ctx in 0..nctx-1."""
    sym = sym.reshape(-1).astype(np.int32)  # int32: half the RAM of int64 on 89M-weight layers
    key = sym if ctx is None else ctx.reshape(-1).astype(np.int32) * nsym + sym
    cnt = np.bincount(key, minlength=nctx * nsym).reshape(nctx, nsym).astype(np.float64)
    tot = cnt.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(cnt > 0, cnt * np.log2(cnt / tot), 0.0))
    return float(h / sym.size)


def code_stats(codes: np.ndarray) -> dict:
    """codes: (out, nblocks, B) int8 in -1..2."""
    c = (codes.reshape(codes.shape[0], -1) + 1).astype(np.uint8)
    hist = np.bincount(c.reshape(-1), minlength=4) / c.size
    prev = np.concatenate([np.full((c.shape[0], 1), 1, np.uint8), c[:, :-1]], axis=1)
    return {"p_minus": float(hist[0]), "p_zero": float(hist[1]), "p_plus": float(hist[2]),
            "p_two": float(hist[3]), "h0_bits": entropy_bits(c),
            "h1_bits": entropy_bits(c, prev, 4)}


def residual_bits(codes: np.ndarray, d: np.ndarray, approx: np.ndarray, bins: int = 16) -> dict:
    """Bits per weight to code the exact ternary codes given W_hat (same shape as the matrix)."""
    out = codes.shape[0]
    bs = codes.shape[-1]
    a = approx.reshape(out, -1, bs) / np.where(d > 0, d, 1)[..., None]
    b = np.clip(np.floor((a + 2.0) * (bins / 4.0)), 0, bins - 1).astype(np.uint8)
    exact = np.clip(np.rint(a), -1, 1).astype(np.int8)
    del a
    return {"res_bits": entropy_bits((codes + 1).astype(np.uint8), b, bins), "codes_exact": float(np.mean(exact == codes))}


# ------------------------------------------------------------ LittleBit ----

def littlebit_rank(inp: int, out: int, bpw: float, residual: bool) -> int:
    a, b = inp, out
    if residual:
        s = (a * b * bpw - 32 * (a + b)) / (2 * (a + b + 16))
    else:
        s = (a * b * bpw - 16 * (a + b)) / (a + b + 16)
    s = (int(s) // 8) * 8
    return max(8, min(s, min(a, b)))


def littlebit_bits(inp: int, out: int, s: int, residual: bool) -> int:
    pairs = 2 if residual else 1
    return pairs * s * (inp + out + 16) + pairs * 16 * (inp + out)


def randomized_svd(a: np.ndarray, q: int, niter: int, rng) -> tuple:
    """Halko-Martinsson-Tropp, the same scheme as torch.svd_lowrank."""
    m, n = a.shape
    omega = rng.standard_normal((n, q), dtype=np.float32)
    y = a @ omega
    qm, _ = np.linalg.qr(y)
    for _ in range(niter):
        z, _ = np.linalg.qr(a.T @ qm)
        qm, _ = np.linalg.qr(a @ z)
    bm = qm.T @ a
    ub, s, vt = np.linalg.svd(bm, full_matrices=False)
    return (qm @ ub).astype(np.float32), s.astype(np.float32), vt.astype(np.float32)


def rank_one_abs(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leading singular pair of |x| (non-negative by Perron-Frobenius)."""
    ax = np.abs(x)
    v = np.ones(ax.shape[1], dtype=np.float64) / math.sqrt(ax.shape[1])
    for _ in range(100):
        u = ax @ v
        u /= np.linalg.norm(u) + 1e-30
        v_new = ax.T @ u
        sigma = np.linalg.norm(v_new)
        v_new /= sigma + 1e-30
        if np.linalg.norm(v_new - v) < 1e-9:
            v = v_new
            break
        v = v_new
    u = ax @ v
    sigma = np.linalg.norm(u)
    u /= sigma + 1e-30
    r = math.sqrt(sigma)
    return (u * r).astype(np.float32), (v * r).astype(np.float32)


def itq_rotation(x: np.ndarray, n_iter: int, rng) -> np.ndarray:
    """LittleBit-2 joint ITQ: R minimising ||sign(XR) - XR||_F."""
    dim = x.shape[1]
    r, _ = np.linalg.qr(rng.standard_normal((dim, dim)).astype(np.float32))
    for _ in range(n_iter):
        b = np.sign(x @ r)
        b[b == 0] = 1
        uu, _, vt = np.linalg.svd(b.T @ x, full_matrices=False)
        r = (vt.T @ uu.T).astype(np.float32)
    return r


class Factors:
    """One LittleBit pair: W ~= diag(u1) B_U diag(l) B_V diag(v2)."""

    def __init__(self, U, V, u1, l, v2):
        self.U, self.V = U, V          # latent (out,s), (s,in); signs used
        self.u1, self.l, self.v2 = u1, l, v2

    @property
    def BU(self):
        return np.where(self.U < 0, -1.0, 1.0).astype(np.float32)

    @property
    def BV(self):
        return np.where(self.V < 0, -1.0, 1.0).astype(np.float32)

    def dense(self, rows=slice(None)) -> np.ndarray:
        left = self.u1[rows, None] * self.BU[rows] * self.l[None, :]
        return left @ (self.BV * self.v2[None, :])

    def apply(self, x: np.ndarray) -> np.ndarray:
        """x: (in, N) -> (out, N) without forming W."""
        t = self.l[:, None] * (self.BV @ (self.v2[:, None] * x))
        return self.u1[:, None] * (self.BU @ t)


def factorise(w: np.ndarray, s: int, itq_iters: int, rng, svd_iters: int = 2) -> tuple:
    u_t, sv, vt = randomized_svd(w, s, svd_iters, rng)
    root = np.sqrt(sv)
    U = u_t * root[None, :]
    V = root[:, None] * vt
    if itq_iters > 0:
        r = itq_rotation(np.concatenate([U, V.T], axis=0), itq_iters, rng)
        U, V = U @ r, r.T @ V
    u1, u2 = rank_one_abs(U)
    v1, v2 = rank_one_abs(V)
    return Factors(U.astype(np.float32), V.astype(np.float32), u1, (u2 * v1).astype(np.float32), v2), sv


def fit_weights(w: np.ndarray, pairs: list[Factors], steps: int, lr: float,
                alpha: float = 100.0, chunk: int = 2048, log=None) -> list[float]:
    """Layer-wise fit: Adam on latents and scales against ||W_hat - W||_F^2,
    gradients through sign() by LittleBit's SmoothSign surrogate."""
    params = []
    for p in pairs:
        params += [("U", p), ("V", p), ("u1", p), ("l", p), ("v2", p)]
    m = [np.zeros_like(getattr(p, n)) for n, p in params]
    v = [np.zeros_like(getattr(p, n)) for n, p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    out = w.shape[0]
    norm_w = float(np.sum(w.astype(np.float64) ** 2))
    history = []
    for step in range(1, steps + 1):
        grads = {(n, id(p)): np.zeros_like(getattr(p, n)) for n, p in params}
        cache = [(p.BU, p.BV) for p in pairs]
        loss = 0.0
        for r0 in range(0, out, chunk):
            rows = slice(r0, min(out, r0 + chunk))
            what = sum(p.u1[rows, None] * ((bu[rows] * p.l[None, :]) @ (bv * p.v2[None, :]))
                       for p, (bu, bv) in zip(pairs, cache))
            e = what - w[rows]
            loss += float(np.sum(e.astype(np.float64) ** 2))
            for p, (bu, bv) in zip(pairs, cache):
                pv = bv * p.v2[None, :]                       # (s, in)
                w0 = (bu[rows] * p.l[None, :]) @ pv           # W_hat / u1
                grads[("u1", id(p))][rows] = np.sum(e * w0, axis=1)
                eu = p.u1[rows, None] * e                     # (r, in)
                grads[("U", id(p))][rows] = (eu @ pv.T) * p.l[None, :]
                a = bu[rows].T @ eu                           # (s, in)
                grads[("V", id(p))] += p.l[:, None] * a * p.v2[None, :]
                grads[("l", id(p))] += np.sum(a * pv, axis=1)
                grads[("v2", id(p))] += np.sum(a * p.l[:, None] * bv, axis=0)
        history.append(math.sqrt(loss / norm_w))
        if history[-1] <= min(history):  # sign flips make the loss noisy: keep the best
            best = [getattr(p, n).copy() for n, p in params]
        if log and (step == 1 or step % 10 == 0 or step == steps):
            log(f"  fit step {step}/{steps}: weight rel err {history[-1]:.4f}")
        for i, (n, p) in enumerate(params):
            g = grads[(n, id(p))]
            if n in ("U", "V"):
                x = getattr(p, n)
                g = g * alpha * (1 - np.tanh(alpha * x) ** 2)
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            mh = m[i] / (1 - b1 ** step)
            vh = v[i] / (1 - b2 ** step)
            setattr(p, n, (getattr(p, n) - lr * mh / (np.sqrt(vh) + eps)).astype(np.float32))
    for (n, p), val in zip(params, best):
        setattr(p, n, val)
    return history


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm((a - b).astype(np.float64)) / np.linalg.norm(b.astype(np.float64)))


def weight_rel_err(w: np.ndarray, pairs: list[Factors], chunk: int = 2048) -> float:
    num = 0.0
    for r0 in range(0, w.shape[0], chunk):
        rows = slice(r0, min(w.shape[0], r0 + chunk))
        e = sum(p.dense(rows) for p in pairs) - w[rows]
        num += float(np.sum(e.astype(np.float64) ** 2))
    return math.sqrt(num / float(np.sum(w.astype(np.float64) ** 2)))


def pack_signs(x: np.ndarray) -> np.ndarray:
    """Rows of signs -> uint32 words, bit=1 for negative, LSB first, padded +1."""
    rows, cols = x.shape
    words = (cols + 31) // 32
    bits = np.zeros((rows, words * 32), dtype=np.uint8)
    bits[:, :cols] = (x < 0)
    return np.packbits(bits.reshape(rows, words, 4, 8)[..., ::-1], axis=-1) \
        .reshape(rows, words, 4).view("<u4").reshape(rows, words)


def write_lbf(path: str, inp: int, out: int, pairs: list[Factors]) -> None:
    s = pairs[0].U.shape[1]
    with open(path, "wb") as f:
        f.write(b"LBF1")
        f.write(struct.pack("<IIII", out, inp, s, len(pairs)))
        for p in pairs:
            f.write(pack_signs(p.U).astype("<u4").tobytes())
            f.write(pack_signs(p.V).astype("<u4").tobytes())
            f.write(p.u1.astype("<f4").tobytes())
            f.write(p.l.astype("<f4").tobytes())
            f.write(p.v2.astype("<f4").tobytes())


# ----------------------------------------------------------- commands ----

def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def cmd_list(args) -> None:
    g = Gguf(args.model)
    ptq = [t for t in g.tensors if t["type"] in ternary_ids(args)]
    total = sum(t["nbytes_padded"] for t in g.tensors)
    ptq_bytes = sum(t["nbytes_padded"] for t in ptq)
    print(f"{args.model}: {len(g.tensors)} tensors, {total/1e9:.2f} GB; "
          f"{len(ptq)} ternary (PTQ1_0/Q2_0) tensors, {ptq_bytes/1e9:.2f} GB")
    shapes: dict[tuple, list[str]] = {}
    for t in ptq:
        shapes.setdefault(ptq1_0_shape(t), []).append(t["name"])
    for (o, i), names in sorted(shapes.items(), key=lambda kv: -kv[0][0] * kv[0][1]):
        print(f"  out={o:6d} in={i:6d}  x{len(names):3d}  e.g. {names[len(names)//2]}")
    for bpw in args.bpw:
        for residual in (False, True):
            lb = 0
            for t in ptq:
                o, i = ptq1_0_shape(t)
                s = littlebit_rank(i, o, bpw, residual)
                lb += littlebit_bits(i, o, s, residual) / 8
            print(f"  LittleBit {bpw:.2f} BPW{' +residual' if residual else ''}: "
                  f"ternary tensors {ptq_bytes/1e9:.2f} -> {lb/1e9:.2f} GB, "
                  f"model {total/1e9:.2f} -> {(total - ptq_bytes + lb)/1e9:.2f} GB")


def ternary_ids(args) -> tuple:
    return (args.ptq_type_id, Q2_0_WIRE_ID)


def pick_tensor(g: Gguf, args) -> dict:
    if args.tensor:
        return g.tensor(args.tensor)
    ptq = [t for t in g.tensors if t["type"] in ternary_ids(args)]
    if not ptq:
        raise SystemExit("no PTQ1_0 / Q2_0 tensors; pass --ptq-type-id if your fork uses another id")
    biggest = max(ptq1_0_shape(t)[0] * ptq1_0_shape(t)[1] for t in ptq)
    big = [t for t in ptq if ptq1_0_shape(t)[0] * ptq1_0_shape(t)[1] == biggest]
    return big[len(big) // 2]  # a middle layer's largest matrix


def cmd_prepare(args) -> None:
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    if args.synthetic:
        out, inp = args.synthetic
        name = f"synthetic-{out}x{inp}"
        w_src = rng.standard_normal((out, inp), dtype=np.float32)
        raw = ptq1_0_encode(np.where(np.abs(w_src) < 0.7, 0, np.sign(w_src)) *
                            rng.uniform(0.01, 0.03, (out, 1)).astype(np.float32))
        raw = raw.reshape(-1)
        ttype = PTQ1_0_WIRE_ID
    else:
        g = Gguf(args.model)
        t = pick_tensor(g, args)
        ttype = PTQ1_0_WIRE_ID if t["type"] == args.ptq_type_id else t["type"]
        if ttype not in TERNARY_TYPES:
            raise SystemExit(f"{t['name']} has GGUF type {t['type']}, not PTQ1_0 ({args.ptq_type_id}) or Q2_0 (42)")
        out, inp = ptq1_0_shape(t)
        name = t["name"]
        raw = g.raw(t, tensor_bytes(ttype, out, inp))
    tname, bsize, _ = TERNARY_TYPES[ttype]
    log(f"tensor {name} ({tname}): out={out} in={inp}")
    t0 = time.time()
    codes, dsc = ternary_decode(raw, ttype, out, inp)
    w = (codes.astype(np.float32) * dsc[..., None]).reshape(out, inp)
    stats = code_stats(codes)
    scale_bpw = 16.0 / bsize
    log(f"decoded in {time.time()-t0:.1f}s; codes -1/0/+1/+2 = {stats['p_minus']:.3f}/{stats['p_zero']:.3f}/"
        f"{stats['p_plus']:.3f}/{stats['p_two']:.3f}; entropy {stats['h0_bits']:.3f} bits (order 0), "
        f"{stats['h1_bits']:.3f} (order 1) + {scale_bpw:.3f} scale bits per weight")
    ptq_bytes = tensor_bytes(ttype, out, inp)
    x = rng.standard_normal((inp, args.n_act), dtype=np.float32)
    y_ref = w @ x
    results = [{
        "tool": "prepare", "tensor": name, "out": out, "in": inp,
        "variant": tname, "bpw": ptq_bytes * 8 / (out * inp),
        "weight_bytes": ptq_bytes, "weight_rel_err": 0.0, "out_rel_err": 0.0,
        "lossless_bpw": min(stats["h0_bits"], stats["h1_bits"]) + scale_bpw, **stats,
        "note": "the model's own ternary weights: no representation error; lossless_bpw = entropy-coded size",
    }]
    variants = []
    for bpw in args.bpw:
        for residual in ([False, True] if args.residual == "both" else [args.residual == "yes"]):
            for itq in ([0, args.itq_iters] if args.itq == "both" else
                        [args.itq_iters if args.itq == "yes" else 0]):
                variants.append((bpw, residual, itq))
    for bpw, residual, itq in variants:
        s = littlebit_rank(inp, out, bpw, residual)
        bits = littlebit_bits(inp, out, s, residual)
        label = f"LittleBit{'-2' if itq else ''}{' +res' if residual else ''}"
        log(f"{label} {bpw} BPW: rank {s}")
        t0 = time.time()
        p, sv = factorise(w, s, itq, rng)
        pairs = [p]
        if residual:
            r = w - p.dense()
            p2, _ = factorise(r, s, itq, rng)
            pairs.append(p2)
            del r
        # Rank-s truncated SVD without binarisation: how much is rank, how much is sign.
        svd_err = math.sqrt(max(0.0, 1 - float(np.sum(sv.astype(np.float64) ** 2)) /
                                float(np.sum(w.astype(np.float64) ** 2))))
        init_t = time.time() - t0
        row = {"tool": "prepare", "tensor": name, "out": out, "in": inp,
               "variant": label, "bpw_target": bpw, "bpw": bits / (out * inp),
               "rank": s, "weight_bytes": bits // 8, "init_seconds": round(init_t, 1),
               "svd_rank_s_rel_err": svd_err,
               "weight_rel_err": weight_rel_err(w, pairs),
               "out_rel_err": rel_err(sum(q.apply(x) for q in pairs), y_ref), "fit_steps": 0}
        approx = sum(q.dense() for q in pairs)
        rb = residual_bits(codes, dsc, approx)
        del approx
        row.update(rb, lossless_bpw=row["bpw"] + rb["res_bits"] + scale_bpw)
        results.append(row)
        log(f"  lossless with these factors as side information: {row['lossless_bpw']:.3f} bpw "
            f"(exact residual {rb['res_bits']:.3f}; rounding W_hat alone gets {rb['codes_exact']:.3f} of codes right)")
        log(f"  init {init_t:.0f}s: weight err {row['weight_rel_err']:.4f} "
            f"(rank-{s} SVD alone {svd_err:.4f}), output err {row['out_rel_err']:.4f}")
        if args.fit_steps:
            t0 = time.time()
            fit_weights(w, pairs, args.fit_steps, args.lr, log=log)
            fitted = dict(row, fit_steps=args.fit_steps, fit_seconds=round(time.time() - t0, 1),
                          weight_rel_err=weight_rel_err(w, pairs),
                          out_rel_err=rel_err(sum(q.apply(x) for q in pairs), y_ref))
            results.append(fitted)
            log(f"  after fit: weight err {fitted['weight_rel_err']:.4f}, "
                f"output err {fitted['out_rel_err']:.4f}")
        fname = f"lb-{bpw:.2f}{'-itq' if itq else ''}{'-res' if residual else ''}.lbf"
        write_lbf(os.path.join(args.out, fname), inp, out, pairs)
        results[-1]["file"] = fname  # the factors on disk are the last (fitted, if any) ones
    with open(os.path.join(args.out, "prepare.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
            print(json.dumps(r))


def cmd_entropy(args) -> None:
    """Model-wide lossless bound: entropy of the ternary codes in every --every'th layer."""
    g = Gguf(args.model)
    tot_bytes = tot_w = 0
    h0_bits = h1_bits = 0.0
    hist = np.zeros(4)
    for t in g.tensors:
        if t["type"] not in ternary_ids(args):
            continue
        m = [p for p in t["name"].split(".") if p.isdigit()]
        if m and int(m[0]) % args.every:
            continue
        ttype = PTQ1_0_WIRE_ID if t["type"] == args.ptq_type_id else t["type"]
        out, inp = ptq1_0_shape(t)
        nbytes = tensor_bytes(ttype, out, inp)
        st, n = None, out * inp
        rows = max(1, (1 << 24) // inp)  # decode in slices: bounded RAM
        sums = np.zeros(3)
        for r0 in range(0, out, rows):
            r1 = min(out, r0 + rows)
            per_row = nbytes // out
            raw = np.memmap(g.path, dtype=np.uint8, mode="r", offset=g.data_start + t["offset"] + r0 * per_row,
                            shape=((r1 - r0) * per_row,))
            codes, _ = ternary_decode(raw, ttype, r1 - r0, inp)
            st = code_stats(codes)
            k = (r1 - r0) * inp
            sums += np.array([st["h0_bits"], st["h1_bits"], 0]) * k
            hist += np.array([st["p_minus"], st["p_zero"], st["p_plus"], st["p_two"]]) * k
        bs = TERNARY_TYPES[ttype][1]
        tot_bytes += nbytes
        tot_w += n
        h0_bits += sums[0] + 16.0 / bs * n
        h1_bits += sums[1] + 16.0 / bs * n
        print(json.dumps({"tool": "entropy", "tensor": t["name"], "out": out, "in": inp,
                          "bpw": nbytes * 8 / n, "h0_bpw": sums[0] / n + 16.0 / bs, "h1_bpw": sums[1] / n + 16.0 / bs}))
    if not tot_w:
        raise SystemExit("no ternary tensors found")
    hist /= tot_w
    print(json.dumps({"tool": "entropy", "tensor": f"ALL (every {args.every}th layer)", "weights": tot_w,
                      "bpw": tot_bytes * 8 / tot_w, "h0_bpw": h0_bits / tot_w, "h1_bpw": h1_bits / tot_w,
                      "p_minus": hist[0], "p_zero": hist[1], "p_plus": hist[2], "p_two": hist[3]}))


def cmd_report(args) -> None:
    rows = []
    for path in args.files:
        if not os.path.exists(path):
            log(f"skipping {path}: not there")
            continue
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip().startswith("{")]
    prep = [r for r in rows if r.get("tool") == "prepare"]
    bench = [r for r in rows if r.get("tool") in ("littlebit_bench", "ptq1_0_bench", "engine_bench")]
    ent = [r for r in rows if r.get("tool") == "entropy" and r["tensor"].startswith("ALL")]
    if ent:
        e = ent[-1]
        out = [f"### Lossless bound for the whole model ({e['tensor']})\n",
               f"Stored {e['bpw']:.3f} bpw; entropy-coded {e['h0_bpw']:.3f} (order 0), {e['h1_bpw']:.3f} (order 1). "
               f"Codes -1/0/+1: {e['p_minus']:.3f}/{e['p_zero']:.3f}/{e['p_plus']:.3f}.\n"]
        rows = [r for r in rows if r.get("tool") != "entropy"]
    out = out if ent else []
    if prep:
        r0 = prep[0]
        out.append(f"### Representation error: `{r0['tensor']}` ({r0['out']} x {r0['in']})\n")
        out.append("| Variant | Target BPW | Actual BPW | Rank | Weight bytes | Fit steps | "
                   "Weight rel. error | Rank-s SVD error (no signs) | Output rel. error | "
                   "Lossless BPW (entropy bound) |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in prep:
            out.append(f"| {r['variant']} | {r.get('bpw_target', '')} | {r['bpw']:.3f} | "
                       f"{r.get('rank', '')} | {r['weight_bytes']/1e6:.2f} MB | {r.get('fit_steps', '')} | "
                       f"{r['weight_rel_err']:.4f} | {r.get('svd_rank_s_rel_err', 0):.4f} | "
                       f"{r['out_rel_err']:.4f} | {r.get('lossless_bpw', float('nan')):.3f} |")
        out.append("")
    if bench:
        out.append("### Speed and VRAM on the GPU\n")
        out.append("| Kernel | Factors / tensor | Batch | Median µs | Weights in VRAM | "
                   "Kernel rel. error vs fp64 | Device |")
        out.append("|---|---|---|---|---|---|---|")
        for r in bench:
            out.append(f"| {r['kernel']} | {r.get('source', '')} | {r['batch']} | {r['us_median']:.1f} | "
                       f"{r['weight_bytes']/1e6:.2f} MB | {r.get('rel_err', float('nan')):.2e} | "
                       f"{r.get('device', '')} |")
    text = "\n".join(out) + "\n"
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    bpw_default = [0.3, 0.55, 0.7]

    p = sub.add_parser("list")
    p.add_argument("--model", required=True)
    p.add_argument("--ptq-type-id", type=int, default=PTQ1_0_WIRE_ID)
    p.add_argument("--bpw", type=float, nargs="+", default=bpw_default)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("prepare")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--model")
    src.add_argument("--synthetic", type=int, nargs=2, metavar=("OUT", "IN"),
                     help="random ternary matrix instead of a GGUF tensor (for testing)")
    p.add_argument("--tensor", help="tensor name (default: a middle layer's largest PTQ1_0 matrix)")
    p.add_argument("--ptq-type-id", type=int, default=PTQ1_0_WIRE_ID)
    p.add_argument("--bpw", type=float, nargs="+", default=bpw_default)
    p.add_argument("--residual", choices=["no", "yes", "both"], default="no")
    p.add_argument("--itq", choices=["no", "yes", "both"], default="both",
                   help="LittleBit-2 ITQ alignment before binarising")
    p.add_argument("--itq-iters", type=int, default=50)
    p.add_argument("--fit-steps", type=int, default=0,
                   help="layer-wise Adam steps on ||W_hat - W|| (CPU, slow on big layers)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--n-act", type=int, default=64, help="random activation columns for output error")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="lb-out")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("entropy")
    p.add_argument("--model", required=True)
    p.add_argument("--ptq-type-id", type=int, default=PTQ1_0_WIRE_ID)
    p.add_argument("--every", type=int, default=8, help="sample every Nth layer")
    p.set_defaults(func=cmd_entropy)

    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    p.add_argument("--out")
    p.set_defaults(func=cmd_report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
