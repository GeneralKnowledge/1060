"""Weight representations for the compression ladder.

Two kinds, kept apart:
- lossless: analysis that reconstructs the stored fp32 bits exactly (round trips
  are checked, not assumed) and exactly-equivalent rewrites (same function in
  exact arithmetic; measured drift is fp32 rounding only);
- lossy: formats with a bit budget, each returning an op with .apply(x) and
  .rows(idx). Quantised formats run dequantised (numpy has no int kernels);
  LittleBit runs factorised: W is never built.
"""
from __future__ import annotations

import lzma
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "littlebit"))
import lbprep  # noqa: E402  (shared LittleBit factorisation + fit)

from tsmodel import Dense  # noqa: E402

try:
    import zstandard
except ImportError:  # optional: lzma is always there
    zstandard = None


# ================================================================ lossless

def ordered_int(w: np.ndarray) -> np.ndarray:
    """fp32 bits -> int64 with the same order as the floats (sign-magnitude fix)."""
    u = w.astype(np.float32).view(np.int32).astype(np.int64)
    return np.where(u < 0, -(u & 0x7FFFFFFF), u)


def from_ordered_int(o: np.ndarray) -> np.ndarray:
    u = np.where(o < 0, (-o) | 0x80000000, o).astype(np.uint32)
    return u.view(np.float32)


def shuffle_bytes(a: np.ndarray) -> bytes:
    """Byte-plane split (blosc-style): plane k holds byte k of every value."""
    b = np.ascontiguousarray(a).view(np.uint8).reshape(-1, a.itemsize)
    return np.ascontiguousarray(b.T).tobytes()


def unshuffle_bytes(raw: bytes, dtype, n: int) -> np.ndarray:
    it = np.dtype(dtype).itemsize
    b = np.frombuffer(raw, dtype=np.uint8).reshape(it, n)
    return np.ascontiguousarray(b.T).reshape(-1).view(dtype)


def compress(raw: bytes, how: str) -> bytes:
    if how == "zstd" and zstandard is not None:
        return zstandard.ZstdCompressor(level=12, threads=-1).compress(raw)
    return lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)


def decompress(raw: bytes, how: str) -> bytes:
    if how == "zstd" and zstandard is not None:
        return zstandard.ZstdDecompressor().decompress(raw)
    return lzma.decompress(raw)


def h0(sym: np.ndarray) -> float:
    """Order-0 empirical entropy, bits per symbol."""
    _, c = np.unique(sym, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def field_entropy(w: np.ndarray) -> dict:
    """Entropy of the fp32 fields: sign, exponent, mantissa top byte | exponent, rest."""
    u = w.astype(np.float32).view(np.uint32).reshape(-1)
    sign = u >> 31
    exp = (u >> 23) & 0xFF
    mtop = (u >> 15) & 0xFF
    mlow = u & 0x7FFF
    # H(mtop | exp): sum over exponents
    hm = 0.0
    for e in np.unique(exp):
        sel = exp == e
        hm += sel.mean() * h0(mtop[sel])
    return {"h_sign": h0(sign), "h_exp": h0(exp), "h_mant_top_given_exp": hm,
            "h_mant_low15_order0": h0(mlow) if u.size <= 4_000_000 else None}


def lossless_tensor(w: np.ndarray, coder: str = "zstd") -> dict:
    """Measured lossless sizes of one fp32 tensor, each verified by round trip."""
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
    n = w.size
    out = {"n": int(n), "fp32_bytes": int(n * 4)}
    f16 = w.astype(np.float16).astype(np.float32)
    out["exact_fp16"] = float(np.mean(f16 == w))
    out["exact_bf16"] = float(np.mean((w.view(np.uint32) & 0xFFFF) == 0))
    out["unique_values"] = int(np.unique(w).size)
    raw = compress(w.tobytes(), coder)
    assert np.array_equal(np.frombuffer(decompress(raw, coder), np.float32), w)
    out["coded_plain_bits"] = len(raw) * 8 / n
    sh = compress(shuffle_bytes(w), coder)
    assert np.array_equal(unshuffle_bytes(decompress(sh, coder), np.float32, n), w)
    out["coded_shuffled_bits"] = len(sh) * 8 / n
    out.update(field_entropy(w))
    return out


def duplicate_rows(w: np.ndarray) -> int:
    if w.ndim != 2:
        return 0
    v = np.ascontiguousarray(w).view(np.dtype((np.void, w.dtype.itemsize * w.shape[1])))
    return int(w.shape[0] - np.unique(v).size)


def spectrum(w: np.ndarray) -> dict:
    """Exact-factorisation check: numerical rank at fp32 tolerance, energy ranks."""
    w64 = w.astype(np.float64)
    s = np.linalg.svd(w64, compute_uv=False)
    tol = max(w.shape) * np.finfo(np.float32).eps * s[0]
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    full = min(w.shape)
    return {"shape": list(w.shape), "full_rank": full, "numerical_rank_fp32": int(np.sum(s > tol)),
            "rank_99": int(np.searchsorted(e, 0.99) + 1), "rank_999": int(np.searchsorted(e, 0.999) + 1),
            "rank_90": int(np.searchsorted(e, 0.90) + 1),
            "sigma_ratio_last_first": float(s[-1] / s[0])}


def lowrank_predictor_bits(w: np.ndarray, ranks: list[int], coder: str = "zstd", seed: int = 0) -> list[dict]:
    """Lossless with a low-rank predictor: store fp16 factors + exact fp32 residual
    (ordered-int difference, byte-shuffled, compressed). Round trip checked."""
    rng = np.random.default_rng(seed)
    w = np.ascontiguousarray(w, dtype=np.float32)
    n = w.size
    ow = ordered_int(w)
    rows = []
    base = compress(shuffle_bytes(w), coder)
    rows.append({"rank": 0, "factor_bits": 0.0, "residual_bits": len(base) * 8 / n,
                 "total_bits": len(base) * 8 / n})
    for r in ranks:
        if r >= min(w.shape):
            continue
        U, s, Vt = lbprep.randomized_svd(w, r, 2, rng)
        A = (U * np.sqrt(s)).astype(np.float16)
        B = (np.sqrt(s)[:, None] * Vt).astype(np.float16)
        pred = (A.astype(np.float32) @ B.astype(np.float32))  # decoder recomputes this exactly
        d = ow - ordered_int(pred)
        d32 = d.astype(np.int32)
        assert np.array_equal(d32.astype(np.int64), d)
        raw = compress(shuffle_bytes(d32.reshape(-1)), coder)
        back = from_ordered_int(ordered_int(pred).reshape(-1) +
                                unshuffle_bytes(decompress(raw, coder), np.int32, n).astype(np.int64))
        assert np.array_equal(back, w.reshape(-1)), "low-rank residual round trip failed"
        fb = (A.size + B.size) * 16 / n
        rows.append({"rank": r, "factor_bits": fb, "residual_bits": len(raw) * 8 / n,
                     "total_bits": fb + len(raw) * 8 / n,
                     "pred_rel_err": float(np.linalg.norm(pred - w) / np.linalg.norm(w))})
    return rows


def _pivot_cols(m: np.ndarray, k: int) -> np.ndarray:
    """k well-conditioned columns of m (k x n) by greedy pivoted Gram-Schmidt."""
    r = m.astype(np.float64).copy()
    picked = []
    for _ in range(k):
        j = int(np.argmax(np.sum(r * r, axis=0)))
        picked.append(j)
        q = r[:, j] / np.linalg.norm(r[:, j])
        r -= np.outer(q, q @ r)
    return np.array(picked)


def gauge_canonical(state: dict, cfg) -> tuple[dict, dict]:
    """Exactly-equivalent rewrite using attention's per-head symmetries.

    scores_h = x Wq_h^T Wk_h x^T is unchanged by Wq_h -> A Wq_h, Wk_h -> A^-T Wk_h,
    and out_h = a x Wv_h^T Wo_h^T by Wv_h -> B Wv_h, Wo_h -> Wo_h B^-1 (no q/k/v
    biases in GPT-Neo). Choosing A, B so that hd chosen columns of Wq_h and Wv_h
    become the identity means those hd*hd values need not be stored.
    Returns (new_state, stats)."""
    st = dict(state)
    hd = cfg.hidden // cfg.heads
    saved = 0
    conds = []
    cols_all = {}
    for i in range(cfg.layers):
        p = f"transformer.h.{i}.attn.attention."
        q = st[p + "q_proj.weight"].astype(np.float64).copy()
        k = st[p + "k_proj.weight"].astype(np.float64).copy()
        v = st[p + "v_proj.weight"].astype(np.float64).copy()
        o = st[p + "out_proj.weight"].astype(np.float64).copy()
        for h in range(cfg.heads):
            sl = slice(h * hd, (h + 1) * hd)
            cols = _pivot_cols(q[sl], hd)
            cols_all[(i, "q", h)] = cols
            blk = q[sl][:, cols]
            conds.append(float(np.linalg.cond(blk)))
            A = np.linalg.inv(blk)
            q[sl] = A @ q[sl]
            q[sl][:, cols] = np.eye(hd)  # exact identity: these are not stored
            k[sl] = np.linalg.inv(A).T @ k[sl]
            cols = _pivot_cols(v[sl], hd)
            cols_all[(i, "v", h)] = cols
            blk = v[sl][:, cols]
            conds.append(float(np.linalg.cond(blk)))
            B = np.linalg.inv(blk)
            v[sl] = B @ v[sl]
            v[sl][:, cols] = np.eye(hd)
            o[:, sl] = o[:, sl] @ np.linalg.inv(B)
            saved += 2 * hd * hd
        st[p + "q_proj.weight"] = q.astype(np.float32)
        st[p + "k_proj.weight"] = k.astype(np.float32)
        st[p + "v_proj.weight"] = v.astype(np.float32)
        st[p + "out_proj.weight"] = o.astype(np.float32)
    mlp_perm_bits = cfg.layers * sum(math.log2(j) for j in range(2, cfg.inner + 1))
    st["_gauge_cols"] = cols_all
    return st, {"params_not_stored": saved, "max_block_cond": max(conds),
                "median_block_cond": float(np.median(conds)),
                "mlp_permutation_bits_total": mlp_perm_bits}


# ================================================================ lossy

class Deq(Dense):
    """A dequantised matrix with its storage cost in bits."""

    def __init__(self, w, bits):
        super().__init__(w)
        self.bits = bits


def fmt_fp16(w):
    return Deq(w.astype(np.float16).astype(np.float32), 16 * w.size)


def fmt_bf16(w):
    u = w.astype(np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)  # round to nearest even
    return Deq(r, 16 * w.size)


def fmt_int8(w):
    d = np.abs(w).max(1, keepdims=True) / 127.0
    d = np.where(d == 0, 1, d).astype(np.float16).astype(np.float32)
    q = np.clip(np.round(w / d), -127, 127)
    return Deq(q * d, 8 * w.size + 16 * w.shape[0])


def _groups(w, g):
    out, inp = w.shape
    assert inp % g == 0, (w.shape, g)
    return w.reshape(out, inp // g, g)


def fmt_q4(w, g=32):
    """llama.cpp Q4_0 rule: d = signed max / -8, 4.5 bpw at g=32."""
    x = _groups(w, g)
    idx = np.argmax(np.abs(x), axis=-1)
    mx = np.take_along_axis(x, idx[..., None], -1)
    d = (mx / -8.0).astype(np.float16).astype(np.float32)
    inv = np.where(d == 0, 0, 1 / np.where(d == 0, 1, d))
    q = np.clip(np.round(x * inv + 8), 0, 15) - 8
    return Deq((q * d).reshape(w.shape), 4 * w.size + 16 * w.size // g)


def fmt_qasym(w, b, g=64):
    """b-bit asymmetric RTN per group of g (scale + min in fp16): b + 32/g bpw.
    Like llama.cpp Q4_1/Q5_1, without k-quant search: a plain baseline."""
    x = _groups(w, g)
    lo = x.min(-1, keepdims=True)
    hi = x.max(-1, keepdims=True)
    d = ((hi - lo) / (2 ** b - 1)).astype(np.float16).astype(np.float32)
    lo = lo.astype(np.float16).astype(np.float32)
    inv = np.where(d == 0, 0, 1 / np.where(d == 0, 1, d))
    q = np.clip(np.round((x - lo) * inv), 0, 2 ** b - 1)
    return Deq((q * d + lo).reshape(w.shape), b * w.size + 32 * w.size // g)


def ternary_codes(w, g=128):
    x = _groups(w, g)
    s = np.abs(x).mean(-1, keepdims=True)
    s = np.where(s == 0, 1, s)
    q = np.clip(np.round(x / s), -1, 1)
    num = (q * x).sum(-1, keepdims=True)
    den = (q * q).sum(-1, keepdims=True)
    d = np.where(den > 0, num / np.where(den > 0, den, 1), 0).astype(np.float16).astype(np.float32)
    return q, d


def fmt_ternary(w, g=128):
    """PTQ1_0 layout (128 trits in 26 B + fp16 scale = 28 B per 128 = 1.75 bpw),
    absmean codes, least-squares scale. Post-training: Bonsai's ternary is trained."""
    q, d = ternary_codes(w, g)
    return Deq((q * d).reshape(w.shape), w.size * 28 * 8 // 128)


class LittleBitOp:
    """y = sum over pairs of h * (U_sign @ (l * (V_sign^T @ (g * x)))); W never built."""

    def __init__(self, pairs, shape, bits, extra=None):
        self.pairs, self.shape, self.bits = pairs, shape, bits
        self.extra = extra  # optional dense residual (e.g. ternary) added on top
        self._vt = [np.ascontiguousarray((p.BV * p.v2[None, :]).T) for p in pairs]   # (in, s)
        self._ut = [np.ascontiguousarray((p.u1[:, None] * p.BU).T) for p in pairs]   # (s, out)

    def apply(self, x):
        y = None
        for p, vt, ut in zip(self.pairs, self._vt, self._ut):
            t = (x @ vt) * p.l[None, :]
            z = t @ ut
            y = z if y is None else y + z
        if self.extra is not None:
            y = y + self.extra.apply(x)
        return y

    def rows(self, idx):
        r = sum(p.dense(rows=idx) for p in self.pairs)
        if self.extra is not None:
            r = r + self.extra.rows(idx)
        return r

    def dense(self):
        return self.rows(np.arange(self.shape[0]))

    def nbytes(self):
        return self.bits // 8


def fmt_littlebit(w, bpw, residual=True, itq=20, fit_steps=30, lr=1e-3, seed=0, log=None):
    rng = np.random.default_rng(seed)
    out, inp = w.shape
    s = lbprep.littlebit_rank(inp, out, bpw, residual)
    p, _ = lbprep.factorise(w, s, itq, rng)
    pairs = [p]
    if residual:
        p2, _ = lbprep.factorise(w - p.dense(), s, itq, rng)
        pairs.append(p2)
    if fit_steps:
        lbprep.fit_weights(w, pairs, fit_steps, lr, log=log)
    return LittleBitOp(pairs, w.shape, lbprep.littlebit_bits(inp, out, s, residual))


def fmt_hybrid(w, bpw, **kw):
    """LittleBit factors + PTQ1_0-style ternary code of the remaining error."""
    lb = fmt_littlebit(w, bpw, **kw)
    tern = fmt_ternary(w - lb.dense())
    return LittleBitOp(lb.pairs, w.shape, lb.bits + tern.bits, extra=tern)


FORMATS = {
    "fp16": lambda w, **k: fmt_fp16(w),
    "bf16": lambda w, **k: fmt_bf16(w),
    "int8": lambda w, **k: fmt_int8(w),
    "q6": lambda w, **k: fmt_qasym(w, 6),
    "q5": lambda w, **k: fmt_qasym(w, 5),
    "q4_0": lambda w, **k: fmt_q4(w),
    "q3": lambda w, **k: fmt_qasym(w, 3),
    "q2": lambda w, **k: fmt_qasym(w, 2),
    "ternary": lambda w, **k: fmt_ternary(w),
    "lb0.7": lambda w, **k: fmt_littlebit(w, 0.7, **k),
    "lb0.55": lambda w, **k: fmt_littlebit(w, 0.55, **k),
    "lb0.3": lambda w, **k: fmt_littlebit(w, 0.3, **k),
    "hyb0.55+t": lambda w, **k: fmt_hybrid(w, 0.55, **k),
}


class TrimmedVocab:
    """Embedding/lm_head with only `keep` rows stored (tokens seen in training text).

    Input lookup of a dropped token gives a zero vector; output logits of dropped
    tokens are set to (max kept logit - 20), i.e. ~2e-9 probability each, so KL and
    PPL stay finite and still charge the rare dropped tokens honestly."""

    def __init__(self, inner, keep, vocab):
        self.inner, self.keep, self.vocab = inner, keep, vocab
        self.pos = -np.ones(vocab, np.int64)
        self.pos[keep] = np.arange(len(keep))
        self.bits = inner.bits + 0  # kept ids are a bitmap of vocab bits:
        self.bits += vocab

    def apply(self, x):
        z = self.inner.apply(x)
        out = np.empty((x.shape[0], self.vocab), np.float32)
        out[:] = (z.max(-1, keepdims=True) - 20.0)
        out[:, self.keep] = z
        return out

    def rows(self, idx):
        p = self.pos[idx]
        r = self.inner.rows(np.maximum(p, 0))
        r[p < 0] = 0
        return r


def fp32_op(w, **_):
    return Deq(w, 32 * w.size)


# ---------------------------------------------------------------- gauge: compact storage

def gauge_save(path, g_state, cfg):
    """Write the gauge-canonical model WITHOUT the identity columns of q_proj/v_proj.
    Stored per head: the hd x (hidden-hd) remainder and the hd column indices."""
    hd = cfg.hidden // cfg.heads
    cols = g_state["_gauge_cols"]
    out = {}
    for k, v in g_state.items():
        if k == "_gauge_cols" or k.endswith("attn.attention.bias") or k.endswith("masked_bias"):
            continue
        out[k] = v
    for (i, which, h), c in cols.items():
        name = f"transformer.h.{i}.attn.attention.{which}_proj.weight"
        out.pop(name, None)
        w = g_state[name][h * hd:(h + 1) * hd]
        rest = np.setdiff1d(np.arange(cfg.hidden), c)
        out[f"gauge.{i}.{which}.{h}.cols"] = c.astype(np.int16)
        out[f"gauge.{i}.{which}.{h}.rest"] = np.ascontiguousarray(w[:, rest])
    np.savez(path, **out)


def gauge_load(path, cfg):
    """Rebuild the full state (identity columns re-inserted exactly)."""
    hd = cfg.hidden // cfg.heads
    z = np.load(path)
    st = {k: z[k] for k in z.files if not k.startswith("gauge.")}
    mats = {}
    for i in range(cfg.layers):
        for which in ("q", "v"):
            w = np.zeros((cfg.hidden, cfg.hidden), np.float32)
            for h in range(cfg.heads):
                c = z[f"gauge.{i}.{which}.{h}.cols"].astype(np.int64)
                rest = np.setdiff1d(np.arange(cfg.hidden), c)
                blk = np.zeros((hd, cfg.hidden), np.float32)
                blk[:, c] = np.eye(hd, dtype=np.float32)
                blk[:, rest] = z[f"gauge.{i}.{which}.{h}.rest"]
                w[h * hd:(h + 1) * hd] = blk
            st[f"transformer.h.{i}.attn.attention.{which}_proj.weight"] = w
            mats[(i, which)] = None
    return st


class GaugeHeadOp:
    """Executes a gauge-canonical q/v projection without its identity columns:
    y_h = x[:, cols_h] + x[:, rest_h] @ R_h^T (the identity part is a gather, no multiply)."""

    def __init__(self, z, i, which, cfg):
        self.hd = cfg.hidden // cfg.heads
        self.parts = []
        for h in range(cfg.heads):
            c = z[f"gauge.{i}.{which}.{h}.cols"].astype(np.int64)
            rest = np.setdiff1d(np.arange(cfg.hidden), c)
            self.parts.append((c, rest, np.ascontiguousarray(z[f"gauge.{i}.{which}.{h}.rest"].T)))

    def apply(self, x):
        return np.concatenate([x[:, c] + x[:, r] @ rt for c, r, rt in self.parts], axis=1)
