"""Exact Bonsai ternary tools (CPU, NumPy): read Q2_0 tensors as (trits, fp16 scales), re-encode them
bit-exactly, fold dense deltas into the stored (Hadamard-rotated) basis, read LoRA GGUFs, and
re-ternarise W' = s*t + delta in three ways.

Basis conventions follow experiments/llmasm/bonsai/ref_qwen35.py (validated against llama.cpp):
  W @ x = W_fold @ (H (s * P(x)))  for every folded weight, where P = DeltaNet value-head regroup
  (ssm_out only, prism.hadamard.gdn_v_grouped), s = explicit sign vector for the input width, H =
  normalised Walsh-Hadamard per block. Hence a dense row r folds as r_fold = H(s * P(r)), and a
  LoRA delta B @ A (A acting on the unrotated input, as llama.cpp applies it) folds as B @ fold(A).
"""
import struct

import numpy as np

Q2_0 = 42
PTQ1_0 = 143
QK = 64          # Q2_0 group size
BLOCK_BYTES = 18


# ---------------------------------------------------------------- GGUF reading (full metadata, tensor table)

def read_gguf(path):
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    mv = memoryview(buf)
    p = 0

    def rd(fmt):
        nonlocal p
        v = struct.unpack_from(fmt, mv, p)
        p += struct.calcsize(fmt)
        return v[0]

    def rd_str():
        nonlocal p
        n = rd("<Q")
        s = bytes(mv[p:p + n]).decode("utf-8", "replace")
        p += n
        return s

    scal = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def rd_val(t, key=""):
        if t == 8:
            return rd_str()
        if t == 9:
            et = rd("<I")
            n = rd("<Q")
            if et in scal and n > 4096 and key.startswith("tokenizer."):   # big tokenizer arrays: skip fast
                nonlocal_skip(et, n)
                return None
            return [rd_val(et) for _ in range(n)]
        return rd(scal[t])

    def nonlocal_skip(et, n):
        nonlocal p
        p += struct.calcsize(scal[et]) * n

    assert bytes(mv[0:4]) == b"GGUF"
    p = 4
    rd("<I")
    nt = rd("<Q")
    nkv = rd("<Q")
    meta = {}
    for _ in range(nkv):
        k = rd_str()
        t = rd("<I")
        meta[k] = rd_val(t, k)
    tens = {}
    for _ in range(nt):
        name = rd_str()
        nd = rd("<I")
        ne = [rd("<Q") for _ in range(nd)]
        typ = rd("<I")
        off = rd("<Q")
        tens[name] = (ne, typ, off)
    align = meta.get("general.alignment", 32)
    base = (p + align - 1) // align * align
    tens = {k: (ne, typ, base + off) for k, (ne, typ, off) in tens.items()}
    return buf, meta, tens


def nbytes(ne, typ):
    n = int(np.prod(ne))
    return {0: 4 * n, 1: 2 * n, 30: 2 * n, Q2_0: n // QK * BLOCK_BYTES, PTQ1_0: n // 128 * 28}[typ]


# ---------------------------------------------------------------- Q2_0 exact codec

def q2_decode(raw, rows, K):
    """raw bytes of a Q2_0 tensor -> trits int8 [rows, K] in {-1,0,1} (+2 allowed by format), scales fp16 [rows, K/64]"""
    nb = rows * K // QK
    blk = np.frombuffer(raw, np.uint8, nb * BLOCK_BYTES).reshape(nb, BLOCK_BYTES)
    d = blk[:, :2].copy().view(np.float16).reshape(rows, K // QK)
    qs = blk[:, 2:]
    q = np.stack([(qs >> (2 * s)) & 3 for s in range(4)], axis=2).reshape(nb, QK).astype(np.int8) - 1
    return q.reshape(rows, K), d


def q2_encode(trits, d):
    rows, K = trits.shape
    nb = rows * K // QK
    q = (trits.reshape(nb, QK).astype(np.int16) + 1).astype(np.uint8)
    q = q.reshape(nb, 16, 4)
    qs = (q[:, :, 0] | (q[:, :, 1] << 2) | (q[:, :, 2] << 4) | (q[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((nb, BLOCK_BYTES), np.uint8)
    out[:, :2] = d.astype(np.float16).reshape(nb, 1).view(np.uint8).reshape(nb, 2)
    out[:, 2:] = qs
    return out.tobytes()


# ---------------------------------------------------------------- Hadamard fold

class Fold:
    def __init__(self, meta, n_vh, n_kh):
        g = meta.get
        self.block = g("prism.hadamard.block_size", 0)
        self.folded = set(g("prism.hadamard.weight_names", []) or [])
        self.gdn_v_grouped = bool(g("prism.hadamard.gdn_v_grouped", False))
        self.n_vh, self.n_kh = n_vh, n_kh
        self.signs = {}
        if g("prism.hadamard.sign_mode") == "explicit":
            vals, off = g("prism.hadamard.sign_values"), 0
            for w in g("prism.hadamard.sign_widths"):
                self.signs[w] = np.array(vals[off:off + w], np.float64)
                off += w

    def fwht(self, X):
        """normalised WHT of each block of the last axis, X [..., n]"""
        n = self.block
        shp = X.shape
        y = X.astype(np.float64).reshape(-1, shp[-1] // n, n).copy()
        h = 1
        while h < n:
            y = y.reshape(y.shape[0], y.shape[1], n // (2 * h), 2, h)
            a, b = y[..., 0, :].copy(), y[..., 1, :].copy()
            y[..., 0, :], y[..., 1, :] = a + b, a - b
            y = y.reshape(y.shape[0], y.shape[1], n)
            h *= 2
        return (y / np.sqrt(n)).reshape(shp)

    def fold_rows(self, name, A):
        """A [r, K] acting on the unrotated input -> its rows in the stored basis"""
        if name not in self.folded:
            return A.astype(np.float64)
        A = A.astype(np.float64)
        K = A.shape[1]
        if self.gdn_v_grouped and ".ssm_out." in name:
            hd = K // self.n_vh
            rep = self.n_vh // self.n_kh
            A = A.reshape(-1, rep, self.n_kh, hd).transpose(0, 2, 1, 3).reshape(-1, K)
        if K in self.signs:
            A = A * self.signs[K]
        return self.fwht(A)


# ---------------------------------------------------------------- LoRA GGUF

def read_lora(path):
    """-> {base tensor name: (A [r, K] fp64, B [D, r] fp64)}, alpha"""
    buf, meta, t = read_gguf(path)
    alpha = meta.get("adapter.lora.alpha", meta.get("adapter.lora_alpha"))
    out = {}
    for name in t:
        if not name.endswith(".lora_a"):
            continue
        base = name[:-7]
        ne_a, ty_a, off_a = t[name]
        ne_b, ty_b, off_b = t[base + ".lora_b"]

        def get(ne, ty, off):
            n = int(np.prod(ne))
            dt = {0: np.float32, 1: np.float16}[ty]
            return np.frombuffer(buf, dt, n, off).astype(np.float64).reshape(ne[1], ne[0])
        A = get(ne_a, ty_a, off_a)      # [r, K]
        B = get(ne_b, ty_b, off_b)      # [D, r]
        out[base] = (A, B)
    return out, alpha


# ---------------------------------------------------------------- re-ternarisation

def refit_scales(W, trits, group=QK):
    """least-squares scale per group for FIXED trits (a weight-space optimum): s = sum(W t) / sum(t^2)"""
    rows, K = W.shape
    Wg = W.reshape(rows, K // group, group)
    tg = trits.reshape(rows, K // group, group).astype(np.float64)
    num = (Wg * tg).sum(-1)
    den = (tg * tg).sum(-1)
    return np.where(den > 0, num / np.maximum(den, 1), 0.0)


def ternarise_free(W, group=QK):
    """optimal ternary fit per group with a free threshold: for each group choose k nonzeros
    (largest |w|), scale = mean of those |w|; minimises ||w - s t||^2 exactly."""
    rows, K = W.shape
    Wg = W.reshape(-1, group)
    a = np.abs(Wg)
    order = np.argsort(-a, axis=1)
    srt = np.take_along_axis(a, order, axis=1)
    cs = np.cumsum(srt, axis=1)
    k = np.arange(1, group + 1)
    gain = cs * cs / k                     # error reduction for k nonzeros
    kbest = np.argmax(gain, axis=1) + 1
    s = cs[np.arange(len(kbest)), kbest - 1] / kbest
    t = np.zeros_like(Wg, dtype=np.int8)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(group)[None, :].repeat(len(order), 0), axis=1)
    on = rank < kbest[:, None]
    t[on] = np.sign(Wg[on]).astype(np.int8)
    return t.reshape(rows, K), s.reshape(rows, K // group)


def dequant(trits, scales, group=QK):
    rows, K = trits.shape
    return (trits.reshape(rows, K // group, group).astype(np.float64) * scales[..., None].astype(np.float64)).reshape(rows, K)
