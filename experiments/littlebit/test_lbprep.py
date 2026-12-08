#!/usr/bin/env python3
"""Checks for lbprep.py. Run: python3 test_lbprep.py (numpy only)."""

import os
import struct
import tempfile

import numpy as np

import lbprep as lb


def scalar_dequant_block(b: bytes) -> list[float]:
    """Line-by-line port of dequantize_row_ptq1_0 for one block."""
    qs, qh = b[0:24], b[24:26]
    d = float(np.frombuffer(b[26:28], dtype=np.float16)[0])
    pow3 = [1, 3, 9, 27, 81, 243]
    y = []
    j = 0
    for c in (32, 16, 8):
        while j + c <= 24:
            for n in range(5):
                for m in range(c):
                    q = (qs[j + m] * pow3[n]) & 0xFF
                    y.append((((q * 3) >> 8) - 1) * d)
            j += c
    for n in range(4):
        for h in range(2):
            q = (qh[h] * pow3[n]) & 0xFF
            y.append((((q * 3) >> 8) - 1) * d)
    return y


def test_codec():
    rng = np.random.default_rng(1)
    out, inp = 6, 256
    t = rng.integers(-1, 2, (out, inp)).astype(np.float32)
    scale = rng.uniform(0.01, 0.1, (out, inp // 128, 1)).astype(np.float32)
    w = (t.reshape(out, -1, 128) * scale).reshape(out, inp)
    raw = lb.ptq1_0_encode(w)
    assert raw.shape == (out, 2, 28)
    back = lb.ptq1_0_dequantize(raw.reshape(-1), out, inp)
    d16 = scale.astype(np.float16).astype(np.float32)
    assert np.allclose(back, (t.reshape(out, -1, 128) * d16).reshape(out, inp))
    for r in range(out):
        for blk in range(2):
            ref = scalar_dequant_block(raw[r, blk].tobytes())
            assert np.allclose(back[r, blk * 128:(blk + 1) * 128], ref)


def test_pack_signs():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((3, 70))
    words = lb.pack_signs(x)
    assert words.shape == (3, 3)
    for r in range(3):
        for j in range(96):
            bit = (int(words[r, j // 32]) >> (j % 32)) & 1
            assert bit == (1 if j < 70 and x[r, j] < 0 else 0)


def test_rank_and_bits():
    for bpw in (0.3, 0.55, 0.7):
        for res in (False, True):
            s = lb.littlebit_rank(5120, 17408, bpw, res)
            assert s % 8 == 0
            assert lb.littlebit_bits(5120, 17408, s, res) / (5120 * 17408) <= bpw


def test_factors_apply_and_fit():
    rng = np.random.default_rng(3)
    w = lb.ptq1_0_dequantize(lb.ptq1_0_encode(
        np.sign(rng.standard_normal((96, 256))).astype(np.float32) * 0.02).reshape(-1), 96, 256)
    p, _ = lb.factorise(w, 32, 10, rng)
    x = rng.standard_normal((256, 5)).astype(np.float32)
    assert np.allclose(p.apply(x), p.dense() @ x, rtol=1e-4, atol=1e-5)
    before = lb.weight_rel_err(w, [p])
    hist = lb.fit_weights(w, [p], 60, 1e-4, chunk=40)
    after = lb.weight_rel_err(w, [p])
    assert after < before, (before, after, hist[:3], hist[-3:])


def test_fit_gradients():
    """Scale gradients against finite differences (sign path is a surrogate)."""
    rng = np.random.default_rng(4)
    w = rng.standard_normal((20, 32)).astype(np.float64)
    p, _ = lb.factorise(w.astype(np.float32), 8, 0, rng)
    for n in ("U", "V", "u1", "l", "v2"):
        setattr(p, n, getattr(p, n).astype(np.float64))

    def loss():
        return 0.5 * np.sum((p.dense() - w) ** 2)

    # one Adam step with lr=0 leaves params; recompute grads by hand via fit internals
    e = p.dense() - w
    bu, bv = p.BU, p.BV
    pv = bv * p.v2[None, :]
    g_u1 = np.sum(e * ((bu * p.l[None, :]) @ pv), axis=1)
    a = bu.T @ (p.u1[:, None] * e)
    g_l = np.sum(a * pv, axis=1)
    g_v2 = np.sum(a * p.l[:, None] * bv, axis=0)
    for name, g in (("u1", g_u1), ("l", g_l), ("v2", g_v2)):
        vec = getattr(p, name)
        i = 3
        h = 1e-6
        vec[i] += h
        lp = loss()
        vec[i] -= 2 * h
        lm = loss()
        vec[i] += h
        fd = (lp - lm) / (2 * h)
        assert abs(fd - g[i]) < 1e-4 * max(1, abs(fd)), (name, fd, g[i])


def test_gguf_reader():
    rng = np.random.default_rng(5)
    w = np.sign(rng.standard_normal((4, 256))).astype(np.float32) * 0.05
    raw = lb.ptq1_0_encode(w).tobytes()

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    hdr = b"GGUF" + struct.pack("<IQQ", 3, 1, 2)
    hdr += s("general.alignment") + struct.pack("<II", 4, 32)
    hdr += s("tokenizer.tokens") + struct.pack("<IIQ", 9, 8, 100) + b"".join(s(f"t{i}") for i in range(100))
    hdr += s("blk.0.ffn_down.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 256, 4)
    hdr += struct.pack("<IQ", lb.PTQ1_0_WIRE_ID, 0)
    pad = (-len(hdr)) % 32
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
        f.write(hdr + b"\0" * pad + raw)
        path = f.name
    try:
        g = lb.Gguf(path)
        t = g.tensor("blk.0.ffn_down.weight")
        assert lb.ptq1_0_shape(t) == (4, 256)
        assert t["nbytes_padded"] == len(raw)
        back = lb.ptq1_0_dequantize(g.raw(t, len(raw)), 4, 256)
        assert np.allclose(back, w.astype(np.float16).astype(np.float32))
    finally:
        os.unlink(path)


def test_q2_0_decode():
    rng = np.random.default_rng(3)
    q = rng.integers(0, 3, (5, 64)).astype(np.uint8)
    d = rng.uniform(0.01, 0.1, 5).astype(np.float16)
    blk = np.zeros((5, 18), np.uint8)
    blk[:, 0:2] = d[:, None].view(np.uint8)
    for j in range(64):
        blk[:, 2 + j // 4] |= q[:, j] << (2 * (j % 4))
    codes, dd = lb.q2_0_decode(blk)
    assert np.array_equal(codes, q.astype(np.int8) - 1)
    assert np.allclose(dd, d.astype(np.float32))


def test_entropy_and_residual():
    c = np.array([0, 1, 2, 1] * 1000)
    assert abs(lb.entropy_bits(c) - 1.5) < 1e-9
    assert lb.entropy_bits(c, c, 4) == 0.0  # context = symbol: nothing left to code
    codes = np.random.default_rng(0).integers(-1, 2, (8, 4, 64)).astype(np.int8)
    d = np.full((8, 4), 0.5, np.float32)
    exact = codes.astype(np.float32) * 0.5
    r = lb.residual_bits(codes, d, exact.reshape(8, -1))
    assert r["res_bits"] == 0.0 and r["codes_exact"] == 1.0
    st = lb.code_stats(codes)
    assert abs(st["h0_bits"] - np.log2(3)) < 0.02 and st["p_two"] == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
