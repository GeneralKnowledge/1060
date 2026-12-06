#!/usr/bin/env python3
"""Check qwen3_pascal's kernels one launch at a time against NumPy.

    QWEN3_DUMP=dump.bin qwen3_pascal MODEL.gguf qwen3_kernels.cubin 9707,11,1879,0
    python3 check_ref.py MODEL.gguf dump.bin

Each kernel is checked against NumPy fed with the GPU's own inputs (the buffers dumped after
the previous launch), so the first BAD line names the broken kernel. Then a plain fp32 forward
pass of the first token checks the end result (the final hidden state and the argmax token).
Needs only numpy.
"""
import struct
import sys

import numpy as np


# ---------------- minimal GGUF reader (F32, F16, Q8_0) ----------------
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

    def rd_val(t):
        if t == 8:
            return rd_str()
        if t == 9:
            et = rd("<I")
            n = rd("<Q")
            return [rd_val(et) for _ in range(n)]
        return rd(scal[t])

    assert bytes(mv[0:4]) == b"GGUF"
    p = 4
    rd("<I")
    nt = rd("<Q")
    nkv = rd("<Q")
    meta = {}
    for _ in range(nkv):
        k = rd_str()
        t = rd("<I")
        if k == "tokenizer.ggml.tokens" or k == "tokenizer.ggml.merges" or k == "tokenizer.ggml.token_type":
            # skip big arrays quickly
            et = rd("<I")
            n = rd("<Q")
            for _ in range(n):
                rd_val(et)
            continue
        meta[k] = rd_val(t)
    infos = []
    for _ in range(nt):
        name = rd_str()
        nd = rd("<I")
        ne = [rd("<Q") for _ in range(nd)]
        typ = rd("<I")
        off = rd("<Q")
        infos.append((name, ne, typ, off))
    align = meta.get("general.alignment", 32)
    data = (p + align - 1) // align * align
    return buf, meta, {n: (ne, t, data + o) for n, ne, t, o in infos}


class Model:
    def __init__(self, path):
        self.buf, self.meta, self.t = read_gguf(path)

    def get(self, name):
        ne, typ, off = self.t[name]
        n = int(np.prod(ne))
        if typ == 0:
            a = np.frombuffer(self.buf, dtype=np.float32, count=n, offset=off)
        elif typ == 1:
            a = np.frombuffer(self.buf, dtype=np.float16, count=n, offset=off).astype(np.float32)
        elif typ == 8:
            nb = n // 32
            raw = np.frombuffer(self.buf, dtype=np.uint8, count=nb * 34, offset=off).reshape(nb, 34)
            d = raw[:, :2].copy().view(np.float16).astype(np.float32)
            qs = raw[:, 2:].copy().view(np.int8).astype(np.float32)
            a = (qs * d).reshape(-1)
        else:
            raise SystemExit(f"{name}: tensor type {typ} not supported")
        return a.reshape(list(reversed(ne))) if len(ne) > 1 else a

    def row(self, name, r):
        ne, typ, off = self.t[name]
        K = ne[0]
        assert typ == 8
        nb = K // 32
        raw = np.frombuffer(self.buf, dtype=np.uint8, count=nb * 34, offset=off + r * nb * 34).reshape(nb, 34)
        d = raw[:, :2].copy().view(np.float16).astype(np.float32)
        qs = raw[:, 2:].copy().view(np.int8).astype(np.float32)
        return (qs * d).reshape(-1)


# ---------------- dump ----------------
def read_dump(path):
    b = open(path, "rb").read()
    hdr = struct.unpack_from("<8I", b, 0)
    assert hdr[0] == 0x51334450, "not a qwen3_pascal dump"
    D, F, H, KV, HD, L, V = hdr[1:]
    p = 32
    recs = {}
    while p < len(b):
        name = b[p:p + 16].split(b"\0")[0].decode()
        i, n = struct.unpack_from("<2I", b, p + 16)
        p += 24
        recs.setdefault(i, {})[name] = b[p:p + n]
        p += n
    return (D, F, H, KV, HD, L, V), recs


def f32(b):
    return np.frombuffer(b, dtype=np.float32)


def deq(rec, n):
    q = np.frombuffer(rec["xq"], dtype=np.int8)[:n].astype(np.float32)
    d = f32(rec["xd"])[: n // 32]
    return (q.reshape(-1, 32) * d[:, None]).reshape(-1)


def rmsnorm(x, w, eps):
    return x / np.sqrt(np.mean(x.astype(np.float64) ** 2) + eps) * w


def rope_neox(v, pos, theta):
    hd = v.shape[-1]
    i = np.arange(hd // 2)
    freq = theta ** (-2.0 * i / hd)
    c, s = np.cos(pos * freq), np.sin(pos * freq)
    a, b = v[..., : hd // 2], v[..., hd // 2:]
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


def err(got, ref):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    scale = max(np.max(np.abs(ref)), 1e-30)
    bad = ~np.isfinite(got)
    if bad.any():
        return float("inf"), f"{bad.sum()} non-finite values"
    diff = np.abs(got - ref)
    e = np.max(diff) / scale
    if e > 0.03:
        w = int(np.argmax(diff))
        return e, f"worst [{w}] got {got[w]:.5g} ref {ref[w]:.5g} (block {w // 32}); got[:3]"
    return e, f"got[:3]={np.round(got[:3], 4).tolist()} ref[:3]={np.round(ref[:3], 4).tolist()} max|ref|={scale:.4g}"


def lm_logits(m, out_name, xin, V, D):
    """lm head in slices so the whole fp32 matrix never sits in memory"""
    logits = np.zeros(V, dtype=np.float32)
    ne, typ, off = m.t[out_name]
    nb = D // 32
    for r0 in range(0, V, 16384):
        n = min(16384, V - r0)
        raw = np.frombuffer(m.buf, dtype=np.uint8, count=n * nb * 34, offset=off + r0 * nb * 34).reshape(n * nb, 34)
        dd = raw[:, :2].copy().view(np.float16).astype(np.float32)
        qs = raw[:, 2:].copy().view(np.int8).astype(np.float32)
        logits[r0:r0 + n] = ((qs * dd).reshape(n, D)) @ xin
    return logits


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    m = Model(sys.argv[1])
    (D, F, H, KV, HD, L, V), recs = read_dump(sys.argv[2])
    eps = float(m.meta.get("qwen3.attention.layer_norm_rms_epsilon", 1e-6))
    theta = float(m.meta.get("qwen3.rope.freq_base", 1e6))
    tok = int(sys.argv[3]) if len(sys.argv) > 3 else 9707
    n_launch = max(recs) + 1
    out_name = "output.weight" if "output.weight" in m.t else "token_embd.weight"
    st0 = recs[0]["st"]
    tok_gpu, pos_gpu = struct.unpack_from("<2I", st0, 0)
    print(f"dims D={D} F={F} H={H} KV={KV} HD={HD} L={L} V={V}; {n_launch} launches; State before: token {tok_gpu} pos {pos_gpu}")
    if tok_gpu != tok:
        print(f"  note: State.token is {tok_gpu}, expected the first prompt token {tok}")
        tok = tok_gpu

    names = ["rms_attn", "gemv_qkv", "qk_rope", "attn", "quant", "gemv_o+add", "rms_ffn", "gemv_gate_up", "swiglu", "gemv_down+add"]
    first_bad = None
    cache = {}

    def W(l, which):
        key = (l, which)
        if key not in cache:
            g = lambda n: m.get(f"blk.{l}.{n}")
            if which == "qkv":
                cache[key] = np.concatenate([g("attn_q.weight"), g("attn_k.weight"), g("attn_v.weight")], 0)
            elif which == "gu":
                cache[key] = np.concatenate([g("ffn_gate.weight"), g("ffn_up.weight")], 0)
            else:
                cache[key] = g(which)
        return cache[key]

    for i in sorted(recs):
        cur = recs[i]
        prev = recs.get(i - 1, cur)   # buffers a kernel does not write are the same in both
        if i == 0:
            kind, l = "embed", -1
        elif i >= n_launch - 3:
            kind, l = ["rms_final", "lmhead_argmax", "finalize"][i - (n_launch - 3)], L - 1
        else:
            kind, l = names[(i - 1) % 10], (i - 1) // 10
        detail = ""
        if kind == "embed":
            e, detail = err(f32(cur["x"]), m.row("token_embd.weight", tok))
        elif kind in ("rms_attn", "rms_ffn", "rms_final"):
            w = m.get("output_norm.weight") if kind == "rms_final" else m.get(f"blk.{l}.{'attn_norm' if kind == 'rms_attn' else 'ffn_norm'}.weight")
            e, detail = err(deq(cur, D), rmsnorm(f32(prev["x"]), w, eps))
        elif kind == "gemv_qkv":
            Wq = W(l, "qkv")
            e, detail = err(f32(cur["qkv"])[: Wq.shape[0]], Wq @ deq(prev, D))
        elif kind == "qk_rope":
            qkv = f32(prev["qkv"])
            qn, kn = m.get(f"blk.{l}.attn_q_norm.weight"), m.get(f"blk.{l}.attn_k_norm.weight")
            qh = qkv[: H * HD].reshape(H, HD)
            kh = qkv[H * HD: (H + KV) * HD].reshape(KV, HD)
            vh = qkv[(H + KV) * HD: (H + 2 * KV) * HD]
            qr = np.stack([rope_neox(rmsnorm(h, qn, eps), pos_gpu, theta) for h in qh]).reshape(-1)
            kr = np.stack([rope_neox(rmsnorm(h, kn, eps), pos_gpu, theta) for h in kh]).reshape(-1)
            e1, d1 = err(f32(cur["q"]), qr)
            e2, d2 = err(f32(cur["kc"]), kr)
            e3, d3 = err(f32(cur["vc"]), vh)
            e = max(e1, e2, e3)
            detail = f"q {e1:.2e} k {e2:.2e} v {e3:.2e}; q: {d1}"
        elif kind == "attn":
            if pos_gpu != 0:
                e, detail = float("nan"), "only checked at pos 0"
            else:   # one position: softmax = 1, output = v of the head's kv group
                vc = f32(prev["vc"]).reshape(KV, HD)
                ref = np.stack([vc[h // (H // KV)] for h in range(H)]).reshape(-1)
                e, detail = err(f32(cur["att"]), ref)
        elif kind == "quant":
            e, detail = err(deq(cur, H * HD), f32(prev["att"]))
        elif kind == "gemv_o+add":
            e, detail = err(f32(cur["x"]), f32(prev["x"]) + W(l, "attn_output.weight") @ deq(prev, H * HD))
        elif kind == "gemv_gate_up":
            e, detail = err(f32(cur["gu"]), W(l, "gu") @ deq(prev, D))
        elif kind == "swiglu":
            gu = f32(prev["gu"])
            g, u = gu[:F], gu[F:2 * F]
            e, detail = err(deq(cur, F), g / (1 + np.exp(-g)) * u)
        elif kind == "gemv_down+add":
            e, detail = err(f32(cur["x"]), f32(prev["x"]) + W(l, "ffn_down.weight") @ deq(prev, F))
        elif kind == "lmhead_argmax":
            logits = lm_logits(m, out_name, deq(prev, D), V, D)
            best = struct.unpack_from("<Q", cur["st"], 16)[0]
            idx = 0xFFFFFFFF - (best & 0xFFFFFFFF)
            ref = int(np.argmax(logits))
            e = 0.0 if idx == ref else 1.0
            detail = f"GPU argmax {idx} (best=0x{best:016x}), NumPy argmax {ref} logit {logits[ref]:.3f}; top5 {np.argsort(-logits)[:5].tolist()}"
        elif kind == "finalize":
            t, ps = struct.unpack_from("<2I", cur["st"], 0)
            e, detail = (0.0 if ps == pos_gpu + 1 else 1.0), f"State now token {t} pos {ps}"
        tol = 0.03
        ok = e <= tol if np.isfinite(e) else False
        if not ok and first_bad is None and not (isinstance(e, float) and np.isnan(e)):
            first_bad = (i, kind, l)
        lay = "" if l < 0 else f"L{l:<2}"
        print(f"{i:4d} {lay:4s} {kind:14s} rel.err {e:9.2e}  {'ok ' if ok else 'BAD'}  {detail}")

    print()
    if first_bad:
        print(f"FIRST BAD: launch {first_bad[0]} ({first_bad[1]}, layer {first_bad[2]})")
    else:
        print("every checked kernel matches NumPy")

    # ---- independent fp32 forward pass of the first token ----
    print("fp32 reference forward of the first token (all layers)...", flush=True)
    x = m.row("token_embd.weight", tok).astype(np.float32)
    for l in range(L):
        g = lambda n: m.get(f"blk.{l}.{n}")
        h = rmsnorm(x, g("attn_norm.weight"), eps)
        vh = (g("attn_v.weight") @ h).reshape(KV, HD)   # q and k do not matter at position 0
        att = np.stack([vh[hh // (H // KV)] for hh in range(H)]).reshape(-1)   # position 0
        x = x + g("attn_output.weight") @ att
        h = rmsnorm(x, g("ffn_norm.weight"), eps)
        gt, up = g("ffn_gate.weight") @ h, g("ffn_up.weight") @ h
        x = x + g("ffn_down.weight") @ (gt / (1 + np.exp(-gt)) * up)
    gx = f32(recs[n_launch - 3]["x"]) if (n_launch - 3) in recs else None
    if gx is not None:
        e, detail = err(gx, x)
        print(f"final hidden state vs GPU: rel.err {e:.2e}  {detail}")
    h = rmsnorm(x, m.get("output_norm.weight"), eps)
    logits = lm_logits(m, out_name, h.astype(np.float32), V, D)
    print(f"reference next token after {tok}: {int(np.argmax(logits))}  top5 {np.argsort(-logits)[:5].tolist()}")


if __name__ == "__main__":
    main()
