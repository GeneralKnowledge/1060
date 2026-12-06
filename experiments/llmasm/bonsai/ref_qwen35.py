#!/usr/bin/env python3
"""fp32 NumPy reference for Qwen3.5 dense (Ternary-Bonsai-2 GGUFs), written from llama.cpp's
src/models/qwen35.cpp, delta-net-base.cpp and ggml-cpu gated_delta_net. One token at a time, with
the recurrent state (conv window + delta-net state) and a KV cache for the attention layers.

    python3 ref_qwen35.py MODEL.gguf 9707,11,1879,0 [n_gen=8]

Used to validate our understanding of the model (and later our GPU kernels) before writing any
kernel. Supports F32, F16, BF16, Q8_0, Q2_0, PTQ1_0 tensors and prism.hadamard v1/v2 folded weights:
  folded W_f = W*D*H, so W @ x = W_f @ (H (s * P(x))): P = GDN value-head regroup (ssm_out only,
  prism.hadamard.gdn_v_grouped), s = sign vector for the input width, H = normalized Walsh-Hadamard
  per block_size block. The token embedding stores rotated rows: e = s * (H z).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pascal"))
from check_ref import read_gguf  # noqa: E402

Q2_0 = 42
PTQ1_0 = 143   # PrismML: 128 ternary weights in 28 bytes (5 trits/byte x 24 + 4 trits/byte x 2, fp16 d)
BF16 = 30


class Model:
    def __init__(self, path):
        self.buf, self.meta, self.t = read_gguf(path)

    def has(self, name):
        return name in self.t

    def get(self, name, rows=None):
        """dequantize a tensor (optionally only rows r0:r1 of a 2-D one) to fp32, shape [rows, cols]"""
        ne, typ, off = self.t[name]
        K = ne[0]
        nrows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
        r0, r1 = rows if rows else (0, nrows)
        n = (r1 - r0) * K
        if typ == 0:
            a = np.frombuffer(self.buf, np.float32, n, off + r0 * K * 4)
        elif typ == 1:
            a = np.frombuffer(self.buf, np.float16, n, off + r0 * K * 2).astype(np.float32)
        elif typ == 8:
            nb = n // 32
            raw = np.frombuffer(self.buf, np.uint8, nb * 34, off + r0 * (K // 32) * 34).reshape(nb, 34)
            d = raw[:, :2].copy().view(np.float16).astype(np.float32)
            a = (raw[:, 2:].copy().view(np.int8).astype(np.float32) * d).reshape(-1)
        elif typ == Q2_0:
            nb = n // 64
            raw = np.frombuffer(self.buf, np.uint8, nb * 18, off + r0 * (K // 64) * 18).reshape(nb, 18)
            d = raw[:, :2].copy().view(np.float16).astype(np.float32)
            qs = raw[:, 2:]
            # element j of a block: byte j/4, bits 2*(j%4): 00=-1, 01=0, 10=+1, 11=+2
            q = np.stack([(qs >> (2 * s)) & 3 for s in range(4)], axis=2).reshape(nb, 64).astype(np.float32) - 1.0
            a = (q * d).reshape(-1)
        elif typ == PTQ1_0:
            nb = n // 128
            raw = np.frombuffer(self.buf, np.uint8, nb * 28, off + r0 * (K // 128) * 28).reshape(nb, 28)
            d = raw[:, 26:28].copy().view(np.float16).astype(np.float32)
            q = np.empty((nb, 128), np.float32)
            v = raw[:, :26].astype(np.uint16)
            for t in range(5):   # trit = (v * 3) >> 8 per step, v = (v * 3) & 0xff
                v = v * 3
                tr = (v >> 8).astype(np.float32) - 1.0
                v = v & 0xFF
                q[:, t * 16:(t + 1) * 16] = tr[:, 0:16]
                q[:, 80 + t * 8:80 + (t + 1) * 8] = tr[:, 16:24]
                if t < 4:
                    q[:, 120 + 2 * t:122 + 2 * t] = tr[:, 24:26]
            a = (q * d).reshape(-1)
        elif typ == BF16:
            a = (np.frombuffer(self.buf, np.uint16, n, off + r0 * K * 2).astype(np.uint32) << 16).view(np.float32)
        else:
            raise SystemExit(f"{name}: tensor type {typ} not supported yet")
        if len(ne) == 1:
            return a.copy()
        return a.reshape(r1 - r0, K)


def rmsnorm(x, w, eps):
    x64 = x.astype(np.float64)
    return (x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps) * w).astype(np.float32)


def l2norm(x, eps):   # build_gdn_l2_norm: x / sqrt(sum(x^2) + eps)
    x64 = x.astype(np.float64)
    return (x64 / np.sqrt(np.sum(x64 * x64, axis=-1, keepdims=True) + eps)).astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


def rope_neox_partial(v, pos, theta, n_rot):
    """NEOX rotation of the first n_rot dims (text-only IMROPE: all sections share one position)"""
    out = v.copy()
    half = n_rot // 2
    i = np.arange(half)
    freq = theta ** (-2.0 * i / n_rot)
    c, s = np.cos(pos * freq), np.sin(pos * freq)
    a, b = v[..., :half], v[..., half:n_rot]
    out[..., :half] = a * c - b * s
    out[..., half:n_rot] = b * c + a * s
    return out


class Qwen35:
    def __init__(self, path):
        m = self.m = Model(path)
        g = m.meta.get
        arch = g("general.architecture")
        self.hd_block = g("prism.hadamard.block_size", 0)
        self.folded = set(g("prism.hadamard.weight_names", []) or [])
        self.inverse = set(g("prism.hadamard.inverse_weight_names", []) or [])
        self.gdn_v_grouped = bool(g("prism.hadamard.gdn_v_grouped", False))
        self.signs = {}
        if g("prism.hadamard.sign_mode") == "explicit":
            vals, off = g("prism.hadamard.sign_values"), 0
            for wdt in g("prism.hadamard.sign_widths"):
                self.signs[wdt] = np.array(vals[off:off + wdt], np.float32)
                off += wdt
        ver = g("prism.hadamard.version", 0)
        if self.hd_block and ver not in (1, 2):
            raise SystemExit(f"prism.hadamard version {ver} is not implemented")
        # v2 = tied output: no output.weight, the latent token_embd rows serve as the folded output head
        # (e = s*(H z) per row, so e.h = z.(H (s*h)): same input transform as any folded weight)
        if g("prism.hadamard.tied_output", False):
            self.folded.add("token_embd.weight")
        p = arch + "."
        self.L = g(p + "block_count")
        self.D = g(p + "embedding_length")
        self.F = g(p + "feed_forward_length")
        self.H = g(p + "attention.head_count")
        self.KV = g(p + "attention.head_count_kv")
        self.HD = g(p + "attention.key_length")
        self.eps = float(g(p + "attention.layer_norm_rms_epsilon"))
        self.theta = float(g(p + "rope.freq_base"))
        self.n_rot = g(p + "rope.dimension_count", self.HD)
        self.d_conv = g(p + "ssm.conv_kernel")
        self.d_inner = g(p + "ssm.inner_size")
        self.d_state = g(p + "ssm.state_size")
        self.n_vh = g(p + "ssm.time_step_rank")     # value heads
        self.n_kh = g(p + "ssm.group_count")        # key heads
        interval = g(p + "full_attention_interval", 4)
        self.recurrent = [(i + 1) % interval != 0 for i in range(self.L)]
        self.vocab = m.t["token_embd.weight"][0][1]
        self.out_name = "output.weight" if m.has("output.weight") else "token_embd.weight"
        self.reset()

    def reset(self):
        kd, vd = self.d_state * self.n_kh, self.d_inner
        self.conv = [np.zeros((self.d_conv - 1, 2 * kd + vd), np.float32) for _ in range(self.L)]
        self.S = [np.zeros((self.n_vh, self.d_state, self.d_state), np.float32) for _ in range(self.L)]   # S[h][i][j]
        self.kc = [[] for _ in range(self.L)]
        self.vc = [[] for _ in range(self.L)]
        self.pos = 0

    def w(self, l, n):
        return self.m.get(f"blk.{l}.{n}")

    def fwht(self, x):
        """normalized Walsh-Hadamard transform of each hd_block-sized block of x"""
        n = self.hd_block
        y = x.astype(np.float64).reshape(-1, n).copy()
        h = 1
        while h < n:
            y = y.reshape(-1, n // (2 * h), 2, h)
            a, b = y[:, :, 0, :].copy(), y[:, :, 1, :].copy()
            y[:, :, 0, :], y[:, :, 1, :] = a + b, a - b
            h *= 2
        return (y.reshape(-1) / np.sqrt(n)).astype(np.float32)

    def mm(self, name, x):
        """W @ x for a (possibly Hadamard-folded) weight"""
        W = self.m.get(name)
        if name in self.folded:
            if self.gdn_v_grouped and ".ssm_out." in name:
                hd, nk = x.size // self.n_vh, self.n_kh
                rep = self.n_vh // nk
                x = x.reshape(rep, nk, hd).transpose(1, 0, 2).reshape(-1)   # tiled -> grouped head order
            if x.size in self.signs:
                x = x * self.signs[x.size]
            x = self.fwht(x)
        return W @ x

    def mmw(self, l, n, x):
        return self.mm(f"blk.{l}.{n}", x)

    def linear_attn(self, l, x):
        m = self.m
        hk, nk, nv = self.d_state, self.n_kh, self.n_vh
        hv = self.d_inner // nv
        kd = hk * nk
        if m.has(f"blk.{l}.attn_qkv.weight"):
            qkv = self.mmw(l, "attn_qkv.weight", x)
            z = self.mmw(l, "attn_gate.weight", x)
        else:
            qkvz = self.mmw(l, "attn_qkv_gate.weight", x)
            qkv, z = qkvz[: 2 * kd + self.d_inner], qkvz[2 * kd + self.d_inner:]
        if m.has(f"blk.{l}.ssm_beta.weight"):
            beta = self.mmw(l, "ssm_beta.weight", x)
            alpha = self.mmw(l, "ssm_alpha.weight", x)
        else:
            ba = self.mmw(l, "ssm_beta_alpha.weight", x)
            beta, alpha = ba[:nv], ba[nv:]
        beta = 1.0 / (1.0 + np.exp(-beta))
        gate = softplus(alpha + self.w(l, "ssm_dt.bias")) * self.m.get(f"blk.{l}.ssm_a")   # ssm_a = -exp(A_log)
        # causal depthwise conv over the last d_conv inputs (state = previous d_conv-1 inputs)
        win = np.concatenate([self.conv[l], qkv[None, :]], 0)             # [d_conv, C]
        cw = self.w(l, "ssm_conv1d.weight")                               # [C, d_conv]
        conv = silu(np.sum(win.T * cw, axis=1))
        self.conv[l] = win[1:]
        q = l2norm(conv[:kd].reshape(nk, hk), self.eps)
        k = l2norm(conv[kd:2 * kd].reshape(nk, hk), self.eps)
        v = conv[2 * kd:].reshape(nv, hv)
        out = np.zeros((nv, hv), np.float32)
        scale = 1.0 / np.sqrt(hv)
        for h in range(nv):
            kh = h % nk                                                    # ggml: iq1 = iv1 % neq1
            S = self.S[l][h] * np.exp(gate[h])
            delta = (v[h] - k[kh] @ S) * beta[h]                           # sum_i S[i][j] k[i]
            S = S + np.outer(k[kh], delta)
            self.S[l][h] = S
            out[h] = (q[kh] @ S) * scale
        o = rmsnorm(out, self.w(l, "ssm_norm.weight"), self.eps) * silu(z.reshape(nv, hv))
        return self.mmw(l, "ssm_out.weight", o.reshape(-1))

    def full_attn(self, l, x):
        H, KV, HD = self.H, self.KV, self.HD
        qg = self.mmw(l, "attn_q.weight", x).reshape(H, 2 * HD)
        q, gate = qg[:, :HD], qg[:, HD:]
        k = self.mmw(l, "attn_k.weight", x).reshape(KV, HD)
        v = self.mmw(l, "attn_v.weight", x).reshape(KV, HD)
        q = rope_neox_partial(rmsnorm(q, self.w(l, "attn_q_norm.weight"), self.eps), self.pos, self.theta, self.n_rot)
        k = rope_neox_partial(rmsnorm(k, self.w(l, "attn_k_norm.weight"), self.eps), self.pos, self.theta, self.n_rot)
        self.kc[l].append(k)
        self.vc[l].append(v)
        Ks, Vs = np.stack(self.kc[l]), np.stack(self.vc[l])
        out = np.zeros((H, HD), np.float32)
        for h in range(H):
            kh = h // (H // KV)
            s = Ks[:, kh] @ q[h] / np.sqrt(HD)
            p = np.exp(s - s.max())
            out[h] = (p / p.sum()) @ Vs[:, kh]
        out = out * (1.0 / (1.0 + np.exp(-gate)))
        return self.mmw(l, "attn_output.weight", out.reshape(-1))

    def step(self, tok, want_logits=True):
        x = self.m.get("token_embd.weight", rows=(tok, tok + 1))[0]
        if "token_embd.weight" in self.inverse:   # latent row: e = s * (H z)
            x = self.fwht(x)
            if x.size in self.signs:
                x = x * self.signs[x.size]
        trace = getattr(self, "trace", None)   # check_layers.py: x after the embedding and after every layer
        if trace is not None:
            trace.append(x.copy())
        for l in range(self.L):
            h = rmsnorm(x, self.w(l, "attn_norm.weight"), self.eps)
            x = x + (self.linear_attn(l, h) if self.recurrent[l] else self.full_attn(l, h))
            h = rmsnorm(x, self.w(l, "post_attention_norm.weight"), self.eps)
            x = x + self.mmw(l, "ffn_down.weight", silu(self.mmw(l, "ffn_gate.weight", h)) * self.mmw(l, "ffn_up.weight", h))
            if trace is not None:
                trace.append(x.copy())
        self.pos += 1
        if not want_logits:
            return x, None
        h = rmsnorm(x, self.m.get("output_norm.weight"), self.eps)
        if self.out_name in self.folded:
            if h.size in self.signs:
                h = h * self.signs[h.size]
            h = self.fwht(h)
        logits = np.zeros(self.vocab, np.float32)
        for r0 in range(0, self.vocab, 8192):
            r1 = min(self.vocab, r0 + 8192)
            logits[r0:r1] = self.m.get(self.out_name, rows=(r0, r1)) @ h
        return x, logits


def main():
    model = Qwen35(sys.argv[1])
    prompt = [int(t) for t in sys.argv[2].split(",")]
    n_gen = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    print(f"L={model.L} D={model.D} F={model.F} H={model.H}/{model.KV}x{model.HD} n_rot={model.n_rot} "
          f"ssm: conv {model.d_conv} inner {model.d_inner} state {model.d_state} vheads {model.n_vh} kheads {model.n_kh}; "
          f"recurrent layers {sum(model.recurrent)}/{model.L}", flush=True)
    seq, out = list(prompt), []
    for i in range(len(prompt) + n_gen - 1):
        _, logits = model.step(seq[i], want_logits=i >= len(prompt) - 1)
        if logits is not None:
            top = np.argsort(-logits)[:2]
            nxt = int(top[0])
            out.append(nxt)
            seq.append(nxt)
            print(f"  pos {i}: {nxt} (gap {logits[top[0]] - logits[top[1]]:.3f})", flush=True)
    print("reference ids:", ",".join(map(str, out)))


if __name__ == "__main__":
    main()
