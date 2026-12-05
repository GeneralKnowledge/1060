#!/usr/bin/env python3
"""Batched fp32 reference: run a whole token sequence through ref_qwen35's model in one pass (each
weight is dequantized once for all positions, so ~100 positions cost about as much as a few
token-by-token steps), then print the top logits at the last position. Used to settle a divergence
between our engine and llama.cpp: which token does an fp32 computation prefer, and by how much?

    python3 ref_seq.py MODEL.gguf tok,tok,... [CAND,CAND...]

The math is ref_qwen35.Qwen35.step's, vectorized over positions (projections and FFN batched;
conv, DeltaNet and attention stepped/causal per position). check: --selftest compares the last
position's logits with token-by-token step() on a short sequence.
"""
import sys

import numpy as np

from ref_qwen35 import Qwen35, rmsnorm, l2norm, silu, softplus, rope_neox_partial


QUANT = False   # emulate the GPU engine's int8 activations (per 32-block, after the transform) on folded matmuls


def mm_rows(r, name, X):
    """X [T, n] -> X @ W.T with the Hadamard input transform per row (Qwen35.mm, batched)"""
    W = r.m.get(name)
    if name in r.folded:
        T, n = X.shape
        if r.gdn_v_grouped and ".ssm_out." in name:
            hd, nk = n // r.n_vh, r.n_kh
            rep = r.n_vh // nk
            X = X.reshape(T, rep, nk, hd).transpose(0, 2, 1, 3).reshape(T, n)
        if n in r.signs:
            X = X * r.signs[n]
        X = r.fwht(X.reshape(-1)).reshape(T, n)
        if QUANT:
            B = X.reshape(T, n // 32, 32)
            d = np.abs(B).max(-1, keepdims=True) / 127.0
            X = (np.rint(B / np.where(d > 0, d, 1)) * d).reshape(T, n).astype(np.float32)
    return (X @ W.T).astype(np.float32)


def forward_seq(r, toks, trace=None):   # trace: list to receive x[-1] after the embedding and each layer
    T, L = len(toks), r.L
    E = np.stack([r.m.get("token_embd.weight", rows=(t, t + 1))[0] for t in toks])
    if "token_embd.weight" in r.inverse:
        E = r.fwht(E.reshape(-1)).reshape(T, -1)
        if E.shape[1] in r.signs:
            E = E * r.signs[E.shape[1]]
    x = E.astype(np.float32)
    if trace is not None:
        trace.append(x.copy())
    hk, nk, nv = r.d_state, r.n_kh, r.n_vh
    hv = r.d_inner // nv
    kd = hk * nk
    H, KV, HD = r.H, r.KV, r.HD
    for l in range(L):
        h = rmsnorm(x, r.w(l, "attn_norm.weight"), r.eps)
        if r.recurrent[l]:
            qkv = mm_rows(r, f"blk.{l}.attn_qkv.weight", h)
            z = mm_rows(r, f"blk.{l}.attn_gate.weight", h)
            beta = 1.0 / (1.0 + np.exp(-mm_rows(r, f"blk.{l}.ssm_beta.weight", h)))
            alpha = mm_rows(r, f"blk.{l}.ssm_alpha.weight", h)
            gate = softplus(alpha + r.w(l, "ssm_dt.bias")) * r.m.get(f"blk.{l}.ssm_a")
            cw = r.w(l, "ssm_conv1d.weight")                     # [C, d_conv]
            pad = np.concatenate([np.zeros((r.d_conv - 1, qkv.shape[1]), np.float32), qkv], 0)
            conv = np.stack([silu(np.sum(pad[t:t + r.d_conv].T * cw, axis=1)) for t in range(T)])
            S = np.zeros((nv, hk, hv), np.float32)
            out = np.zeros((T, nv, hv), np.float32)
            scale = 1.0 / np.sqrt(hv)
            for t in range(T):
                q = l2norm(conv[t, :kd].reshape(nk, hk), r.eps)
                k = l2norm(conv[t, kd:2 * kd].reshape(nk, hk), r.eps)
                v = conv[t, 2 * kd:].reshape(nv, hv)
                kh = np.arange(nv) % nk
                S = S * np.exp(gate[t])[:, None, None]
                delta = (v - np.einsum("hi,hij->hj", k[kh], S)) * beta[t][:, None]
                S = S + k[kh][:, :, None] * delta[:, None, :]
                out[t] = np.einsum("hi,hij->hj", q[kh], S) * scale
            o = rmsnorm(out, r.w(l, "ssm_norm.weight"), r.eps) * silu(z.reshape(T, nv, hv))
            a = mm_rows(r, f"blk.{l}.ssm_out.weight", o.reshape(T, -1))
        else:
            qg = mm_rows(r, f"blk.{l}.attn_q.weight", h).reshape(T, H, 2 * HD)
            q, g = qg[:, :, :HD], qg[:, :, HD:]
            k = mm_rows(r, f"blk.{l}.attn_k.weight", h).reshape(T, KV, HD)
            v = mm_rows(r, f"blk.{l}.attn_v.weight", h).reshape(T, KV, HD)
            q = rmsnorm(q, r.w(l, "attn_q_norm.weight"), r.eps)
            k = rmsnorm(k, r.w(l, "attn_k_norm.weight"), r.eps)
            q = np.stack([rope_neox_partial(q[t], t, r.theta, r.n_rot) for t in range(T)])
            k = np.stack([rope_neox_partial(k[t], t, r.theta, r.n_rot) for t in range(T)])
            out = np.zeros((T, H, HD), np.float32)
            mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
            for hh in range(H):
                kh = hh // (H // KV)
                s = q[:, hh] @ k[:, kh].T / np.sqrt(HD) + mask
                p = np.exp(s - s.max(1, keepdims=True))
                out[:, hh] = (p / p.sum(1, keepdims=True)) @ v[:, kh]
            out = out * (1.0 / (1.0 + np.exp(-g)))
            a = mm_rows(r, f"blk.{l}.attn_output.weight", out.reshape(T, -1))
        x = x + a
        h = rmsnorm(x, r.w(l, "post_attention_norm.weight"), r.eps)
        x = x + mm_rows(r, f"blk.{l}.ffn_down.weight",
                        silu(mm_rows(r, f"blk.{l}.ffn_gate.weight", h)) * mm_rows(r, f"blk.{l}.ffn_up.weight", h))
        if trace is not None:
            trace.append(x.copy())
        print(f"  layer {l + 1}/{L}", end="\n" if l + 1 == L else "\r", file=sys.stderr, flush=True)
    hl = rmsnorm(x[-1], r.m.get("output_norm.weight"), r.eps)
    if r.out_name in r.folded:
        if hl.size in r.signs:
            hl = hl * r.signs[hl.size]
        hl = r.fwht(hl)
    logits = np.zeros(r.vocab, np.float32)
    for r0 in range(0, r.vocab, 8192):
        r1 = min(r.vocab, r0 + 8192)
        logits[r0:r1] = r.m.get(r.out_name, rows=(r0, r1)) @ hl
    return logits


def main():
    if sys.argv[1] == "--layers":   # --layers MODEL TOKS DUMP: GPU x per layer at the last position vs fp32
        r = Qwen35(sys.argv[2])
        toks = [int(t) for t in sys.argv[3].split(",")]
        raw = np.fromfile(sys.argv[4], np.uint32)
        assert raw[0] == 0x42534e44, "not a bonsai dump"
        D = int(raw[1]); xs = raw[4:].view(np.float32).reshape(-1, D)
        tr = []
        logits = forward_seq(r, toks, tr)
        print(f"per-layer x at position {len(toks) - 1}, GPU vs fp32: relative L2 error | same without the 16 largest "
              f"|x| dims | largest dim: fp32 value, GPU value")
        for i, ref in enumerate(t[-1] for t in tr):
            kind = "embedding" if i == 0 else ("attention" if not r.recurrent[i - 1] else "deltanet ") + f" layer {i - 1:2d}"
            g = xs[i] if i < len(xs) else np.full(D, np.nan, np.float32)
            big = np.argsort(-np.abs(ref))[:16]; rest = np.ones(D, bool); rest[big] = False
            e = np.linalg.norm(g - ref) / (np.linalg.norm(ref) + 1e-30)
            e2 = np.linalg.norm((g - ref)[rest]) / (np.linalg.norm(ref[rest]) + 1e-30)
            print(f"  {kind:22s} {e:8.4%} | {e2:8.4%} | dim {big[0]:4d}: {ref[big[0]]:10.3f} {g[big[0]]:10.3f}")
        return
    if sys.argv[1] == "--multi":   # --multi MODEL TOKS DUMP:POS ...: GPU dumps at several positions vs one batched pass
        global QUANT
        r = Qwen35(sys.argv[2])
        toks = [int(t) for t in sys.argv[3].split(",")]
        dumps = []
        for a in sys.argv[4:]:
            f, pos = a.rsplit(":", 1)
            raw = np.fromfile(f, np.uint32); D = int(raw[1])
            dumps.append((int(pos), raw[4:].view(np.float32).reshape(-1, D)))
        last = max(p for p, _ in dumps)
        show = [0, 3, 4, 5, 6, 7, 8, 11, 15, 19, 23, 27, 31]
        for q in (False, True):
            QUANT = q
            tr = []
            forward_seq(r, toks[:last + 1], tr)
            print(f"GPU vs fp32 reference{' with int8-emulated activations' if q else ''}: relative L2 error of x after layer")
            print("   pos " + "".join(f"{l:>7d}" for l in show))
            for pos, xs in dumps:
                errs = [np.linalg.norm(xs[l + 1] - tr[l + 1][pos]) / np.linalg.norm(tr[l + 1][pos]) for l in show]
                print(f"  {pos:4d} " + "".join(f"{e:7.2%}" for e in errs))
            if q:
                print("fp32 vs int8-emulated reference (how much int8 activations alone move x):")
                print("   pos " + "".join(f"{l:>7d}" for l in show))
                for pos, _ in dumps:
                    print(f"  {pos:4d} " + "".join(f"{np.linalg.norm(tr[l + 1][pos] - tr32[l + 1][pos]) / np.linalg.norm(tr32[l + 1][pos]):7.2%}" for l in show))
            tr32 = tr
        return
    if sys.argv[1] == "--selftest-layers":   # --selftest-layers MODEL TOKS: batched vs token-by-token, x per layer
        r = Qwen35(sys.argv[2])
        toks = [int(t) for t in sys.argv[3].split(",")]
        tr = []
        forward_seq(r, toks, tr)
        r.reset()
        for t in toks[:-1]:
            r.step(t, want_logits=False)
        r.trace = []
        r.step(toks[-1], want_logits=False)
        worst = max(np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip((t[-1] for t in tr), r.trace))
        print(f"selftest-layers ({len(toks)} tokens): batched vs token-by-token reference, worst layer rel err {worst:.2e}")
        sys.exit(0 if worst < 1e-3 else 1)
    if sys.argv[1] == "--selftest":
        r = Qwen35(sys.argv[2])
        toks = [int(t) for t in sys.argv[3].split(",")]
        a = forward_seq(r, toks)
        r.reset()
        for t in toks:
            _, b = r.step(t)
        err = np.max(np.abs(a - b)) / np.max(np.abs(b))
        print(f"selftest: batched vs token-by-token last-position logits, max rel err {err:.2e}, "
              f"argmax {int(a.argmax())} vs {int(b.argmax())}")
        sys.exit(0 if err < 1e-3 and a.argmax() == b.argmax() else 1)
    r = Qwen35(sys.argv[1])
    toks = [int(t) for t in sys.argv[2].split(",")]
    cands = [int(t) for t in sys.argv[3].split(",")] if len(sys.argv) > 3 else []
    logits = forward_seq(r, toks)
    lp = logits - (logits.max() + np.log(np.sum(np.exp(logits - logits.max()))))
    top = np.argsort(-logits)[:5]
    print(f"fp32 reference at position {len(toks) - 1}: top-5 " +
          ", ".join(f"{int(t)} ({lp[t]:.4f})" for t in top))
    for c in cands:
        print(f"  candidate {c}: logprob {lp[c]:.4f}, rank {int(np.sum(logits > logits[c])) + 1}")
    if len(cands) == 2:
        print(f"  gap {cands[0]} - {cands[1]}: {lp[cands[0]] - lp[cands[1]]:+.4f} nats")


if __name__ == "__main__":
    main()
