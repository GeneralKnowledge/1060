#!/usr/bin/env python3
"""Whole-network sensitivity map for Bonsai-9B (Qwen3.5 hybrid: DeltaNet + full attention), on CPU.

Model code: the engine branch's fp32 numpy reference (experiments/llmasm/bonsai/ref_qwen35.py, written
from llama.cpp's qwen35), batched over whole sequences here. Pass a checkout of that branch with
--engine-dir. Matmuls run per sequence batch; DeltaNet recurrence and attention run per sequence.

Method: perturb ONE matrix (or one group), run the model from that layer onward on cached layer inputs,
and measure KL to the unperturbed model, top-1 agreement, and the matrix's own output error.

Perturbation: Bonsai's weights are already ternary, so "more precision" is not available from Bonsai
itself. The question is where we can go *below* ternary. Each matrix gets the same relative weight
error eps (Gaussian, ||N|| = eps ||W||, default 0.5, about what post-training sub-ternary formats give).
A format-agnostic error makes matrices comparable. Real formats are applied only when validating an
allocation, never assumed from this map.

  python3 bonsai_sens.py --gguf Ternary-Bonsai-2-9B-Q2_0.gguf --engine-dir ../../(engine checkout) \
      --tokenizer tokenizer.json --text a.txt b.py --out runs/bonsai9b-sens --mode layers
modes: check (batched vs per-token reference), layers (each whole layer), roles (each role across all
layers), matrices (every matrix: the full map).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Batched:
    def __init__(self, ref_mod, path):
        self.R = ref_mod
        self.q = ref_mod.Qwen35(path)
        self.override = {}   # name -> dense fp32 weight replacing the stored one
        self.noise = {}      # name -> (seed, scale): Gaussian noise regenerated on use (no dense copies held)

    # ------------------------------------------------------------ primitives
    _LUT = (np.stack([(np.arange(256) >> (2 * s)) & 3 for s in range(4)], 1) - 1).astype(np.float32)

    def W(self, name, rows=None):
        if name not in self.noise:
            return self._W(name, rows)
        w = self._W(name)
        seed, scale = self.noise[name]
        w = w + scale * np.random.default_rng(seed).standard_normal(w.shape, dtype=np.float32)
        return w if rows is None else w[rows[0]:rows[1]]

    def _W(self, name, rows=None):
        """dequantised weight; Q2_0 through a byte lookup table (same values as ref_qwen35's decoder)"""
        if name in self.override:
            return self.override[name] if rows is None else self.override[name][rows[0]:rows[1]]
        m = self.q.m
        ne, typ, off = m.t[name]
        if typ != self.R.Q2_0 or len(ne) != 2:
            return m.get(name, rows=rows)
        K = ne[0]
        r0, r1 = rows if rows else (0, ne[1])
        nb = (r1 - r0) * K // 64
        raw = np.frombuffer(m.buf, np.uint8, nb * 18, off + r0 * (K // 64) * 18).reshape(nb, 18)
        d = raw[:, :2].copy().view(np.float16).astype(np.float32)
        a = self._LUT[raw[:, 2:]].reshape(nb, 64)
        a *= d
        return a.reshape(r1 - r0, K)

    def fwht_rows(self, x):
        n = self.q.hd_block
        N = x.shape[0]
        y = x.astype(np.float64).reshape(N, -1, n).copy()
        h = 1
        while h < n:
            y = y.reshape(N, -1, n // (2 * h), 2, h)
            a, b = y[:, :, :, 0, :].copy(), y[:, :, :, 1, :].copy()
            y[:, :, :, 0, :], y[:, :, :, 1, :] = a + b, a - b
            h *= 2
        return (y.reshape(N, -1) / np.sqrt(n)).astype(np.float32)

    def prep(self, name, x):
        """the input transform of a Hadamard-folded weight, for rows x (N, in)"""
        q = self.q
        if name in q.folded:
            if q.gdn_v_grouped and ".ssm_out." in name:
                N, w = x.shape
                hd, nk = w // q.n_vh, q.n_kh
                rep = q.n_vh // nk
                x = x.reshape(N, rep, nk, hd).transpose(0, 2, 1, 3).reshape(N, -1)
            if x.shape[1] in q.signs:
                x = x * q.signs[x.shape[1]]
            x = self.fwht_rows(x)
        return x

    def mm(self, name, x):
        return self.prep(name, x) @ self.W(name).T

    # ------------------------------------------------------------ layers (x: B, T, D)
    def linear_attn(self, l, x):
        q, R = self.q, self.R
        B, T, D = x.shape
        hk, nk, nv = q.d_state, q.n_kh, q.n_vh
        hv = q.d_inner // nv
        kd = hk * nk
        xf = x.reshape(B * T, D)
        p = f"blk.{l}."
        qkv = self.mm(p + "attn_qkv.weight", xf).reshape(B, T, -1)
        z = self.mm(p + "attn_gate.weight", xf).reshape(B, T, nv, hv)
        beta = 1.0 / (1.0 + np.exp(-self.mm(p + "ssm_beta.weight", xf))).reshape(B, T, nv)
        alpha = self.mm(p + "ssm_alpha.weight", xf).reshape(B, T, nv)
        gate = R.softplus(alpha + q.m.get(p + "ssm_dt.bias")) * q.m.get(p + "ssm_a")
        cw = q.m.get(p + "ssm_conv1d.weight")                       # [C, d_conv], column d_conv-1 = newest
        K = q.d_conv
        pad = np.concatenate([np.zeros((B, K - 1, qkv.shape[2]), np.float32), qkv], 1)
        conv = sum(pad[:, j:j + T] * cw[:, j] for j in range(K))
        conv = R.silu(conv)
        out = np.zeros((B, T, nv, hv), np.float32)
        scale = 1.0 / np.sqrt(hv)
        kidx = np.arange(nv) % nk
        for b in range(B):
            S = np.zeros((nv, hk, hv), np.float32)
            for t in range(T):
                c = conv[b, t]
                qq = R.l2norm(c[:kd].reshape(nk, hk), q.eps)[kidx]
                kk = R.l2norm(c[kd:2 * kd].reshape(nk, hk), q.eps)[kidx]
                v = c[2 * kd:].reshape(nv, hv)
                S = S * np.exp(gate[b, t])[:, None, None]
                delta = (v - np.einsum("hi,hij->hj", kk, S)) * beta[b, t][:, None]
                S = S + kk[:, :, None] * delta[:, None, :]
                out[b, t] = np.einsum("hi,hij->hj", qq, S) * scale
        o = R.rmsnorm(out, q.m.get(p + "ssm_norm.weight"), q.eps) * R.silu(z)
        return self.mm(p + "ssm_out.weight", o.reshape(B * T, -1)).reshape(B, T, D)

    def full_attn(self, l, x):
        q, R = self.q, self.R
        B, T, D = x.shape
        H, KV, HD = q.H, q.KV, q.HD
        p = f"blk.{l}."
        xf = x.reshape(B * T, D)
        qg = self.mm(p + "attn_q.weight", xf).reshape(B, T, H, 2 * HD)
        qq, gate = qg[..., :HD], qg[..., HD:]
        k = self.mm(p + "attn_k.weight", xf).reshape(B, T, KV, HD)
        v = self.mm(p + "attn_v.weight", xf).reshape(B, T, KV, HD)
        pos = np.arange(T, dtype=np.float64)[:, None, None]
        qq = R.rope_neox_partial(R.rmsnorm(qq, q.m.get(p + "attn_q_norm.weight"), q.eps), pos, q.theta, q.n_rot)
        k = R.rope_neox_partial(R.rmsnorm(k, q.m.get(p + "attn_k_norm.weight"), q.eps), pos, q.theta, q.n_rot)
        rep = H // KV
        kx = np.repeat(k, rep, axis=2)                                # (B,T,H,HD)
        vx = np.repeat(v, rep, axis=2)
        s = np.einsum("bthd,bshd->bhts", qq, kx) / np.sqrt(HD)
        mask = np.tril(np.ones((T, T), bool))
        s = np.where(mask, s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("bhts,bshd->bthd", s, vx).astype(np.float32)
        o = o * (1.0 / (1.0 + np.exp(-gate)))
        return self.mm(p + "attn_output.weight", o.reshape(B * T, -1)).reshape(B, T, D)

    def layer(self, l, x):
        q, R = self.q, self.R
        p = f"blk.{l}."
        h = R.rmsnorm(x, q.m.get(p + "attn_norm.weight"), q.eps)
        x = x + (self.linear_attn(l, h) if q.recurrent[l] else self.full_attn(l, h))
        h = R.rmsnorm(x, q.m.get(p + "post_attention_norm.weight"), q.eps)
        B, T, D = h.shape
        hf = h.reshape(B * T, D)
        f = R.silu(self.mm(p + "ffn_gate.weight", hf)) * self.mm(p + "ffn_up.weight", hf)
        return x + self.mm(p + "ffn_down.weight", f).reshape(B, T, D)

    def embed(self, ids):
        q = self.q
        rows = np.stack([self.W("token_embd.weight")[i] if "token_embd.weight" in self.override
                         else q.m.get("token_embd.weight", rows=(int(i), int(i) + 1))[0] for i in ids.reshape(-1)])
        if "token_embd.weight" in q.inverse:
            rows = self.fwht_rows(rows)
            if rows.shape[1] in q.signs:
                rows = rows * q.signs[rows.shape[1]]
        return rows.reshape(*ids.shape, -1)

    def logprobs(self, x):
        """log-softmax over the vocab for x (B,T,D), streaming the output head in row chunks."""
        q, R = self.q, self.R
        B, T, D = x.shape
        h = R.rmsnorm(x.reshape(B * T, D), q.m.get("output_norm.weight"), q.eps)
        name = q.out_name
        if name in q.folded:
            if h.shape[1] in q.signs:
                h = h * q.signs[h.shape[1]]
            h = self.fwht_rows(h)
        V = q.vocab
        logits = np.empty((B * T, V), np.float32)
        for r0 in range(0, V, 8192):
            r1 = min(V, r0 + 8192)
            Wc = self.W(name, rows=(r0, r1))
            logits[:, r0:r1] = h @ Wc.T
        z = logits.astype(np.float64)
        m = z.max(-1, keepdims=True)
        return (z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))).astype(np.float32)

    def run_from(self, l0, x):
        for l in range(l0, self.q.L):
            x = self.layer(l, x)
        return x


def matrices(q):
    out = []
    for l in range(q.L):
        names = (["attn_qkv", "attn_gate", "ssm_out"] if q.recurrent[l]
                 else ["attn_q", "attn_k", "attn_v", "attn_output"]) + ["ffn_gate", "ffn_up", "ffn_down"]
        out += [(l, f"blk.{l}.{n}.weight", n) for n in names]
    return out


def depth(l, L):
    return "early" if l < L // 3 else ("middle" if l < 2 * L // 3 else "late")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--engine-dir", required=True, help="checkout containing experiments/llmasm/bonsai/ref_qwen35.py")
    ap.add_argument("--tokenizer", required=True, help="Qwen3.5 tokenizer.json")
    ap.add_argument("--text", nargs="+", required=True, help="one file per sequence")
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--mode", choices=["check", "layers", "roles", "matrices", "alloc"], default="layers")
    ap.add_argument("--shares", type=float, nargs="+", default=[0.25, 0.5],
                    help="alloc mode: perturb together the cheapest share of block weights (from sens_matrices)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, os.path.join(args.engine_dir, "experiments/llmasm/bonsai"))
    sys.path.insert(0, os.path.join(args.engine_dir, "experiments/llmasm/pascal"))
    import ref_qwen35 as R
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    ids = np.array([tok.encode(open(f, encoding="utf-8").read()).ids[: args.seq] for f in args.text])
    model = Batched(R, args.gguf)
    q = model.q
    log(f"L={q.L} recurrent={sum(q.recurrent)} vocab={q.vocab} seqs={ids.shape}")

    if args.mode == "check":
        # batched vs the per-token reference on the first 4 tokens of sequence 0
        n = 4
        x = model.embed(ids[:1, :n])
        for l in range(q.L):
            x = model.layer(l, x)
        lp = model.logprobs(x)
        q.reset()
        for t in range(n):
            _, lg = q.step(int(ids[0, t]))
            ref = lg - lg.max()
            ref = ref - np.log(np.exp(ref.astype(np.float64)).sum())
            d = float(np.max(np.abs(ref - lp[t])))
            log(f"  token {t}: argmax {int(np.argmax(lg))} vs {int(np.argmax(lp[t]))}, max |dlogp| {d:.2e}")
        return

    cache = os.path.join(args.out, "ref_cache.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        xs, ref_lp = list(z["xs"]), z["lp"]
    else:
        t0 = time.time()
        x = model.embed(ids)
        xs = [x]
        for l in range(q.L):
            x = model.layer(l, x)
            xs.append(x)
        ref_lp = model.logprobs(x)
        np.savez(cache, xs=np.stack(xs), lp=ref_lp)
        log(f"reference pass {time.time() - t0:.0f}s")
    ref_top = np.argmax(ref_lp, -1)
    pr = np.exp(ref_lp.astype(np.float64))

    rng = np.random.default_rng(args.seed)
    mats = matrices(q)
    if args.mode == "layers":
        jobs = [(f"layer {l} ({'DeltaNet' if q.recurrent[l] else 'attention'}, {depth(l, q.L)})", l,
                 [m for m in mats if m[0] == l]) for l in range(q.L)]
    elif args.mode == "roles":
        roles = sorted({m[2] for m in mats})
        jobs = []
        for r in roles:
            for d in ("early", "middle", "late"):
                sel = [m for m in mats if m[2] == r and depth(m[0], q.L) == d]
                if sel:
                    jobs.append((f"{r} {d} ({len(sel)} layers)", min(m[0] for m in sel), sel))
    elif args.mode == "alloc":
        sm = [json.loads(x) for x in open(os.path.join(args.out, "sens_matrices.jsonl"))]
        sm.sort(key=lambda r: r["kl"] / r["params"])
        tot = sum(r["params"] for r in sm)
        bym = {m[1]: m for m in mats}
        jobs = []
        for share in args.shares:
            acc, sel, pred = 0, [], 0.0
            for r in sm:
                if acc >= share * tot:
                    break
                acc += r["params"]
                pred += r["kl"]
                sel.append(bym[r["matrices"][0]])
            jobs.append((f"cheapest {share:.0%} of block weights (sum of single KL {pred:.3f})",
                         min(m[0] for m in sel), sel))
    else:
        jobs = [(m[1], m[0], [m]) for m in mats]

    path = os.path.join(args.out, f"sens_{args.mode}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(line)["job"] for line in open(path)}
    with open(path, "a") as f:
        for name, l0, sel in jobs:
            if name in done:
                continue
            t0 = time.time()
            model.override, model.noise = {}, {}
            out_err = []
            for (l, mname, role) in sel:
                W = model.W(mname)
                seed = int(rng.integers(2**63))
                N = np.random.default_rng(seed).standard_normal(W.shape, dtype=np.float32)
                scale = args.eps * np.linalg.norm(W) / np.linalg.norm(N)
                N *= scale
                model.noise[mname] = (seed, scale)
                xin = model.prep(mname, np.random.default_rng(1).standard_normal((8, W.shape[1]), dtype=np.float32))
                out_err.append(float(np.linalg.norm(xin @ N.T) / np.linalg.norm(xin @ W.T)))
            lp = model.logprobs(model.run_from(l0, xs[l0]))
            kl = float(np.mean(np.sum(pr * (ref_lp - lp), -1)))
            top1 = float(np.mean(np.argmax(lp, -1) == ref_top))
            row = {"job": name, "layer": l0, "kind": "DeltaNet" if q.recurrent[l0] else "attention",
                   "depth": depth(l0, q.L), "matrices": [m[1] for m in sel], "roles": sorted({m[2] for m in sel}),
                   "params": int(sum(q.m.t[m[1]][0][0] * q.m.t[m[1]][0][1] for m in sel)),
                   "eps": args.eps, "kl": kl, "top1": top1, "matrix_out_rel_err": float(np.mean(out_err)),
                   "seconds": time.time() - t0}
            f.write(json.dumps(row) + "\n")
            f.flush()
            log(f"{name}: KL {kl:.4f} top1 {top1:.3f} [{row['seconds']:.0f}s]")
    model.override, model.noise = {}, {}


if __name__ == "__main__":
    main()
