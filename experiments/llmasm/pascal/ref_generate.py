#!/usr/bin/env python3
"""Greedy Qwen3 generation in plain fp32 NumPy (weights dequantized from the Q8_0 GGUF), to tell
whether qwen3_pascal's output is right when it differs from llama.cpp's.

    python3 ref_generate.py MODEL.gguf 9707,11,1879,0 [n_gen=16] [our_ids]
    python3 ref_generate.py --forced MODEL.gguf SEQ OUR_ARGMAX     # teacher-forced comparison

--forced: run the reference over the fixed token sequence SEQ and compare its argmax at every
position with OUR_ARGMAX (qwen3_pascal's "argmax per position" for the same SEQ as prompt).
This avoids one near-tie sending the two runs down different texts.

our_ids: comma-separated ids from qwen3_pascal ("generated:" line). The script prints the first
position where they differ and the reference's top-2 logit gap there (a small gap = a near-tie,
which int8 activations can legitimately flip).
"""
import sys

import numpy as np

from check_ref import Model, lm_logits, rmsnorm, rope_neox


def main():
    forced = sys.argv[1] == "--forced"
    args = sys.argv[2:] if forced else sys.argv[1:]
    m = Model(args[0])
    prompt = [int(t) for t in args[1].split(",")]
    if forced:
        ours = [int(t) for t in args[2].split(",")]
        n_gen = 1
    else:
        n_gen = int(args[2]) if len(args) > 2 else 16
        ours = [int(t) for t in args[3].split(",")] if len(args) > 3 and args[3] else None
    g = m.meta.get
    L, D = g("qwen3.block_count"), g("qwen3.embedding_length")
    H, KV = g("qwen3.attention.head_count"), g("qwen3.attention.head_count_kv")
    HD = g("qwen3.attention.key_length", D // H)
    eps, theta = float(g("qwen3.attention.layer_norm_rms_epsilon", 1e-6)), float(g("qwen3.rope.freq_base", 1e6))
    V = m.t["token_embd.weight"][0][1]
    out_name = "output.weight" if "output.weight" in m.t else "token_embd.weight"
    W = {}

    def w(l, n):   # cache fp16 to keep memory near 1.2 GB
        k = (l, n)
        if k not in W:
            W[k] = m.get(f"blk.{l}.{n}").astype(np.float16)
        return W[k].astype(np.float32) if W[k].ndim > 1 else W[k].astype(np.float32)

    Kc = [[] for _ in range(L)]
    Vc = [[] for _ in range(L)]
    seq = list(prompt)
    gen, gaps = [], []
    all_top, all_gap = [], []
    for pos in range(len(prompt) - 1 + n_gen):
        x = m.row("token_embd.weight", seq[pos]).astype(np.float32)
        for l in range(L):
            h = rmsnorm(x, w(l, "attn_norm.weight"), eps).astype(np.float32)
            q = (w(l, "attn_q.weight") @ h).reshape(H, HD)
            k = (w(l, "attn_k.weight") @ h).reshape(KV, HD)
            v = (w(l, "attn_v.weight") @ h).reshape(KV, HD)
            qn, kn = w(l, "attn_q_norm.weight"), w(l, "attn_k_norm.weight")
            q = np.stack([rope_neox(rmsnorm(r, qn, eps), pos, theta) for r in q])
            k = np.stack([rope_neox(rmsnorm(r, kn, eps), pos, theta) for r in k])
            Kc[l].append(k)
            Vc[l].append(v)
            Ks, Vs = np.stack(Kc[l]), np.stack(Vc[l])           # [T, KV, HD]
            att = np.zeros((H, HD), dtype=np.float32)
            for hh in range(H):
                kh = hh // (H // KV)
                s = Ks[:, kh, :] @ q[hh] / np.sqrt(HD)
                p = np.exp(s - s.max())
                att[hh] = (p / p.sum()) @ Vs[:, kh, :]
            x = x + w(l, "attn_output.weight") @ att.reshape(-1)
            h = rmsnorm(x, w(l, "ffn_norm.weight"), eps).astype(np.float32)
            gt, up = w(l, "ffn_gate.weight") @ h, w(l, "ffn_up.weight") @ h
            x = x + w(l, "ffn_down.weight") @ (gt / (1 + np.exp(-gt)) * up)
        if forced:
            logits = lm_logits(m, out_name, rmsnorm(x, m.get("output_norm.weight"), eps).astype(np.float32), V, D)
            top = np.argsort(-logits)[:2]
            all_top.append(int(top[0]))
            all_gap.append(float(logits[top[0]] - logits[top[1]]))
            o = ours[pos] if pos < len(ours) else -1
            flag = "" if o == all_top[-1] else f"   <-- ours {o}"
            print(f"  pos {pos}: ref {all_top[-1]} gap {all_gap[-1]:.3f}{flag}", flush=True)
            continue
        if pos >= len(prompt) - 1:
            logits = lm_logits(m, out_name, rmsnorm(x, m.get("output_norm.weight"), eps).astype(np.float32), V, D)
            top = np.argsort(-logits)[:2]
            nxt = int(top[0])
            gen.append(nxt)
            gaps.append(float(logits[top[0]] - logits[top[1]]))
            seq.append(nxt)
            print(f"  pos {pos}: {nxt} (gap to 2nd {gaps[-1]:.3f})", flush=True)
    if forced:
        n = min(len(ours), len(all_top))
        bad = [i for i in range(n) if ours[i] != all_top[i]]
        near = [i for i in bad if all_gap[i] < 0.5]
        print(f"FORCED: {n - len(bad)}/{n} positions agree with fp32; {len(bad)} differ, {len(near)} of them near-ties (gap < 0.5): "
              + ", ".join(f"pos {i} gap {all_gap[i]:.3f}" for i in bad))
        return
    print("reference ids:", ",".join(map(str, gen)))
    if ours:
        n = min(len(ours), len(gen))
        diff = next((i for i in range(n) if ours[i] != gen[i]), None)
        if diff is None:
            print(f"MATCH: our first {n} tokens equal the fp32 reference")
        else:
            print(f"DIFFER at generated token {diff}: ours {ours[diff]} vs reference {gen[diff]}; "
                  f"reference top-2 gap there {gaps[diff]:.3f} (under ~0.5 = near-tie)")


if __name__ == "__main__":
    main()
