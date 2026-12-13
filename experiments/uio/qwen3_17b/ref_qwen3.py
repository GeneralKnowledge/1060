#!/usr/bin/env python3
"""Plain fp32 NumPy reference for Qwen3-1.7B, straight from the official BF16 safetensors (BF16 -> fp32 is exact).

    python3 ref_qwen3.py HF_DIR --out ref.json [--n 128] [--prompts default]
    python3 ref_qwen3.py HF_DIR --check ref.json --ids 1,2,3 --prompt 0   # classify another engine's ids

Greedy generation with a K/V cache; per generated token it records the id and the top-2 logit gap, so a run of
another engine (llama.cpp, our engine) can be classified at its first split: exact / near-tie (reference
gap < 0.1 at the split) / genuine. Cloud tool: needs ~8 GB RAM (fp32 weights) + numpy + tokenizers.
Chat prompts use Qwen3's template with thinking off (empty <think></think>), as serve.py renders them.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_weights import read_safetensors, bf16_to_f32, SHARDS   # noqa: E402

PROMPTS = ["Explain in three sentences why the sky is blue.",
           "Write a Python function that returns the n-th Fibonacci number, with a docstring.",
           "List four differences between a list and a tuple in Python."]


def chat(tok, msg):
    s = f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(s, add_special_tokens=False).ids


class Qwen3:
    def __init__(self, hf):
        cfg = json.load(open(os.path.join(hf, "config.json")))
        self.L, self.D, self.H, self.KV, self.HD = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.eps, self.theta = cfg["rms_norm_eps"], cfg["rope_theta"]
        raw = {}
        for s in SHARDS:
            raw.update(read_safetensors(os.path.join(hf, s)))
        f = lambda k: np.ascontiguousarray(bf16_to_f32(raw[k][0].reshape(-1)).reshape(raw[k][1]))
        self.emb = f("model.embed_tokens.weight")
        self.norm = f("model.norm.weight")
        self.Ly = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            self.Ly.append({k: f(p + v) for k, v in dict(an="input_layernorm.weight", pn="post_attention_layernorm.weight", q="self_attn.q_proj.weight",
                                                          k="self_attn.k_proj.weight", v="self_attn.v_proj.weight", o="self_attn.o_proj.weight",
                                                          qn="self_attn.q_norm.weight", kn="self_attn.k_norm.weight", g="mlp.gate_proj.weight",
                                                          u="mlp.up_proj.weight", d="mlp.down_proj.weight").items()})
        inv = 1.0 / self.theta ** (np.arange(0, self.HD, 2, dtype=np.float64) / self.HD)
        self.inv = inv
        self.reset()

    def reset(self):
        self.kc = [np.zeros((0, self.KV, self.HD), np.float32) for _ in range(self.L)]
        self.vc = [np.zeros((0, self.KV, self.HD), np.float32) for _ in range(self.L)]

    def rms(self, x, w):
        return (x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + self.eps)).astype(np.float32) * w

    def rope(self, x, pos):   # x [T, heads, HD], neox (rotate half)
        a = np.outer(pos, self.inv)
        c, s = np.cos(a).astype(np.float32)[:, None, :], np.sin(a).astype(np.float32)[:, None, :]
        h = self.HD // 2
        x1, x2 = x[..., :h], x[..., h:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

    def forward(self, toks):   # appends to the cache; returns logits of the last position
        T = len(toks); p0 = self.kc[0].shape[0]; pos = np.arange(p0, p0 + T)
        x = self.emb[toks]
        g = self.H // self.KV
        for i, y in enumerate(self.Ly):
            h = self.rms(x, y["an"])
            q = (h @ y["q"].T).reshape(T, self.H, self.HD); k = (h @ y["k"].T).reshape(T, self.KV, self.HD); v = (h @ y["v"].T).reshape(T, self.KV, self.HD)
            q = self.rope(self.rms(q, y["qn"]), pos); k = self.rope(self.rms(k, y["kn"]), pos)
            self.kc[i] = np.concatenate([self.kc[i], k]); self.vc[i] = np.concatenate([self.vc[i], v])
            K, V = self.kc[i], self.vc[i]; N = K.shape[0]
            out = np.empty((T, self.H, self.HD), np.float32)
            mask = np.arange(N)[None, :] <= pos[:, None]
            for hh in range(self.H):
                kv = hh // g
                s = (q[:, hh] @ K[:, kv].T) / np.sqrt(self.HD)
                s = np.where(mask, s, -np.inf)
                s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
                out[:, hh] = s @ V[:, kv]
            x = x + out.reshape(T, -1) @ y["o"].T
            h = self.rms(x, y["pn"])
            gg = h @ y["g"].T
            x = x + ((gg / (1 + np.exp(-gg))) * (h @ y["u"].T)) @ y["d"].T
        return self.rms(x[-1:], self.norm)[0] @ self.emb.T

    def generate(self, prompt, n):
        self.reset()
        lg = self.forward(prompt)
        ids, gaps = [], []
        for _ in range(n):
            o = np.argsort(lg)[-2:]
            t = int(o[1]); ids.append(t); gaps.append(float(lg[o[1]] - lg[o[0]]))
            if t in (151645, 151643):
                break
            lg = self.forward([t])
        return ids, gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--check")
    ap.add_argument("--ids")
    ap.add_argument("--prompt", type=int, default=0)
    a = ap.parse_args()
    if a.check:   # classify another engine's ids against a saved reference
        R = json.load(open(a.check))["runs"][a.prompt]
        ours = [int(x) for x in a.ids.split(",") if x]
        k = next((i for i, (p, q) in enumerate(zip(ours, R["ids"])) if p != q), None)
        if k is None:
            print(f"exact ({min(len(ours), len(R['ids']))} tokens compared)")
        else:
            print(f"split at token {k}: reference gap {R['gaps'][k]:.4f} -> {'near-tie' if R['gaps'][k] < 0.1 else 'genuine'}")
        return
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.hf, "tokenizer.json"))
    t0 = time.time()
    m = Qwen3(a.hf)
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    runs = []
    for i, p in enumerate(PROMPTS):
        pr = chat(tok, p)
        t0 = time.time()
        ids, gaps = m.generate(pr, a.n)
        print(f"prompt {i} ({len(pr)} tokens): {len(ids)} tokens in {time.time() - t0:.0f} s, min gap {min(gaps):.4f}\n  {tok.decode(ids)[:300]!r}", flush=True)
        runs.append(dict(prompt=p, prompt_ids=pr, ids=ids, gaps=gaps))
    if a.out:
        json.dump(dict(model="Qwen/Qwen3-1.7B BF16 (official safetensors)", ref="fp32 numpy", runs=runs), open(a.out, "w"))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
