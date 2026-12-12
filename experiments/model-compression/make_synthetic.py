#!/usr/bin/env python3
"""Tiny random GPT-Neo checkpoint (safetensors + config) for testing the ladder offline."""
import json
import os
import sys

import numpy as np
from safetensors.numpy import save_file


def make(out, hidden=128, layers=2, heads=4, vocab=512, window=8, inner=None, seed=0, max_pos=128):
    rng = np.random.default_rng(seed)
    inner = inner or 4 * hidden
    st = {"transformer.wte.weight": rng.standard_normal((vocab, hidden)) * 0.5,
          "transformer.wpe.weight": rng.standard_normal((max_pos, hidden)) * 0.1,
          "transformer.ln_f.weight": 1 + 0.1 * rng.standard_normal(hidden),
          "transformer.ln_f.bias": 0.1 * rng.standard_normal(hidden)}
    for i in range(layers):
        p = f"transformer.h.{i}."
        for n in ("ln_1", "ln_2"):
            st[p + n + ".weight"] = 1 + 0.1 * rng.standard_normal(hidden)
            st[p + n + ".bias"] = 0.1 * rng.standard_normal(hidden)
        for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
            st[p + f"attn.attention.{n}.weight"] = rng.standard_normal((hidden, hidden)) / np.sqrt(hidden)
        st[p + "attn.attention.out_proj.bias"] = 0.02 * rng.standard_normal(hidden)
        st[p + "mlp.c_fc.weight"] = rng.standard_normal((inner, hidden)) / np.sqrt(hidden)
        st[p + "mlp.c_fc.bias"] = 0.02 * rng.standard_normal(inner)
        st[p + "mlp.c_proj.weight"] = rng.standard_normal((hidden, inner)) / np.sqrt(inner)
        st[p + "mlp.c_proj.bias"] = 0.02 * rng.standard_normal(hidden)
    st = {k: v.astype(np.float32) for k, v in st.items()}
    st["lm_head.weight"] = st["transformer.wte.weight"].copy()  # tied, stored twice like HF files
    os.makedirs(out, exist_ok=True)
    save_file(st, os.path.join(out, "model.safetensors"))
    cfg = {"hidden_size": hidden, "num_layers": layers, "num_heads": heads, "vocab_size": vocab,
           "window_size": window, "max_position_embeddings": max_pos, "layer_norm_epsilon": 1e-5,
           "attention_types": [[["global", "local"], layers // 2]], "intermediate_size": None}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f)


if __name__ == "__main__":
    make(sys.argv[1])
