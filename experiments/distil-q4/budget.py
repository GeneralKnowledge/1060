#!/usr/bin/env python3
"""R1 parameter and weight-payload budgets for Qwen4 -> Bonsai students.

Reads tensor shapes taken from the safetensors headers of the real checkpoints
(shapes/*.json, made by fetch_shapes.py with HTTP range reads only) and
  1. groups each checkpoint's parameters (embedding, DeltaNet, attention, FFN,
     routed experts, n-gram table, hyper-connections, MTP),
  2. builds candidate student designs from the same per-layer formulas and
     checks the formulas reproduce the real Qwen3.5-2B/4B/9B counts,
  3. prints the packed weight payload at PTQ1_0 (1.75 bpw, 28 B per 128
     weights incl. the fp16 group scale) for the ternary body, with the
     embedding/head budgeted separately (Q8_0 = 8.5 bpw, PTQ1_0 = 1.75 bpw).

No network, no GPU.  python3 budget.py [--json]
"""
import json
import math
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PTQ1_BPW = 28 * 8 / 128  # 1.75, PrismML PTQ1_0 incl. fp16 scale per 128
Q8_BPW = 8.5


def load(name):
    with open(os.path.join(HERE, "shapes", name + ".json")) as f:
        return json.load(f)


def group(shapes):
    c = Counter()
    for k, v in shapes.items():
        if k == "__ngram_shards__":
            c["ngram_table"] += v[0] * v[1] * v[2]
            continue
        n = math.prod(v)
        if k.startswith("mtp"):
            c["mtp"] += n
        elif "ple." in k:
            c["ngram_proj"] += n
        elif "hyper_connection" in k:
            c["hyper_conn"] += n
        elif "embed_tokens" in k:
            c["embed"] += n
        elif "lm_head" in k:
            c["lm_head"] += n
        elif ".mlp.experts." in k:
            c["routed_experts"] += n
        elif "shared_expert" in k:
            c["shared_expert"] += n
        elif ".mlp.gate." in k:
            c["router"] += n
        elif "linear_attn" in k and n >= 65536:
            c["deltanet"] += n
        elif "self_attn" in k and "indexer" in k:
            c["sparse_indexer"] += n
        elif "self_attn" in k and n >= 65536:
            c["attention"] += n
        elif ".mlp." in k and n >= 65536:
            c["ffn"] += n
        else:
            c["small_fp"] += n
    return c


# Per-layer formulas, Qwen3.5 hybrid layout: 3 Gated DeltaNet layers then 1
# gated full-attention layer, repeated (full_attention_interval = 4).
def deltanet_params(h, key_heads=16, value_heads=32, head_k=128, head_v=128):
    qkv = (2 * key_heads * head_k + value_heads * head_v) * h
    z = value_heads * head_v * h
    ab = 2 * value_heads * h
    out = h * value_heads * head_v
    return qkv + z + ab + out


def attention_params(h, heads=16, kv_heads=4, head_dim=256):
    q = 2 * heads * head_dim * h  # query + output gate
    kv = 2 * kv_heads * head_dim * h
    o = h * heads * head_dim
    return q + kv + o


def dense_design(name, h, layers, inter, vocab=248320, tied=True, kv_heads=4,
                 heads=16, value_heads=32, note=""):
    n_attn = layers // 4
    n_dn = layers - n_attn
    dn = n_dn * deltanet_params(h, value_heads=value_heads)
    at = n_attn * attention_params(h, heads=heads, kv_heads=kv_heads)
    ffn = layers * 3 * h * inter
    emb = vocab * h
    head = 0 if tied else vocab * h
    return dict(name=name, hidden=h, layers=layers, ffn_inter=inter,
                deltanet=dn, attention=at, ffn=ffn, embed=emb, lm_head=head,
                body=dn + at + ffn, note=note)


def payload_gb(d, emb_bpw):
    body = d["body"] * PTQ1_BPW / 8
    emb = (d["embed"] + d["lm_head"]) * emb_bpw / 8
    return body / 1e9, emb / 1e9


def main():
    real = {}
    for name in ["Qwen_Qwen3.5-2B", "Qwen_Qwen3.5-4B", "Qwen_Qwen3.5-9B",
                 "Qwen_Qwen4-35B-A3B"]:
        real[name] = group(load(name))

    designs = [
        dense_design("Qwen3.5-2B shape (Bonsai-2-2B)", 2048, 24, 6144,
                     heads=8, kv_heads=2, value_heads=16),
        dense_design("Qwen3.5-4B shape (Bonsai-2-4B)", 2560, 32, 9216),
        dense_design("Qwen3.5-9B shape (Bonsai-2-9B)", 4096, 32, 12288,
                     tied=False),
        # Qwen4 backbone with the 256 routed experts replaced by one dense
        # SwiGLU FFN of 17 x 512 = 8704 (16 most-used experts + the shared
        # expert, concatenated as the initialisation).  Keeps Qwen4's own
        # DeltaNet/attention weights (2 KV heads), drops the n-gram table and
        # the MTP layer; the 4 hyper-connection streams are counted apart.
        dense_design("Qwen4 expert-merged dense (A-lite)", 2048, 40, 8704,
                     tied=False, kv_heads=2,
                     note="+ hyper-connections, keeps Qwen4 attention/DeltaNet"),
    ]
    checks = {
        "Qwen3.5-2B shape (Bonsai-2-2B)": "Qwen_Qwen3.5-2B",
        "Qwen3.5-4B shape (Bonsai-2-4B)": "Qwen_Qwen3.5-4B",
        "Qwen3.5-9B shape (Bonsai-2-9B)": "Qwen_Qwen3.5-9B",
    }
    q4 = real["Qwen_Qwen4-35B-A3B"]

    if "--json" in sys.argv:
        json.dump(dict(real={k: dict(v) for k, v in real.items()},
                       designs=designs), sys.stdout, indent=1)
        return

    print("## Real checkpoints (text model; vision/audio excluded), billions\n")
    keys = ["embed", "lm_head", "deltanet", "attention", "sparse_indexer",
            "ffn", "shared_expert", "routed_experts", "router", "hyper_conn",
            "ngram_proj", "ngram_table", "mtp", "small_fp"]
    print("| group | " + " | ".join(n.replace("Qwen_", "") for n in real) + " |")
    print("|---|" + "---|" * len(real))
    for k in keys:
        if any(real[n].get(k) for n in real):
            print(f"| {k} | " + " | ".join(
                f"{real[n].get(k, 0) / 1e9:.3f}" for n in real) + " |")
    print("| total | " + " | ".join(
        f"{sum(real[n].values()) / 1e9:.3f}" for n in real) + " |")
    active = (q4["deltanet"] + q4["attention"] + q4["sparse_indexer"]
              + q4["shared_expert"] + q4["routed_experts"] * 8 / 256
              + q4["hyper_conn"] + q4["ngram_proj"] + q4["router"])
    print(f"\nQwen4 active per token (no embed/head/table/MTP): "
          f"{active / 1e9:.2f} B")

    print("\n## Formula check against real checkpoints\n")
    for d in designs:
        r = checks.get(d["name"])
        if not r:
            continue
        rb = real[r]["deltanet"] + real[r]["attention"] + real[r]["ffn"]
        print(f"- {d['name']}: formula body {d['body'] / 1e9:.4f} B, "
              f"real {rb / 1e9:.4f} B, diff {(d['body'] - rb) / rb:+.4%}")

    print("\n## Student designs: params and weight payload\n")
    print("| design | body B | embed+head B | body @PTQ1_0 GB | "
          "embed @Q8_0 GB | embed @PTQ1_0 GB | note |")
    print("|---|---|---|---|---|---|---|")
    for d in designs:
        b, eq8 = payload_gb(d, Q8_BPW)
        _, ep = payload_gb(d, PTQ1_BPW)
        hc = ""
        if "Qwen4" in d["name"]:
            hc = f" (+{q4['hyper_conn'] / 1e9:.2f} B hyper-conn fp16)"
        print(f"| {d['name']} | {d['body'] / 1e9:.2f}{hc} | "
              f"{(d['embed'] + d['lm_head']) / 1e9:.2f} | {b:.2f} | {eq8:.2f} | "
              f"{ep:.2f} | {d['note']} |")
    print("\nMeasured PrismML PTQ1_0 GGUF files for reference: Bonsai-2-4B "
          "0.950 GB, Bonsai-2-9B 1.997 GB (HF file sizes, 2026-12-15).")


if __name__ == "__main__":
    main()
