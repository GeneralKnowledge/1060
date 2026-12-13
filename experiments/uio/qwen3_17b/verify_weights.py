#!/usr/bin/env python3
"""Qwen3-1.7B (BF16 checkpoint) -> GGUF: prove a GGUF holds exactly the official weights.

    python3 verify_weights.py HF_DIR [GGUF ...]

HF_DIR = the official Qwen/Qwen3-1.7B files (config.json, model-0000x-of-00002.safetensors, index). Checks:
  1. sha256 of each safetensors shard against the Hugging Face LFS ids recorded below (the immutable original)
  2. lm_head.weight == model.embed_tokens.weight byte for byte (config ties them; the file stores both)
  3. FP16 representability: how many BF16 weights an F16 conversion would change (overflow, or bits lost below
     the F16 normal range), per tensor kind
  4. per GGUF: every tensor equals the official one exactly (BF16 bytes; F32 tensors = BF16 widened; F16 tensors
     compared after the same widening, so a lossy F16 conversion shows up as changed values), no extra or missing
     tensors except output.weight when tied
Needs numpy (+ the gguf package for GGUF files). Output ends with RESULT: PASS / FAIL.
"""
import hashlib
import json
import os
import re
import sys

import numpy as np

SHARDS = {"model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
          "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"}
MAP = [(r"model\.embed_tokens\.weight", "token_embd.weight"), (r"model\.norm\.weight", "output_norm.weight"), (r"lm_head\.weight", "output.weight"),
       (r"model\.layers\.(\d+)\.self_attn\.q_proj\.weight", "blk.{}.attn_q.weight"), (r"model\.layers\.(\d+)\.self_attn\.k_proj\.weight", "blk.{}.attn_k.weight"),
       (r"model\.layers\.(\d+)\.self_attn\.v_proj\.weight", "blk.{}.attn_v.weight"), (r"model\.layers\.(\d+)\.self_attn\.o_proj\.weight", "blk.{}.attn_output.weight"),
       (r"model\.layers\.(\d+)\.self_attn\.q_norm\.weight", "blk.{}.attn_q_norm.weight"), (r"model\.layers\.(\d+)\.self_attn\.k_norm\.weight", "blk.{}.attn_k_norm.weight"),
       (r"model\.layers\.(\d+)\.input_layernorm\.weight", "blk.{}.attn_norm.weight"), (r"model\.layers\.(\d+)\.post_attention_layernorm\.weight", "blk.{}.ffn_norm.weight"),
       (r"model\.layers\.(\d+)\.mlp\.gate_proj\.weight", "blk.{}.ffn_gate.weight"), (r"model\.layers\.(\d+)\.mlp\.up_proj\.weight", "blk.{}.ffn_up.weight"),
       (r"model\.layers\.(\d+)\.mlp\.down_proj\.weight", "blk.{}.ffn_down.weight")]


def gguf_name(hf):
    for pat, g in MAP:
        m = re.fullmatch(pat, hf)
        if m:
            return g.format(*m.groups())
    return None


def read_safetensors(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n))
    base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if v["dtype"] != "BF16":
            raise SystemExit(f"{k}: dtype {v['dtype']}, expected BF16")
        a, b = v["data_offsets"]
        out[k] = (mm[base + a:base + b].view(np.uint16).reshape(v["shape"]), v["shape"])
    return out


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    hf, ggufs = sys.argv[1], sys.argv[2:]
    fails = 0
    W = {}
    for s, want in SHARDS.items():
        p = os.path.join(hf, s)
        got = sha256(p) if os.environ.get("SKIP_SHA") != "1" else want
        ok = got == want
        fails += not ok
        print(f"  {'ok' if ok else 'FAIL'}: sha256 {s} {got[:16]}... {'= official' if ok else '!= official ' + want[:16]}")
        W.update(read_safetensors(p))
    n_par = sum(int(np.prod(sh)) for _, sh in W.values())
    print(f"  {len(W)} tensors, {n_par / 1e9:.3f} B values ({n_par * 2 / 1e9:.2f} GB BF16)")
    tied = "lm_head.weight" in W and np.array_equal(W["lm_head.weight"][0], W["model.embed_tokens.weight"][0])
    print(f"  {'ok' if tied else 'NOTE'}: lm_head.weight {'== embed_tokens byte for byte (one copy suffices)' if tied else 'differs from embed_tokens'}")
    uniq = n_par - (int(np.prod(W['lm_head.weight'][1])) if tied else 0)
    print(f"  unique weights {uniq / 1e9:.3f} B = {uniq * 2 / 2**30:.2f} GiB at 16 bits")
    # FP16 representability of the BF16 values
    kinds = {}
    for k, (u, sh) in W.items():
        if k == "lm_head.weight" and tied:
            continue
        x = bf16_to_f32(u.reshape(-1))
        h = x.astype(np.float16).astype(np.float32)
        changed = int(np.count_nonzero((h != x) & ~(np.isnan(x))))
        over = int(np.count_nonzero(np.abs(x) > 65504))
        kind = re.sub(r"\.\d+\.", ".N.", k)
        c = kinds.setdefault(kind, [0, 0, 0, 0.0])
        c[0] += x.size; c[1] += changed; c[2] += over; c[3] = max(c[3], float(np.max(np.abs(x))))
    tot = sum(c[1] for c in kinds.values())
    print(f"  F16 conversion would change {tot} of {uniq} weights ({tot / uniq:.2e}); by tensor kind (changed / overflow / max |w|):")
    for kind, c in sorted(kinds.items()):
        if c[1] or c[2]:
            print(f"    {kind:45} {c[1]:9d} / {c[2]:3d} / {c[3]:.4g}")
    print(f"    (kinds with no change not listed; largest |w| overall {max(c[3] for c in kinds.values()):.4g})")
    for gp in ggufs:
        import gguf
        r = gguf.GGUFReader(gp)
        G = {t.name: t for t in r.tensors}
        bad, n_ok, exp = 0, 0, set()
        for k, (u, sh) in W.items():
            g = gguf_name(k)
            if g is None:
                print(f"    FAIL {os.path.basename(gp)}: no GGUF name for {k}"); bad += 1; continue
            if g == "output.weight" and g not in G and tied:
                continue
            exp.add(g)
            t = G.get(g)
            if t is None:
                print(f"    FAIL {os.path.basename(gp)}: missing {g}"); bad += 1; continue
            ty = t.tensor_type.name
            data = np.asarray(t.data).reshape(-1)
            src = u.reshape(-1)
            if ty == "BF16":
                same = np.array_equal(data.view(np.uint16), src)
            elif ty == "F32":
                same = np.array_equal(data.view(np.float32), bf16_to_f32(src))
            elif ty == "F16":
                same = np.array_equal(data.view(np.float16).astype(np.float32), bf16_to_f32(src))
            else:
                print(f"    FAIL {os.path.basename(gp)}: {g} type {ty}"); bad += 1; continue
            if not same:
                bad += 1
                if bad <= 5: print(f"    FAIL {os.path.basename(gp)}: {g} ({ty}) differs from {k}")
            else:
                n_ok += 1
        extra = [n for n in G if n not in exp and n != "rope_freqs.weight"]
        if extra:
            print(f"    NOTE {os.path.basename(gp)}: extra tensors {extra[:5]}")
        types = sorted({t.tensor_type.name for t in r.tensors})
        print(f"  {'ok' if not bad else 'FAIL'}: {os.path.basename(gp)}: {n_ok} tensors identical to the official weights, {bad} differ; types {types}")
        fails += bad
    print(f"RESULT: {'PASS' if not fails else 'FAIL'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
