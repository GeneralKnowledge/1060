#!/usr/bin/env python3
"""Will a model fit entirely in the GTX 1060's VRAM on the no-CUDA engine? (27B question, stage 3 input)

Reads only the GGUF header (works for Prism's PTQ1_0/PQ2_0 types: tensor sizes come from offset
deltas, so the block format need not be known). Prints the bytes per tensor group and a VRAM budget
for a few context sizes, with the token embedding in VRAM or in host RAM (the CPU looks up one row
per token and sends it: ~10-20 KB per token over PCIe).

    python3 vram_budget.py MODEL.gguf [--vram-mib 6144] [--reserve-mib 200] [--json out.json]

Engine assumptions (bonsai_pascal.c as of PR 21): KV cache fp32 (4 B), DeltaNet state fp32
NVH x 128 x 128 per recurrent layer, conv state 3 x CC fp32, each matrix allocation rounded up to
2 MiB (qs) and 4 KiB (scales), 4 MiB pushbuffer + QMD pool + local memory. --kv-bytes 2 / 1 shows fp16 / q8.
"""
import argparse
import json
import os
import struct
import sys

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_header(path):
    f = open(path, "rb")

    def rd(fmt):
        n = struct.calcsize(fmt)
        return struct.unpack("<" + fmt, f.read(n))[0]

    def rstr():
        return f.read(rd("Q")).decode("utf-8", "replace")

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            et, n = rd("I"), rd("Q")
            if et in SCALAR and n > 64:
                f.seek(n * struct.calcsize(SCALAR[et]), 1)
                return f"[{n} x type{et}]"
            return [rval(et) for _ in range(n)]
        return rd(SCALAR[t])

    assert f.read(4) == b"GGUF", "not a GGUF"
    rd("I")
    nt, nkv = rd("Q"), rd("Q")
    meta = {}
    for _ in range(nkv):
        k = rstr()
        meta[k] = rval(rd("I"))
    tensors = []
    for _ in range(nt):
        name = rstr()
        nd = rd("I")
        ne = [rd("Q") for _ in range(nd)]
        typ, off = rd("I"), rd("Q")
        tensors.append({"name": name, "ne": ne, "type": typ, "off": off})
    align = meta.get("general.alignment", 32)
    data = (f.tell() + align - 1) // align * align
    size = os.path.getsize(path)
    tensors.sort(key=lambda t: t["off"])
    for i, t in enumerate(tensors):
        end = tensors[i + 1]["off"] if i + 1 < len(tensors) else size - data
        t["bytes"] = end - t["off"]
    return meta, tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--vram-mib", type=float, default=6144)
    ap.add_argument("--reserve-mib", type=float, default=200,
                    help="driver/RM reserve + channel/GPFIFO/BAR1 staging; measure with nvidia-smi on an idle GPU")
    ap.add_argument("--kv-bytes", type=int, default=4)
    ap.add_argument("--json")
    ap.add_argument("--list", action="store_true", help="print metadata and the tensors of layers 0-3 + non-layer tensors, then exit")
    a = ap.parse_args()
    meta, ts = read_header(a.gguf)
    if a.list:
        for k, v in sorted(meta.items()):
            if k.startswith("tokenizer.ggml.") and isinstance(v, (list, str)) and len(str(v)) > 80:
                v = str(v)[:80] + "..."
            print(f"  {k} = {v}")
        for t in sorted(ts, key=lambda t: t["name"]):
            m = __import__("re").match(r"blk\.(\d+)\.", t["name"])
            if not m or int(m.group(1)) < 4 or int(m.group(1)) >= meta.get(meta.get("general.architecture", "") + ".block_count", 999):
                print(f"  {t['name']:40s} type {t['type']:3d} ne {t['ne']} bytes {t['bytes']}")
        return 0
    arch = meta.get("general.architecture", "?")

    def h(k, d=0):
        return meta.get(f"{arch}.{k}", d)

    L, KV, HD = h("block_count"), h("attention.head_count_kv"), h("attention.key_length", 256)
    FAI = h("full_attention_interval", 4)
    NVH, DIN, DST = h("ssm.time_step_rank"), h("ssm.inner_size"), h("ssm.state_size", 128)
    NKH = h("ssm.group_count")
    n_attn = sum(1 for l in range(L) if (l + 1) % FAI == 0) if FAI else L
    n_rec = L - n_attn
    CC = DIN + 2 * NKH * DST if DIN else 0
    groups = {}
    mats = 0
    pad = 0
    for t in ts:
        n = t["name"]
        g = ("token_embd" if n.startswith("token_embd") else "output" if n.startswith("output.") else
             "mtp/nextn" if ("nextn" in n or n.startswith(f"blk.{L}.")) else "layers" if n.startswith("blk.") else "other")
        groups[g] = groups.get(g, 0) + t["bytes"]
        if len(t["ne"]) == 2 and t["ne"][1] > 1 and g in ("layers", "output", "token_embd"):
            mats += 1
            pad += (-t["bytes"]) % (2 << 20)   # engine rounds each qs allocation up to 2 MiB
    MiB = 1 << 20
    rec_state = n_rec * (NVH * 128 * 128 * 4 + 3 * CC * 4)
    fixed = 4 * MiB + 2 * MiB + 16 * MiB   # pushbuffer, QMD pool, local memory (approx.)
    out = {"file": a.gguf, "arch": arch, "layers": L, "attention_layers": n_attn, "recurrent_layers": n_rec,
           "groups_mib": {k: round(v / MiB, 1) for k, v in groups.items()},
           "types": sorted({t["type"] for t in ts}), "matrices": mats, "alloc_padding_mib_2mib_rounding": round(pad / MiB, 1),
           "recurrent_state_mib": round(rec_state / MiB, 1), "budget": []}
    weights_all = sum(v for k, v in groups.items() if k != "mtp/nextn")
    print(f"{os.path.basename(a.gguf)}: arch {arch}, {L} layers ({n_attn} attention, {n_rec} DeltaNet), types {out['types']}")
    for k, v in groups.items():
        print(f"  {k:12s} {v / MiB:9.1f} MiB")
    print(f"  recurrent state {rec_state / MiB:.1f} MiB; 2 MiB rounding of {mats} matrices wastes up to {pad / MiB:.0f} MiB")
    avail = a.vram_mib - a.reserve_mib
    print(f"\nVRAM {a.vram_mib:.0f} MiB - reserve {a.reserve_mib:.0f} = {avail:.0f} MiB usable; KV {a.kv_bytes} B/elem")
    print(f"{'ctx':>6} {'embd in':>8} {'weights':>8} {'KV':>7} {'state':>6} {'pad':>5} {'total':>7} {'free':>7}")
    for ctx in (1024, 2048, 4096, 8192):
        kv = n_attn * 2 * ctx * KV * HD * a.kv_bytes
        for emb_vram in (True, False):
            for packed in (False, True):
                w = weights_all - (0 if emb_vram else groups.get("token_embd", 0))
                tot = w + kv + rec_state + fixed + (0 if packed else pad)
                free = avail * MiB - tot
                row = {"ctx": ctx, "embedding": "vram" if emb_vram else "ram", "packed_alloc": packed,
                       "total_mib": round(tot / MiB), "free_mib": round(free / MiB), "fits": free > 0}
                out["budget"].append(row)
                print(f"{ctx:6d} {'VRAM' if emb_vram else 'RAM':>8} {w / MiB:8.0f} {kv / MiB:7.0f} {rec_state / MiB:6.0f} "
                      f"{0 if packed else pad / MiB:5.0f} {tot / MiB:7.0f} {free / MiB:+7.0f} {'fits' if free > 0 else 'NO'}"
                      f"{' (packed allocs)' if packed else ''}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
