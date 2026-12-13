#!/usr/bin/env python3
"""Tensor allocation of a GGUF (local path or https URL) from its header only.

For a URL it fetches the header with HTTP range requests (a few MB), never the weights.
Prints bytes and bits per weight per tensor group (experts, shared expert, attention, DeltaNet/SSM,
embeddings, per-layer table, output, norms) and GGUF type, plus a per-layer type map of the experts.

    python3 gguf_layout.py URL_or_path [--json out.json] [--name label]
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys

TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
              11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
              18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8",
              25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0",
              39: "MXFP4", 42: "Q2_0", 143: "PTQ1_0"}
# (block weights, block bytes)
BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
         10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66),
         17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
         23: (256, 136), 29: (256, 56), 34: (256, 54), 35: (256, 66), 39: (32, 17), 42: (64, 18), 143: (128, 28)}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Src:
    def __init__(self, where: str):
        self.where, self.buf = where, b""

    def need(self, end: int) -> None:
        while len(self.buf) < end:
            want = max(end, len(self.buf) * 2, 4 << 20)
            if self.where.startswith("http"):
                r = subprocess.run(["curl", "-sfL", "-r", f"{len(self.buf)}-{want - 1}", self.where],
                                   capture_output=True, check=True)
                if not r.stdout:
                    raise EOFError("no more data")
                self.buf += r.stdout
            else:
                with open(self.where, "rb") as f:
                    f.seek(len(self.buf))
                    chunk = f.read(want - len(self.buf))
                if not chunk:
                    raise EOFError("end of file")
                self.buf += chunk


def parse(where: str) -> tuple[dict, list[dict]]:
    s = Src(where)
    pos = 0

    def rd(n):
        nonlocal pos
        s.need(pos + n)
        b = s.buf[pos:pos + n]
        pos += n
        return b

    def rstr():
        (n,) = struct.unpack("<Q", rd(8))
        return rd(n).decode("utf-8", "replace")

    def value(vt):
        if vt in SCALAR:
            f = SCALAR[vt]
            return struct.unpack(f, rd(struct.calcsize(f)))[0]
        if vt == 8:
            return rstr()
        if vt == 9:
            et, n = struct.unpack("<IQ", rd(12))
            vals = [value(et) for _ in range(n)] if (et not in SCALAR or n <= 64) else (rd(struct.calcsize(SCALAR[et]) * n) and None)
            return vals if vals is not None and n <= 64 else f"<array {n}>"
        raise ValueError(vt)

    if rd(4) != b"GGUF":
        raise ValueError("not GGUF")
    _ver, nt, nkv = struct.unpack("<IQQ", rd(20))
    kv = {}
    for _ in range(nkv):
        k = rstr()
        (vt,) = struct.unpack("<I", rd(4))
        kv[k] = value(vt)
    ts = []
    for _ in range(nt):
        name = rstr()
        (nd,) = struct.unpack("<I", rd(4))
        dims = list(struct.unpack(f"<{nd}Q", rd(8 * nd)))
        ty, off = struct.unpack("<IQ", rd(12))
        n = 1
        for d in dims:
            n *= d
        bw, bb = BLOCK.get(ty, (0, 0))
        ts.append({"name": name, "dims": dims, "type": ty, "tname": TYPE_NAMES.get(ty, str(ty)), "weights": n,
                   "bytes": n // bw * bb if bw else None, "offset": off})
    align = int(kv.get("general.alignment", 32))
    data_start = (pos + align - 1) // align * align
    for t in ts:
        t["abs_offset"] = data_start + t["offset"]
    return kv, ts


def group(name: str) -> str:
    if "per_layer_token_embd" in name or "engram" in name:
        return "per-layer table (engram/PLE)"
    if name.startswith("token_embd"):
        return "token embedding"
    if name.startswith("output.") or name == "output.weight":
        return "output head"
    if "norm" in name or name.endswith(".bias"):
        return "norms/bias"
    if re.search(r"_exps\b|_exps\.", name):
        return "routed experts"
    if re.search(r"_shexp|shared", name):
        return "shared expert"
    if "ffn_gate_inp" in name:
        return "router"
    if re.search(r"ssm|delta|conv|attn_qkv|attn_gate|linear_attn", name):
        return "DeltaNet/SSM"
    if "attn" in name:
        return "attention"
    if "ffn" in name:
        return "dense FFN"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--json")
    ap.add_argument("--name")
    a = ap.parse_args()
    kv, ts = parse(a.src)
    label = a.name or a.src.rsplit("/", 1)[-1]
    tot_w = sum(t["weights"] for t in ts)
    tot_b = sum(t["bytes"] or 0 for t in ts)
    print(f"{label}: {len(ts)} tensors, {tot_w/1e9:.2f} G weights, {tot_b/1e9:.2f} GB, {8*tot_b/max(tot_w,1):.2f} bpw"
          f"; arch {kv.get('general.architecture')}; split {kv.get('split.no')}/{kv.get('split.count')}")
    groups: dict[str, dict] = {}
    for t in ts:
        g = groups.setdefault(group(t["name"]), {"weights": 0, "bytes": 0, "types": {}})
        g["weights"] += t["weights"]
        g["bytes"] += t["bytes"] or 0
        g["types"][t["tname"]] = g["types"].get(t["tname"], 0) + t["weights"]
    for g, v in sorted(groups.items(), key=lambda kv_: -kv_[1]["bytes"]):
        mix = ", ".join(f"{k} {100*w/v['weights']:.0f}%" for k, w in sorted(v["types"].items(), key=lambda x: -x[1]))
        print(f"  {g:28s} {v['weights']/1e9:7.3f} G w  {v['bytes']/1e9:7.3f} GB  {8*v['bytes']/max(v['weights'],1):5.2f} bpw  [{mix}]")
    # per-layer expert types (compact): layer -> gate/up/down types
    lay: dict[int, list] = {}
    for t in ts:
        m = re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps", t["name"])
        if m:
            lay.setdefault(int(m.group(1)), []).append(f"{m.group(2)}={t['tname']}")
    if lay:
        runs, prev, start = [], None, None
        for L in sorted(lay):
            sig = " ".join(sorted(lay[L]))
            if sig != prev:
                if prev is not None:
                    runs.append(f"    layers {start}-{L-1}: {prev}")
                prev, start = sig, L
        runs.append(f"    layers {start}-{max(lay)}: {prev}")
        print("  routed experts by layer:")
        print("\n".join(runs))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"label": label, "kv": {k: v for k, v in kv.items() if not isinstance(v, str) or len(v) < 200},
                       "tensors": ts, "groups": groups}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
