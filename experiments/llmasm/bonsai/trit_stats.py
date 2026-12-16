#!/usr/bin/env python3
"""How compressible are the 27B's PTQ1_0 ternary weights beyond their fixed 5-trits-per-byte packing?
(user idea 2026-12-06: blockwise entropy coding / ANS / run-lengths to fit more in VRAM.)

For a few layers (+ the head), decodes every PTQ1_0 block to its 128 trits (natural order) and reports:
  - the share of -1 / 0 / +1, and the order-0 entropy H (bits per weight) of that distribution;
  - the adaptive per-block cost: each 128-block coded with its OWN counts (cost = 128 * H_block + a
    header of ~log2 of the possible count pairs), i.e. what a per-block ANS/Huffman could reach at best;
  - the share of all-zero runs (>= 8) for run-length coding;
  - bytes now (28 B per block = 1.75 bpw incl. the fp16 scale) vs those bounds, scaled to the whole model.
CPU only, NumPy, a minute or two.

    python3 trit_stats.py MODEL.gguf [--layers all] [--max-blocks 60000]

Per tensor (every layer by default, sampled evenly), then summaries per tensor TYPE and per LAYER, and the
whole-model estimate with the overheads a GPU-decodable entropy format would carry: a per-block header
(the block's counts, ~12.3 bits), an offset index (4 bytes per 16 blocks, for random access) and the
unchanged fp16 scale. "decode us" is each tensor type's measured share of a decode token (K2 profile is
by kernel, so this column is the type's bytes x the 111 GB/s mat-vec rate).
"""
import argparse, math, os, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "mtp27"))
from graft_gguf import Reader   # noqa: E402

def dec_tables():
    d5 = np.zeros((256, 5), np.uint8); d4 = np.zeros((256, 4), np.uint8)
    for b in range(256):
        v = b
        for s in range(5):
            v *= 3; d5[b, s] = v >> 8; v &= 0xff
        v = b
        for s in range(4):
            v *= 3; d4[b, s] = v >> 8; v &= 0xff
    return d5, d4

def trits(blocks, d5, d4):   # blocks [n, 28] uint8 -> [n, 128] trits 0/1/2 (natural element order)
    n = blocks.shape[0]; t = np.empty((n, 128), np.uint8)
    a = d5[blocks[:, :16]]            # [n, 16, 5]: byte j, step s -> position s*16 + j
    t[:, :80] = a.transpose(0, 2, 1).reshape(n, 80)
    b = d5[blocks[:, 16:24]]          # [n, 8, 5] -> 80 + s*8 + j
    t[:, 80:120] = b.transpose(0, 2, 1).reshape(n, 40)
    c = d4[blocks[:, 24:26]]          # [n, 2, 4] -> 120 + 2s + k
    t[:, 120:] = c.transpose(0, 2, 1).reshape(n, 8)
    return t

def H(p):
    p = p[p > 0]; return float(-(p * np.log2(p)).sum())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("gguf"); ap.add_argument("--layers", default="all")
    ap.add_argument("--max-blocks", type=int, default=60000, help="per tensor (sampled evenly)")
    a = ap.parse_args()
    R = Reader(a.gguf); d5, d4 = dec_tables()
    lay = set(range(1000)) if a.layers == "all" else {int(x) for x in a.layers.split(",")}
    by_type, by_layer = {}, {}   # name -> [counts(3), sum block bits, blocks, real blocks (bytes)]
    def acc(d, k, cnt3, bb, n, nreal):
        e = d.setdefault(k, [np.zeros(3), 0.0, 0, 0]); e[0] += cnt3; e[1] += bb; e[2] += n; e[3] += nreal
    tot_model = sum(t["ne"][1] * t["ne"][0] // 128 for t in R.tensors if t["type"] == 143 and t["name"] != "token_embd.weight")
    hdr_bits = math.log2(129 * 130 / 2)   # (n0, n+) counts of a 128-block
    agg = np.zeros(3); agg_blk = 0.0; nblk = 0; runs8 = 0
    print(f"{'tensor':34s} {'-1':>6s} {'0':>6s} {'+1':>6s} {'H bpw':>6s} {'blkH bpw':>8s} {'zero-runs>=8':>12s}")
    for t in R.tensors:
        m = re.match(r"blk\.(\d+)\.", t["name"])
        if t["type"] != 143 or not ((m and int(m.group(1)) in lay) or t["name"] == "output.weight"): continue
        nb = t["ne"][1] * t["ne"][0] // 128
        raw = np.frombuffer(R.m, np.uint8, count=nb * 28, offset=R.data + t["off"]).reshape(nb, 28)
        if nb > a.max_blocks: raw = raw[np.linspace(0, nb - 1, a.max_blocks).astype(np.int64)]
        tr = trits(np.ascontiguousarray(raw), d5, d4)
        cnt = np.stack([(tr == v).sum(1) for v in range(3)], 1).astype(np.float64)   # per block
        p = cnt.sum(0) / cnt.sum()
        pb = cnt / 128.0
        with np.errstate(divide="ignore", invalid="ignore"):
            hb = -(np.where(pb > 0, pb * np.log2(pb), 0)).sum(1)
        blk_bits = (128 * hb + hdr_bits).mean() / 128
        z = (tr == 1)   # trit 1 = weight 0
        zr = 0
        for k in range(0, 128, 8): zr += int(z[:, k:k + 8].all(1).sum())
        zfrac = zr * 8 / tr.size
        if a.layers != "all" or (m and int(m.group(1)) in (0, 3, 31, 63)) or not m:
            print(f"{t['name']:34s} {p[0]:6.3f} {p[1]:6.3f} {p[2]:6.3f} {H(p):6.3f} {blk_bits:8.3f} {zfrac:12.3f}")
        ty = re.sub(r"^blk\.\d+\.", "", t["name"]); bb = float((128 * hb + hdr_bits).sum())
        acc(by_type, ty, cnt.sum(0), bb, tr.shape[0], nb)
        if m: acc(by_layer, int(m.group(1)), cnt.sum(0), bb, tr.shape[0], nb)
        agg += cnt.sum(0); agg_blk += (128 * hb + hdr_bits).sum(); nblk += tr.shape[0]; runs8 += zr * 8
    if not nblk: print("no PTQ1_0 tensors matched"); return 1
    idx = 32 / 16 / 128   # offset index: 4 bytes per 16 blocks, per weight
    def line(k, e):
        p = e[0] / e[0].sum(); hb = e[1] / e[2] / 128
        mb_now = e[3] * 28 / 1e6; mb_new = e[3] * 128 * (hb + idx + 16 / 128) / 8 / 1e6
        return (f"{str(k):30s} {p[0]:6.3f} {p[1]:6.3f} {p[2]:6.3f} {H(p):6.3f} {hb:7.3f}   {mb_now:8.1f} MB -> {mb_new:8.1f} MB ({mb_new - mb_now:+7.1f})"
                f"   decode {mb_now / 111e3 * 1e6:7.0f} us/token")
    hdr = f"{'':30s} {'-1':>6s} {'0':>6s} {'+1':>6s} {'H':>6s} {'blkH':>7s}   {'PTQ1_0 now':>11s}    {'entropy-coded bound (hdr+index+scale)':>s}"
    print("\nPER TENSOR TYPE (all sampled layers; sizes scaled to all blocks of the type)"); print(hdr)
    for k in sorted(by_type, key=lambda k: -by_type[k][3]): print(line(k, by_type[k]))
    print("\nPER LAYER"); print(hdr)
    for k in sorted(by_layer): print(line(f"layer {k}", by_layer[k]))
    p = agg / agg.sum(); h = H(p); hb = agg_blk / nblk / 128
    now = 28 * 8 / 128; scale = 16 / 128
    print(f"\nALL sampled: -1 {p[0]:.3f}  0 {p[1]:.3f}  +1 {p[2]:.3f}; order-0 entropy {h:.3f} bits/weight (log2 3 = 1.585), "
          f"per-block adaptive {hb:.3f}; aligned zero runs of 8: {runs8 / (nblk * 128):.3f} of weights")
    for name, bpw in (("now (PTQ1_0)", now), ("ideal 1.585 + scale", math.log2(3) + scale), ("order-0 entropy + scale", h + scale),
                      ("per-block entropy + scale", hb + scale), ("per-block + index + scale", hb + idx + scale)):
        gb = tot_model * 128 * bpw / 8 / 1e9
        print(f"  {name:28s} {bpw:5.3f} bpw -> matrices {gb:5.2f} GB ({(gb - tot_model * 128 * now / 8 / 1e9) * 1e3:+6.0f} MB vs now)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
