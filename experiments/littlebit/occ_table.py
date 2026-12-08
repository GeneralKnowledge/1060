#!/usr/bin/env python3
"""occ_table.py - ACTUAL occupancy of the decode mat-vecs per 9B tensor role, as bonsai_serve launches them
(user review 2026-12-08 10:11Z: static 128-thread audit figures are not enough).

For each weight tensor role in the model (unique (role, K, rows)), and each kernel the serve configurations use:
  threads per CTA as launched (PTQ1_0 mat-vecs 256, Q2_0 k_q2c1 128), static shared memory from the cubin PLUS the
  dynamic staging the launcher passes (k_ptq1d_*: 4*(nb*41 + ceil(nb/32)*16 + 1) B, k_ptq1v_*: 4*44*nb B, nb = K/128),
  registers from the cubin -> CTAs/SM, warps resident / 64, limiting resource, and CTAs in the grid vs 10 SMs x
  CTAs/SM (a grid smaller than one wave leaves SMs idle whatever the occupancy).

    occ_table.py MODEL.gguf bonsai_kernels.cubin [--sms 10]
"""
import argparse, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "llmasm", "bonsai"))
sys.path.insert(0, HERE)
import kernel_audit as ka  # noqa: E402
import gguf_layout as gl  # noqa: E402

# (config, kernel for a "set" mat-vec, kernel for an "add" (residual) mat-vec, threads, rows per CTA, dyn smem fn)
def dyn_d(K):
    nb = K // 128
    return 4 * (nb * 41 + (nb + 31) // 32 * 16 + 1)


def dyn_v(K):
    return 4 * 44 * (K // 128)


CONFIGS = [
    ("q2 (k_q2c1)", "k_q2c1_set", "k_q2c1_add", 128, 16, lambda K: 0),
    ("dyn r8 (default)", "k_ptq1d_r8", "k_ptq1d_add_r8", 256, 64, dyn_d),
    ("dyn r4", "k_ptq1d_r4", "k_ptq1d_add", 256, 32, dyn_d),
    ("old r4", "k_ptq1_r4", "k_ptq1_add", 256, 32, lambda K: 0),
    ("old r8", "k_ptq1_r8", "k_ptq1_add_r8", 256, 64, lambda K: 0),
    ("vec r8", "k_ptq1v_r8", "k_ptq1v_add_r8", 256, 64, dyn_v),
    ("tel r8", "k_ptq1t_r8", "k_ptq1t_add_r8", 256, 64, dyn_d),
    ("tel r1 (small)", "k_ptq1t_r1", "k_ptq1t_add_r1", 256, 8, dyn_d),
]
ADD_ROLES = ("ffn_down", "ssm_out", "attn_output")   # mat-vecs that add into the residual


def role(name):
    m = re.match(r"blk\.\d+\.(.+)\.weight$", name)
    return m[1] if m else name.replace(".weight", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("cubin"); ap.add_argument("--sms", type=int, default=10)
    a = ap.parse_args()
    ks = ka.cubin_kernels(a.cubin)
    _, ts = gl.parse(a.model)
    seen = {}
    for t in ts:
        if len(t["dims"]) != 2 or t["tname"] not in ("Q2_0", "PTQ1_0") or t["name"] == "token_embd.weight":
            continue
        key = (role(t["name"]), t["dims"][0], t["dims"][1])
        seen.setdefault(key, [0, t["name"]])[0] += 1
    print(f"{'role':16s} {'K':>6s} {'rows':>7s} {'n':>3s}  {'config':17s} {'kernel':16s} {'thr':>4s} {'regs':>4s} {'smem B':>7s} "
          f"{'CTAs/SM':>7s} {'occ':>5s} limit    {'grid':>6s} {'waves':>6s}")
    for (r, K, rows), (n, _) in sorted(seen.items(), key=lambda kv: (kv[0][0] != "output", kv[0])):
        for cfg, kset, kadd, thr, rpc, dyn in CONFIGS:
            kn = kadd if r in ADD_ROLES else kset
            if r == "output":
                kn = kset   # head: argmax variants are separate kernels with the same staging
            if kn not in ks:
                print(f"{r:16s} {K:6d} {rows:7d} {n:3d}  {cfg:17s} {kn:16s} (not in cubin)")
                continue
            v = ks[kn]
            sm = v["smem"] + dyn(K)
            c, occ, lim = ka.occupancy(v["regs"], sm, thr)
            grid = (rows + rpc - 1) // rpc
            waves = grid / (a.sms * c) if c else float("inf")
            print(f"{r:16s} {K:6d} {rows:7d} {n:3d}  {cfg:17s} {kn:16s} {thr:4d} {v['regs']:4d} {sm:7d} {c:7d} {occ * 100:4.0f}% "
                  f"{lim:8s} {grid:6d} {waves:6.2f}" + (f"  {v['spills']} spills" if v["spills"] else ""))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
