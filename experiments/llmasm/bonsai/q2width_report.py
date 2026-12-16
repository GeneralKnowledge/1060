#!/usr/bin/env python3
"""Summarise q2_bench VSWEEP lines (Track A verify-width test, 2026-12-12) into a per-pass trunk estimate for Bonsai-9B.

    python3 q2width_report.py q2_bench.txt > SUMMARY.md

Per kernel and column count: trunk mat-mul time of one pass = sum over tensor types of (us per launch x count in the
9B: 24 DeltaNet layers with attn_qkv / attn_gate / ssm_out, 8 attention layers with attn_q / attn_k / attn_v /
attn_output, 32 x ffn_gate / ffn_up / ffn_down; ffn_up is timed as ffn_gate, same shape).
"""
import collections
import sys

COUNT = {"blk.0.attn_qkv.weight": 24, "blk.0.attn_gate.weight": 24, "blk.0.ssm_out.weight": 24,
         "blk.3.attn_q.weight": 8, "blk.3.attn_k.weight": 8, "blk.3.attn_v.weight": 8, "blk.3.attn_output.weight": 8,
         "blk.0.ffn_gate.weight": 64, "blk.0.ffn_down.weight": 32}
GB = {"blk.0.attn_qkv.weight": 8192 * 4096, "blk.0.attn_gate.weight": 4096 * 4096, "blk.0.ssm_out.weight": 4096 * 4096,
      "blk.3.attn_q.weight": 8192 * 4096, "blk.3.attn_k.weight": 1024 * 4096, "blk.3.attn_v.weight": 1024 * 4096,
      "blk.3.attn_output.weight": 4096 * 4096, "blk.0.ffn_gate.weight": 12288 * 4096, "blk.0.ffn_down.weight": 4096 * 12288}


def main():
    t = collections.defaultdict(dict)   # (kernel, nc) -> tensor -> us
    tag = {}
    for l in open(sys.argv[1]):
        if not l.startswith("VSWEEP "):
            continue
        _, tensor, nc, k, us, gbs, ex, rel = l.split()[:8]
        t[(k, int(nc))][tensor] = float(us)
        if ex not in ("ref", "refc", "exact", "matvec", "order"):
            tag[(k, int(nc))] = f"DIFF {rel}"
        else:
            tag.setdefault((k, int(nc)), ex)
    trunk_bytes = sum(GB[n] * COUNT[n] for n in COUNT) * 2.25 / 8
    out = ["# Verify-width test: trunk mat-mul time per pass (Bonsai-9B, GTX 1060, kernel-only)", "",
           f"Sum over the trunk ({trunk_bytes / 1e9:.2f} GB of Q2_0 weights) of best-of-3 per-launch times x tensor counts. "
           "No prep, attention, DeltaNet or head; back-to-back launches of one kernel, so caches are warm per tensor. "
           "`ref` = k_q2g16w4_set (the verifier's arithmetic, per-32 scales). GEMM variants must be `exact` (bit-identical to ref).", ""]
    ncs = sorted({nc for _, nc in t})
    ks = []
    for k, _ in t:
        if k not in ks:
            ks.append(k)
    out.append("| kernel | " + " | ".join(f"{n} cols" for n in ncs) + " |")
    out.append("|---" * (len(ncs) + 1) + "|")
    best = {}
    for k in ks:
        cells = []
        for n in ncs:
            d = t.get((k, n))
            if not d or any(x not in d for x in COUNT):
                cells.append("-"); continue
            ms = sum(d[x] * COUNT[x] for x in COUNT) / 1e3
            cells.append(f"{ms:.2f} ms ({trunk_bytes / ms / 1e6:.0f} GB/s){'' if tag[(k, n)] in ('ref', 'exact', 'matvec') else ' ' + tag[(k, n)]}")
            if tag[(k, n)] in ("ref", "exact") and (n not in best or ms < best[n][1]):
                best[n] = (k, ms)
            if tag[(k, n)] == "matvec" and (("mv", n) not in best or ms < best[("mv", n)][1]):
                best[("mv", n)] = (k, ms)
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("## Best bit-identical GEMM per width vs the 16-column reference\n")
    out.append("| cols | ref ms | best exact | ms | saved per pass | best decode mat-vec | ms |\n|---|---|---|---|---|---|---|")
    for n in ncs:
        r = t.get(("k_q2g16w4_set", n))
        if not r or n not in best:
            continue
        rms = sum(r[x] * COUNT[x] for x in COUNT) / 1e3
        mv = best.get(("mv", n))
        out.append(f"| {n} | {rms:.2f} | {best[n][0]} | {best[n][1]:.2f} | {rms - best[n][1]:.2f} ms | "
                   f"{mv[0] if mv else '-'} | {f'{mv[1]:.2f}' if mv else '-'} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
