#!/usr/bin/env python3
"""Summarise bonsai_pascal BONSAI_PROFILE JSON into "where the 1060 waits" (Markdown on stdout).

Buckets per decode token (GPU time, medians over the profiled tokens):
  weight streaming   the Q2_0 mat-vec launches (they carry the weight bytes), with achieved GB/s
  other kernels      prep (Hadamard+RMSNorm+quantize), DeltaNet, conv, attention, RoPE, embed, finalize
  launch floor       the per-launch cost of an almost empty kernel (front end + QMD + cache
                     invalidates + WAIT_FOR_IDLE), times the number of launches; already included in
                     the two buckets above, shown so it can be compared with them
  host/submit gap    plain token time on the host clock minus the GPU timeline of a profiled token
                     (can be negative: timestamps add a little per launch)
Peak VRAM bandwidth for the GTX 1060 Max-Q 6 GB: 192 GB/s (8 Gbps x 192-bit); at the 3800 MHz
memory clock seen under load it is ~182 GB/s. Best measured mat-vec so far: ~170 GB/s.
"""
import json
import sys

PEAK = 182.0
BEST_GEMV = 170.0


def summarize(path):
    p = json.load(open(path))
    rows = p["per_launch"]
    gemv = [r for r in rows if r["bytes"] > 0]
    other = [r for r in rows if r["bytes"] == 0]
    g_us = sum(r["us"] for r in gemv)
    o_us = sum(r["us"] for r in other)
    g_bytes = sum(r["bytes"] for r in gemv)
    floor = p["floor_us_per_launch_plain"]
    n = p["launches"]
    tok = p["token_us_plain"]
    out = [f"### {path.rsplit('/', 1)[-1].replace('.profile.json', '')}", ""]
    out.append(f"- Decode token: **{tok / 1e3:.2f} ms** ({1e6 / tok:.1f} tok/s) on the normal path; "
               f"{p['token_us_profiled'] / 1e3:.2f} ms with a timestamp after each of {n} launches "
               f"(timer step {p['timer_min_step_ns']} ns).")
    out.append(f"- Weight streaming (mat-vec): {g_us / 1e3:.2f} ms, {g_us / p['sum_kernel_us']:.0%} of GPU time, "
               f"{g_bytes / 1e9:.2f} GB at **{g_bytes / (g_us * 1e-6) / 1e9:.0f} GB/s** "
               f"(peak ~{PEAK:.0f}; at {BEST_GEMV:.0f} GB/s it would take {g_bytes / BEST_GEMV / 1e6:.2f} ms).")
    out.append(f"- Other kernels: {o_us / 1e3:.2f} ms ({o_us / p['sum_kernel_us']:.0%}) over {len(other)} launches.")
    out.append(f"- Launch floor: {floor:.2f} us per launch (empty-ish kernel, host clock; {p['floor_us_per_launch_ts']:.2f} with "
               f"timestamps) x {n} launches = **{floor * n / 1e3:.2f} ms ({floor * n / tok:.0%} of the token)**.")
    out.append(f"- Host/submit gap: {(tok - p['token_us_profiled']) / 1e3:+.2f} ms (plain token minus profiled GPU timeline).")
    ideal = g_bytes / PEAK / 1e6  # ms
    out.append(f"- Roofline: all weights once at {PEAK:.0f} GB/s = {ideal:.2f} ms ({1e3 / ideal:.0f} tok/s ceiling); "
               f"the engine is at {ideal * 1e3 / tok:.0%} of it.")
    out += ["", "| kernel | launches | us/token | share | weight GB/s | us each |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in sorted(p["by_kernel"].items(), key=lambda kv: -kv[1]["us"]):
        gbs = f"{v['weight_gbs']:.0f}" if v["weight_gbs"] else ""
        out.append(f"| {k} | {v['count']} | {v['us']:.0f} | {v['share']:.1%} | {gbs} | {v['us'] / v['count']:.1f} |")
    # per layer type
    layers = {}
    for r in rows:
        if r["layer"] >= 0:
            layers.setdefault(r["layer"], []).append(r)
    kinds = {}
    for l, rs in layers.items():
        kind = "attention" if any("attn" in r["kernel"] for r in rs) else "deltanet"
        k = kinds.setdefault(kind, {"n": 0, "us": 0.0, "bytes": 0})
        k["n"] += 1
        k["us"] += sum(r["us"] for r in rs)
        k["bytes"] += sum(r["bytes"] for r in rs)
    if kinds:
        out += ["", "| layer type | layers | us per layer | weight MB per layer | GB/s incl. small kernels |",
                "|---|---:|---:|---:|---:|"]
        for kind, k in kinds.items():
            out.append(f"| {kind} | {k['n']} | {k['us'] / k['n']:.0f} | {k['bytes'] / k['n'] / 1e6:.1f} | "
                       f"{k['bytes'] / (k['us'] * 1e-6) / 1e9:.0f} |")
    # the 10 slowest non-GEMV launches relative to the floor
    slow = sorted(other, key=lambda r: -r["us"])[:6]
    out += ["", "Slowest non-mat-vec launches: " + ", ".join(f"{r['kernel']} L{r['layer']} {r['us']:.0f} us" for r in slow), ""]
    return "\n".join(out)


if __name__ == "__main__":
    print("## Stage 1: where the GTX 1060 waits (bonsai_pascal, one decode token)\n")
    for f in sys.argv[1:]:
        print(summarize(f))
