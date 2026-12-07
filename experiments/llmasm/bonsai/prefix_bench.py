#!/usr/bin/env python3
"""A group of agents with the same system prompt joining together (BONSAI_AGENT_FOLLOW / AFOLLOW, multi_agent.h).

    python3 prefix_bench.py --model 9B-Q2_0.gguf [--agents 16 --ctx 3072 --gen 64]

Every agent gets the same ~700-token harness system prompt + its own task; each ASEQ asks to save the shared
prefix (K, whole 16-token passes). Uniform kernels (AGEMM 1 16).
  A each prompt alone, prefix cache cleared first: the reference ids
  B all at once, cache cleared, AFOLLOW 0: every agent computes the system prompt itself
  C all at once, cache cleared, AFOLLOW 1: the others wait for the first one's saved prefix
  D all at once, prefix already saved (best case)
ids of B, C, D exact vs A; wall, TTFT min / median / max, aggregate tok/s, how many agents took a prefix.
"""
import argparse
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_bench as mb   # noqa: E402
import scale_bench as sb   # noqa: E402

_rd0 = mb.Proc.rd
_took = [0]


def _rd(p):
    ln = _rd0(p)
    if "took the" in ln and "prefix" in ln:
        _took[0] += 1
    return ln


mb.Proc.rd = _rd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=3072)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--engine", default="")
    a = ap.parse_args()
    N, G = a.agents, a.gen
    a.slots = N
    a.engine_cmd = a.engine.split() if a.engine else [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin")]
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    P = [tok.encode(serve.render_fallback([{"role": "system", "content": mb.SYSTEM},
                                           {"role": "user", "content": mb.TASKS[i % len(mb.TASKS)] + f" (agent {i})"}], enable_thinking=False))
         for i in range(N)]
    kp = 0
    while all(len(t) > kp for t in P) and len({t[kp] for t in P}) == 1:
        kp += 1
    kp = kp // 32 * 32
    mb.TOKS = P
    extra = {i: f"K {kp}" for i in range(N)}
    print(f"== prefix_bench: {N} agents x {a.ctx}, prompts {min(map(len, P))}-{max(map(len, P))} tokens sharing {kp}; {G} tokens each; "
          f"GPU memory before: {mb.gpu_mem()}", flush=True)
    E = sb.Eng(a)
    E.cmd("AGEMM 1 16")
    ref = {}
    print("== A. each prompt alone, no prefix", flush=True)
    E.cmd("AFOLLOW 0")
    for i in range(N):
        E.cmd("PCLEAR")
        g, _ = E.go([(0, i, None)], f"alone {i}", G)
        ref.update(g)
    bad, rows = 0, []
    for label, follow, clear in (("B all at once, computed by each", 0, 1), ("C all at once, follow the first", 1, 1), ("D all at once, prefix saved", 0, 0)):
        print(f"== {label}", flush=True)
        E.cmd(f"AFOLLOW {follow}")
        if clear:
            E.cmd("PCLEAR")
        _took[0] = 0
        g, rec = E.go([(j, j, None) for j in range(N)], label, G, extra=extra)
        sp = [pi for pi in g if mb.first_split(g[pi], ref[pi]) is not None]
        for pi in sp:
            print(f"  CHECK {label}: prompt {pi} SPLIT at token {mb.first_split(g[pi], ref[pi])}", flush=True)
        print(f"  CHECK {label}: {N - len(sp)}/{N} exact vs alone", flush=True)
        bad += len(sp)
        t = sorted(r["ttft"] / 1e3 for r in rec.values())
        hows = [E.how.get(i) for i in range(N)]
        rows.append((label, E.last["wall"], t, (sum(len(x) for x in P) + G * N) / E.last["wall"], _took[0], hows.count("prefix")))
    E.cmd("AFOLLOW 0")
    E.e.quit()
    print("== summary")
    print(f"  {'run':34} {'wall s':>7} {'TTFT min/med/max s':>20} {'tok/s incl prompts':>18} {'followed':>8} {'prefix at ASEQ':>14}")
    for label, wall, t, agg, took, pre in rows:
        print(f"  {label:34} {wall:7.1f} {t[0]:6.1f}/{statistics.median(t):.1f}/{t[-1]:.1f} {agg:18.1f} {took:8d} {pre:14d}", flush=True)
    print(f"RESULT: {'PASS' if not bad else 'FAIL'} (shared prefix)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
