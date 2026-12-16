#!/usr/bin/env python3
"""Chunked prefill alongside decode (fused passes, BONSAI_AGENT_FUSE / command AFUSE, multi_agent.h): agents that
join with long prompts while others generate. Running agents' tok/s while a newcomer's prompt is processed, the
newcomer's TTFT, total throughput; ids exact vs each prompt alone.

    python3 fuse_bench.py --model 9B-Q2_0.gguf [--agents 8 --ctx 8192 --gen 128 --long-gen 384 --paged]

Prompts (scale_bench.prompts): even slots short questions, odd slots harness tasks (~700-token system prompt) and
long documents (~1.5-3K tokens).

  1 uniform kernels (AGEMM 1 16: every pass on the 16-column GEMM, whatever the number of agents), each prompt
    alone = the reference (separate passes)
  2 join under load, separate passes (AFUSE 0): the short-prompt agents generate --long-gen tokens; every
    16 of their tokens another long-prompt agent joins. ids vs 1 (exact, sanity)
  3 the same with fused passes (AFUSE 1): ids exact vs 1; speed vs 2
  4 fused, one agent generating while all others join at once (pass width 1 + 14-token chunks, joiners queue)
  5 default policy (AGEMM 5 0: mat-vec up to 4, 8-column GEMM up to 8): join under load, separate vs fused,
    speed; ids vs 1 INFO (that policy changes kernels with the number of agents anyway)
  6 (--paged) 3 with paged K/V
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_bench as mb   # noqa: E402
import scale_bench as sb   # noqa: E402


def cmp(tag, got, ref, kinds, gens, G, info=False):
    bad = 0
    for pi, ids in got.items():
        want = gens.get(pi, G)
        s = mb.first_split(ids[:want], ref[pi][:want])
        if s is not None or len(ids) != want:
            bad += 1
            print(f"  {'INFO' if info else 'CHECK'} {tag}, prompt {pi} ({kinds[pi]}): {'SPLIT at token ' + str(s) if s is not None else f'{len(ids)} tokens, expected {want}'}", flush=True)
    print(f"  {'INFO' if info else 'CHECK'} {tag}: {len(got) - bad}/{len(got)} exact vs alone", flush=True)
    return 0 if info else bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--long-gen", type=int, default=384)
    ap.add_argument("--paged", action="store_true")
    ap.add_argument("--engine", default="")
    a = ap.parse_args()
    N, G, LG = a.agents, a.gen, a.long_gen
    a.slots = N
    a.engine_cmd = a.engine.split() if a.engine else [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin")]
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    P, kl = sb.prompts(tok, serve, N, a.ctx, LG)
    kinds = dict(enumerate(kl))
    mb.TOKS = P
    dec = [i for i in range(N) if i % 2 == 0]   # short prompts: they generate long
    joi = [i for i in range(N) if i % 2 == 1]   # tasks / long documents: they join
    gens = {i: LG for i in dec}
    # join under load: decoders start together; joiner k joins when decoder 0 has 16 (k + 1) tokens
    load = [(i, i, None) for i in dec] + [(j, j, (dec[0], 16 * (k + 1))) for k, j in enumerate(joi)]
    # one generating agent, all others join at once after its 16th token
    burst = [(0, 0, None)] + [(j, j, (0, 16)) for j in range(1, N)]
    print(f"== fuse_bench: {N} agents x {a.ctx}; generating {dec} ({LG} tokens), joining {joi} ({G} tokens); prompts "
          f"{', '.join(f'{kinds[i]} {len(t)}' for i, t in enumerate(P))}; GPU memory before: {mb.gpu_mem()}", flush=True)
    E = sb.Eng(a)
    bad = 0
    st = lambda: E.cmd("AFUSE").split()[2:]
    print("== 1. uniform kernels (AGEMM 1 16), each prompt alone", flush=True)
    E.cmd("AGEMM 1 16"); E.cmd("AFUSE 0")
    ref = {}
    for i in range(N):
        g, _ = E.go([(0, i, None)], f"alone, prompt {i} ({kinds[i]})", G, gens=gens)
        ref.update(g)
    print("== 2. join under load, separate passes", flush=True)
    g, _ = E.go(load, "separate passes", G, gens=gens)
    bad += cmp("2 separate", g, ref, kinds, gens, G)
    print("== 3. join under load, fused passes", flush=True)
    s0 = st(); E.cmd("AFUSE 1")
    g, _ = E.go(load, "fused passes", G, gens=gens)
    s1 = st()
    print(f"  fused passes: {int(s1[1]) - int(s0[1])}, prompt tokens in them {int(s1[2]) - int(s0[2])}, "
          f"{float(s1[3]) - float(s0[3]):.0f} ms", flush=True)
    if int(s1[1]) == int(s0[1]) and not a.engine:
        bad += 1
        print("  CHECK 3: no fused pass ran", flush=True)
    bad += cmp("3 fused", g, ref, kinds, gens, G)
    print("== 4. fused, one generating + all others join at once", flush=True)
    g, _ = E.go(burst, "fused, burst of joins", G, gens={0: LG})
    bad += cmp("4 fused burst", g, ref, kinds, {0: LG}, G)
    print("== 5. default policy (AGEMM 5 0): separate vs fused, speed (ids INFO)", flush=True)
    E.cmd("AGEMM 5 0")
    for f in (0, 1):
        E.cmd(f"AFUSE {f}")
        g, _ = E.go(load, f"default policy, {'fused' if f else 'separate'} passes", G, gens=gens)
        cmp(f"5 default {'fused' if f else 'separate'}", g, ref, kinds, gens, G, info=True)
    print(f"  GPU memory at the end (used,total MiB): {mb.gpu_mem()}", flush=True)
    E.e.quit()
    if a.paged:
        print("== 6. paged K/V + fused passes, join under load (AGEMM 1 16)", flush=True)
        old = dict(os.environ); os.environ["BONSAI_AGENT_PAGED"] = "1"
        try:
            E = sb.Eng(a)
        finally:
            os.environ.clear(); os.environ.update(old)
        E.cmd("AGEMM 1 16"); E.cmd("AFUSE 1")
        g, _ = E.go(load, "paged, fused passes", G, gens=gens)
        bad += cmp("6 paged fused", g, ref, kinds, gens, G)
        E.e.quit()
    print(f"RESULT: {'PASS' if not bad else 'FAIL'} (fused passes)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
