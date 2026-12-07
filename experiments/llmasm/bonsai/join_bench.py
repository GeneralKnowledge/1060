#!/usr/bin/env python3
"""Agents joining a busy engine: prefill chunk size and policy (ACHUNK n each|fifo) and fused passes (AFUSE 1),
multi_agent.h. The question is not prompt throughput alone but keeping running conversations moving while
new ones are admitted.

    python3 join_bench.py --model 9B-Q2_0.gguf [--agents 16 --ctx 4096 --gen 128 --long-gen 512]

Half the agents (short questions) start and generate --long-gen tokens; the other half (harness tasks with a
~700-token system prompt, long documents of 1.5-3K tokens) join while they run:
  staggered: joiner k joins when agent 0 has 16 (k + 1) tokens
  burst:     all joiners join together when agent 0 has 16 tokens (fairness between joiners)
Configurations: chunk 16 / 32 / 64 / 128 prompt tokens per joiner between lockstep passes, every joiner each
iteration (each) or only the longest-waiting one (fifo, decode priority), fused passes (16 - w prompt
tokens inside the lockstep pass), and adaptive chunks (as many prefill passes as fit 40 / 80 ms between
lockstep passes, by the engine's running estimate; 40 / 80 / 150 / 300 ms), and fused + a budget (the oldest
joiner rides in the lockstep pass, the others get separate passes worth 80 / 150 ms). Uniform kernels (AGEMM 1 16), so every configuration must give the same ids
as "chunk 16 each" (today's behaviour): exact.
Per run: aggregate tok/s including all prompt tokens; the running agents' decode rate before the first join
and while joiners are being admitted (slowdown); joiner TTFT min / median / max; admission window (first join
to the last joiner's first token); per-agent decode rate min / median / max.
"""
import argparse
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_bench as mb   # noqa: E402
import scale_bench as sb   # noqa: E402

# 2026-12-07 run 1 (488a83a): chunk 32 each, chunk 16 / 32 fifo and adaptive 40 ms fifo dropped (no new information:
# each ~ the other chunk sizes, fifo / adaptive 40 ~ adaptive 80)
CONFIGS = [("chunk 16 each", "ACHUNK 16 each", 0), ("chunk 64 each", "ACHUNK 64 each", 0), ("chunk 128 each", "ACHUNK 128 each", 0),
           ("chunk 64 fifo", "ACHUNK 64 fifo", 0), ("chunk 128 fifo", "ACHUNK 128 fifo", 0), ("fused 16-w", "ACHUNK 16 each", 1),
           ("adaptive 80ms fifo", "ACHUNK auto 80 fifo", 0), ("adaptive 150ms fifo", "ACHUNK auto 150 fifo", 0),
           ("adaptive 300ms fifo", "ACHUNK auto 300 fifo", 0), ("fused + 80ms", "ACHUNK auto 80 fifo", 1), ("fused + 150ms", "ACHUNK auto 150 fifo", 1),
           ("fused+150 win8", "ACHUNK auto 150 fifo", 1, 8), ("chunk 16 fifo", "ACHUNK 16 fifo", 0),
           ("fused+150 min5", "ACHUNK auto 150 fifo", 1, 1, 5), ("fused+150 topup", "ACHUNK auto 150 fifo", 1, 1, 1, 1)]
BURST = ["chunk 16 each", "chunk 64 each", "fused 16-w", "adaptive 80ms fifo", "adaptive 150ms fifo", "adaptive 300ms fifo",
         "fused + 80ms", "fused + 150ms", "fused+150 win8", "fused+150 min5", "fused+150 topup"]
# cold: the joiners' prompts start at once with nobody generating (8 x ~3.7K prompts took 124 s to the last first token vs 94 s on
# the fork with -np 8, 2026-12-07 summarisation test): today's default (fused + 150 ms), longer fused windows, plain chunks
COLD = ["chunk 16 each", "chunk 16 fifo", "fused + 150ms", "fused+150 win8", "fused+150 topup"]


def measure(E, dec, joi, ntok_prompt, ngen):
    L = E.last
    times, started, wall = L["times"], L["started"], L["wall"]
    tj0 = min(started[j] for j in joi)
    firsts = [times[j][0] for j in joi if times[j]]
    tj1 = max(firsts) if firsts else tj0
    bef, dur = [], []
    for d in dec:
        t = times[d]
        tb = [x for x in t if x < tj0]
        td = [x for x in t if tj0 <= x < tj1]
        if len(tb) > 1:
            bef.append((len(tb) - 1) / (tb[-1] - tb[0]))
        if len(td) > 1:
            dur.append((len(td) - 1) / (td[-1] - td[0]))
    ttft = sorted((times[j][0] - started[j]) for j in joi if times[j])
    rates = sorted(r["tps"] for r in L["rec"].values())
    b = statistics.mean(bef) if bef else 0
    du = statistics.mean(dur) if dur else 0
    return dict(agg=(ntok_prompt + ngen) / wall, gen=ngen / wall, before=b, during=du, slow=(1 - du / b) if b else 0,
                ttft=ttft, window=tj1 - tj0, rmin=rates[0], rmed=statistics.median(rates), rmax=rates[-1], wall=wall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--long-gen", type=int, default=512)
    ap.add_argument("--configs", default="", help="comma-separated labels to run (default all)")
    ap.add_argument("--scenarios", default="staggered,burst,cold")
    ap.add_argument("--dump-ids", default="", help="write every run's ids (json) here")
    ap.add_argument("--ref-ids", default="", help="compare every run's ids with this dump (e.g. another kernel setting): exact")
    ap.add_argument("--engine", default="")
    a = ap.parse_args()
    N, G, LG = a.agents, a.gen, a.long_gen
    a.slots = N
    a.engine_cmd = a.engine.split() if a.engine else [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin")]
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    P, kl = sb.prompts(tok, serve, N, a.ctx, LG)
    mb.TOKS = P
    dec = [i for i in range(N) if i % 2 == 0]
    joi = [i for i in range(N) if i % 2 == 1]
    gens = {i: LG for i in dec}
    scen = {"staggered": [(i, i, None) for i in dec] + [(j, j, (dec[0], min(16 * (k + 1), LG // 2))) for k, j in enumerate(joi)],
            "burst": [(i, i, None) for i in dec] + [(j, j, (dec[0], 16)) for j in joi],
            "cold": [(j, j, None) for j in joi]}   # the joiners' long prompts (700-3K tokens) all at once, nobody generating
    ntok_prompt = sum(len(P[i]) for i in range(N))
    ngen = sum(gens.get(i, G) for i in range(N))
    want = [c for c in CONFIGS if not a.configs or c[0] in a.configs.split(",")]
    print(f"== join_bench: {N} agents x {a.ctx}; generating {len(dec)} agents x {LG} tokens; joining {len(joi)} with prompts "
          f"{', '.join(str(len(P[j])) for j in joi)} tokens, {G} tokens each; GPU memory before: {mb.gpu_mem()}", flush=True)
    E = sb.Eng(a)
    E.cmd("AGEMM 1 16")
    bad, rows, base = 0, [], {}
    import json
    dump, refd = {}, (json.load(open(a.ref_ids)) if a.ref_ids else None)
    for sc in a.scenarios.split(","):
        print(f"== {sc} joins", flush=True)
        for label, cmd, fuse, *win in want:
            if (sc == "burst" and label not in BURST) or (sc == "cold" and label not in COLD) or (sc == "staggered" and label == "chunk 16 fifo"):
                continue
            E.cmd("ACHUNK 16 each"); E.cmd("ACHUNK auto 0"); E.cmd(cmd); E.cmd(f"AFUSE {fuse}"); E.cmd(f"AFUSEWIN {win[0] if win else 1}"); E.cmd(f"AFUSEMIN {win[1] if len(win) > 1 else 1}"); E.cmd(f"AFUSETOPUP {win[2] if len(win) > 2 else 0}")
            got, _ = E.go(scen[sc], f"{sc}, {label}", G, gens=gens)
            m = measure(E, [] if sc == "cold" else dec, joi, sum(len(P[j]) for j in joi) if sc == "cold" else ntok_prompt, G * len(joi) if sc == "cold" else ngen)
            rows.append((sc, label, m))
            dump[f"{sc}|{label}"] = {str(k): v for k, v in got.items()}
            if refd is not None and f"{sc}|{label}" in refd:
                r = refd[f"{sc}|{label}"]
                sp = [k for k, v in got.items() if mb.first_split(v, r[str(k)]) is not None]
                print(f"  CHECK {sc} {label} vs --ref-ids: {len(got) - len(sp)}/{len(got)} exact", flush=True)
                bad += len(sp)
            if sc not in base:
                base[sc] = (label, got)
            else:
                bl, ref = base[sc]
                sp = [pi for pi in got if mb.first_split(got[pi], ref[pi]) is not None]
                for pi in sp:
                    print(f"  CHECK {sc} {label} vs {bl}: prompt {pi} SPLIT at token {mb.first_split(got[pi], ref[pi])}", flush=True)
                print(f"  CHECK {sc} {label}: {len(got) - len(sp)}/{len(got)} exact vs {bl}", flush=True)
                bad += len(sp)
    E.cmd("ACHUNK 16 each"); E.cmd("AFUSE 0"); E.cmd("AFUSEWIN 1"); E.cmd("AFUSEMIN 1"); E.cmd("AFUSETOPUP 0")
    if a.dump_ids:
        json.dump(dump, open(a.dump_ids, "w"))
    print(f"  GPU memory at the end (used,total MiB): {mb.gpu_mem()}", flush=True)
    E.e.quit()
    print("== summary (tok/s; slowdown = running agents' decode rate while joiners are admitted vs before the first join)")
    print(f"  {'scenario':10} {'config':18} {'aggregate':>9} {'gen only':>8} {'before':>7} {'during':>7} {'slowdown':>8} "
          f"{'TTFT min/med/max s':>20} {'window s':>8} {'agent tok/s min/med/max':>24}")
    for sc, label, m in rows:
        t = m["ttft"]
        tt = f"{t[0]:.1f}/{statistics.median(t):.1f}/{t[-1]:.1f}" if t else "-"
        print(f"  {sc:10} {label:18} {m['agg']:9.1f} {m['gen']:8.1f} {m['before']:7.1f} {m['during']:7.1f} {100 * m['slow']:7.0f}% "
              f"{tt:>20} {m['window']:8.1f} {m['rmin']:8.1f}/{m['rmed']:.1f}/{m['rmax']:.1f}", flush=True)
    print(f"RESULT: {'PASS' if not bad else 'FAIL'} (join scheduling, ids exact across configurations)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
