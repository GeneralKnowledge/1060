#!/usr/bin/env python3
"""One-draft MTP per agent (BONSAI_AGENT_MTP=1, multi_agent.h) vs plain agents: 1, 2 and 3 agents.

    python3 mtp_bench.py --model 9B-Q2_0.gguf --mtp 9B-PQ2_0-MTP-Q8_0.gguf [--agents 3 --ctx 4096 --gen 256]

Two engine loads, the same prompts (short questions + a harness task with a ~700-token system prompt):
  P plain agents (BONSAI_AGENTS=N)
    P1 uniform kernels (AGEMM 1 9: the 16-column GEMM in every pass): each prompt alone = the reference ids, then
       k = 2 .. N agents together (exact vs alone)
    P2 default policy (mat-vec up to 4 agents): k = 1 .. N together, speed (the baseline MTP has to beat)
  M MTP agents (BONSAI_AGENTS=N BONSAI_AGENT_MTP=1 BONSAI_MTP=...): 2 columns per agent per pass
    M1 uniform kernels (AGEMM 1 9): k = 1 .. N together: ids must equal P1's reference (exact)
    M2 default GEMM (8-column tiles while 2k <= 8): k = 1 .. N together, speed; ids vs the reference = INFO
  Per run: aggregate tok/s (generated tokens / wall, prompts included), per-agent decode tok/s min / median / max,
  drafts accepted (AMTP). Summary table by number of agents.
"""
import argparse
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_bench as mb   # noqa: E402
import scale_bench as sb   # noqa: E402


def mtp_stat(E):
    f = E.cmd("AMTP").split()
    return int(f[2]), int(f[3]), int(f[4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--agents", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--engine", default="")
    a = ap.parse_args()
    N, G = a.agents, a.gen
    a.slots = N
    a.engine_cmd = a.engine.split() if a.engine else [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin")]
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    msgs = []
    for i in range(N):
        if i % 3 == 2:
            msgs.append([{"role": "system", "content": mb.SYSTEM}, {"role": "user", "content": mb.TASKS[i % len(mb.TASKS)]}])
        else:
            msgs.append([{"role": "user", "content": mb.PROMPTS[i % len(mb.PROMPTS)]}])
    mb.TOKS = [tok.encode(serve.render_fallback(m, enable_thinking=False)) for m in msgs]
    print(f"== mtp_bench: up to {N} agents x {a.ctx}, {G} tokens each; prompts {', '.join(str(len(t)) for t in mb.TOKS)} tokens; "
          f"GPU memory before: {mb.gpu_mem()}", flush=True)
    rows = {}   # (config, k) -> (aggregate tok/s, per-agent rates, accept)
    ref, bad, info = {}, 0, [0, 0]

    def run(E, cfg, k, check=None, mtp=False):
        nonlocal bad
        m0 = mtp_stat(E) if mtp else None
        got, rec = E.go([(j, j, None) for j in range(k)], f"{cfg}, {k} agent{'s' if k > 1 else ''}", G)
        tot = sum(r["n"] for r in rec.values())
        acc = None
        if mtp:
            m1 = mtp_stat(E)
            d, c = m1[1] - m0[1], m1[2] - m0[2]
            acc = (c, d)
            print(f"    MTP: {m1[0] - m0[0]} passes, drafts {c}/{d} accepted ({100 * c / max(d, 1):.0f}%), "
                  f"{tot / max(m1[0] - m0[0], 1):.2f} tokens per pass", flush=True)
        rows[(cfg, k)] = (tot / E.last["wall"], sorted(r["tps"] for r in rec.values()), acc)
        if check is not None:
            for pi, ids in got.items():
                s = mb.first_split(ids, ref[pi])
                if check:
                    if s is not None:
                        bad += 1
                        print(f"  CHECK {cfg}, {k} agents, prompt {pi}: SPLIT at token {s}", flush=True)
                else:
                    info[s is not None] += 1
            if check:
                print(f"  CHECK {cfg}, {k} agents: {sum(mb.first_split(ids, ref[pi]) is None for pi, ids in got.items())}/{len(got)} exact vs alone", flush=True)
        return got

    print("== P. plain agents", flush=True)
    a.env = {}
    E = sb.Eng(a)
    print(f"  GPU memory, plain engine loaded: {E.mem}", flush=True)
    E.cmd("AGEMM 1 9")
    for i in range(N):
        ref.update(E.go([(0, i, None)], f"P1 plain uniform, prompt {i} alone", G)[0])
    for k in range(1, N + 1):
        run(E, "P1 plain uniform", k, check=True)
    E.cmd("AGEMM 5 0")
    for k in range(1, N + 1):
        run(E, "P2 plain default", k)
    E.e.quit()

    print("== M. MTP agents (1 draft per agent per pass)", flush=True)
    a.env = {"BONSAI_AGENT_MTP": "1", "BONSAI_MTP": a.mtp}
    E = sb.Eng(a)
    print(f"  GPU memory, MTP engine loaded: {E.mem}", flush=True)
    E.cmd("AGEMM 1 9")
    for k in range(1, N + 1):
        run(E, "M1 MTP uniform", k, check=True, mtp=True)
    E.cmd("AGEMM 5 0")
    for k in range(1, N + 1):
        run(E, "M2 MTP default", k, check=False, mtp=True)
    print(f"  INFO M2 vs the uniform reference: {info[0]} exact, {info[1]} split (8-column GEMM tiles: near-ties possible)", flush=True)
    print(f"  GPU memory at the end (used,total MiB): {mb.gpu_mem()}", flush=True)
    E.e.quit()

    print("== summary: aggregate tok/s incl. prompts (per-agent decode median), MTP acceptance")
    cfgs = ["P2 plain default", "P1 plain uniform", "M2 MTP default", "M1 MTP uniform"]
    print(f"  {'agents':>6} " + " ".join(f"{c:>26}" for c in cfgs) + f" {'MTP/plain best':>15}")
    for k in range(1, N + 1):
        cells = []
        for c in cfgs:
            r = rows.get((c, k))
            if not r:
                cells.append(f"{'-':>26}")
                continue
            s = f"{r[0]:.1f} ({statistics.median(r[1]):.1f})"
            if r[2]:
                s += f" {100 * r[2][0] / max(r[2][1], 1):.0f}%"
            cells.append(f"{s:>26}")
        pb = max(rows[(c, k)][0] for c in cfgs[:2] if (c, k) in rows)
        mbst = max(rows[(c, k)][0] for c in cfgs[2:] if (c, k) in rows)
        print(f"  {k:6d} " + " ".join(cells) + f" {mbst / pb:15.3f}", flush=True)
    print(f"RESULT: {'PASS' if not bad else 'FAIL'} (MTP agents exact vs plain: {'yes' if not bad else f'{bad} splits'})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
