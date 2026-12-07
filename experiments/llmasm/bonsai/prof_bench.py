#!/usr/bin/env python3
"""Where a lockstep pass's time goes at 1-16 agents (BONSAI_AGENT_PROFILE=1, APROF, multi_agent.h): the user's
16-agent scaling questions (weight-read efficiency 8 vs 16, do DeltaNet / attention scale linearly with agents,
host orchestration per pass) and full decode passes mat-vec vs GEMM at 4 and 8 agents.

    python3 prof_bench.py --model 9B-Q2_0.gguf [--agents 16 --ctx 4096 --gen 48]

Every pass of the runs below is timed launch by launch (GPU timestamps between launches; the passes run the
same pushbuffer, so the ids do not change, only the launches are serialised). Per configuration and pass
width: GPU us per pass, wall ms per pass (host orchestration = wall - GPU), us per pass by kernel group:
  weights  k_q2c* mat-vecs / k_q2g* GEMMs (trunk + head) -> GB/s = uploaded weight bytes / that time
  prep     activation norm / Hadamard / int8 (k_prep*)
  deltanet k_cdelta_ip_t (per agent: / width)
  attention k_qk_rope_t + k_attn_t + k_attn_combine_t (per agent: / width)
  head/accept k_topk_partial, k_mb_accept_t, k_mt_tokens, k_embed_cols, other
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_bench as mb   # noqa: E402
import scale_bench as sb   # noqa: E402


def group(k):
    if k.startswith(("k_q2c", "k_q2g", "k_q2_")):
        return "weights"
    if k.startswith("k_prep"):
        return "prep"
    if k.startswith(("k_cdelta", "k_delta", "k_conv")):
        return "deltanet"
    if k.startswith(("k_qk_rope", "k_attn")):
        return "attention"
    return "head/other"


def report(E, label):
    E.e.send("APROF")
    segs, cur = [], None
    while True:
        ln = E.e.rd()
        if ln.startswith("OK prof"):
            break
        m = re.match(r"PROF (\w+) (\d+): (\d+) passes, ([\d.]+) us GPU/pass, ([\d.]+) ms wall/pass, (\d+) launches, weights ([\d.]+) GB", ln)
        if m:
            cur = dict(kind=m[1], w=int(m[2]), passes=int(m[3]), gpu=float(m[4]), wall=float(m[5]), launches=int(m[6]), wgb=float(m[7]), k={})
            segs.append(cur)
            print(f"  {label}: {ln}", flush=True)
            continue
        m = re.match(r"PROF\s+(\S+)\s+x\s*([\d.]+)\s+([\d.]+) us", ln)
        if m and cur:
            cur["k"][m[1]] = float(m[3])
            print(f"  {label}: {ln}", flush=True)
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--engine", default="")
    a = ap.parse_args()
    N, G = a.agents, a.gen
    a.slots = N
    a.engine_cmd = a.engine.split() if a.engine else [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin")]
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    P, kl = sb.prompts(tok, serve, N, a.ctx, G)
    short = [i for i, k in enumerate(kl) if k == "short"]
    longp = [i for i, k in enumerate(kl) if k == "long"]
    # short prompts for every slot (the same few questions, numbered differently)
    S = [tok.encode(serve.render_fallback([{"role": "user", "content": mb.PROMPTS[i % len(mb.PROMPTS)] + f" (agent {i})"}], enable_thinking=False)) for i in range(N)]
    mb.TOKS = S + [P[i] for i in longp]
    L0 = len(S)
    old = dict(os.environ); os.environ["BONSAI_AGENT_PROFILE"] = "1"
    try:
        E = sb.Eng(a)
    finally:
        os.environ.clear(); os.environ.update(old)
    print(f"== prof_bench: {N} agents x {a.ctx}; GPU memory {E.mem}", flush=True)
    ws = [w for w in (1, 2, 3, 4, 8, 12, 16) if w <= N]
    cfgs = [("mat-vec", "AGEMM 5 0", [w for w in ws if w <= 4]),
            ("GEMM exact width (8-col tiles <= 8, 16-col above)", "AGEMM 1 0", [w for w in ws if w >= 2]),
            ("GEMM 16-col tiles (padded to 9+)", "AGEMM 1 9", [w for w in ws if w >= 4])]
    rows = []
    for label, cmd, wl in cfgs:
        E.cmd(cmd)
        for w in wl:
            E.cmd(f"APROF {G * 2}")
            E.go([(j, j, None) for j in range(w)], f"{label}, {w} agents", G)
            for sg in report(E, f"{label} w{w}"):
                if sg["kind"] != "prefill" and sg["passes"] >= 4:
                    rows.append((label, w, sg))
    # attention at depth: 8 agents (or fewer) continuing long documents
    E.cmd("AGEMM 1 9")
    nl = min(len(longp), 8)
    if nl:
        E.cmd(f"APROF {G * 2}")
        E.go([(j, L0 + j, None) for j in range(nl)], f"{nl} agents, long documents", G)
        for sg in report(E, f"long docs w{nl}"):
            rows.append((f"long documents ({', '.join(str(len(P[i])) for i in longp[:nl])} tokens)", nl, sg))
    E.e.quit()
    print("== summary (us per pass unless noted; per agent = / pass width; GB/s = uploaded weights / weights time)")
    print(f"  {'configuration':48} {'w':>2} {'seg':>6} {'passes':>6} {'GPU us':>8} {'wall ms':>7} {'host ms':>7} {'weights':>8} {'GB/s':>6} "
          f"{'prep':>6} {'delta/ag':>8} {'attn/ag':>7} {'other':>6} {'tok/s':>6}")
    for label, w, sg in rows:
        gsum = {}
        for k, us in sg["k"].items():
            gsum[group(k)] = gsum.get(group(k), 0) + us
        sw = sg["w"]   # the segment's width (padded passes run wider than the agents)
        wt = gsum.get("weights", 0)
        gbs = sg["wgb"] * 1e9 / (wt * 1e-6) / 1e9 if wt else 0
        aw = sg["w"] if sg["kind"] == "matvec" else min(sw, w)
        print(f"  {label[:48]:48} {w:2d} {sg['kind'][:3] + str(sw):>6} {sg['passes']:6d} {sg['gpu']:8.0f} {sg['wall']:7.2f} {sg['wall'] - sg['gpu'] / 1e3:7.2f} "
              f"{wt:8.0f} {gbs:6.1f} {gsum.get('prep', 0):6.0f} {gsum.get('deltanet', 0) / aw:8.0f} {gsum.get('attention', 0) / aw:7.0f} "
              f"{gsum.get('head/other', 0):6.0f} {aw / (sg['wall'] / 1e3):6.1f}", flush=True)
    print("RESULT: PASS (profile)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
