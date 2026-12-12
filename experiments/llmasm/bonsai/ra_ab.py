#!/usr/bin/env python3
"""End-to-end A/B of exact PTQ1_0 activation reuse in agent mode (PR 36), interleaved by engine restart.

    python3 ra_ab.py --model 9B-PTQ1_0-repack.gguf [--widths 3,4,5,6,7,8] [--modes 0,1,2] [--rounds 2] [--gen 128]

Modes = BONSAI_AGENT_PTQ1_RS: 0 no reuse (3-4 agents on the exact mat-vec kernels vc/vp, 5-8 on the T <= 8 GEMM
k_ptq1g8w4, another float order), 1 the default (k_ptq1ra3/ra4 at 3-4 agents), 2 width-specialised ra3..ra8 at
3-8 agents. One engine load per (round, mode); the mode order alternates between rounds (0 1 2, then 2 1 0) so
heat and clocks do not favour one mode.

Per engine: each of 8 prompts alone (width 1: same kernels in every mode -> the reference ids, and a check that
the modes agree at width 1), then for each width w the first w prompts at once. Recorded per (mode, width):
aggregate lockstep tok/s and ms per pass of width w (engine ASTAT), per-agent decode tok/s (median), inter-token
latency p50 / p95 over all agents, ids exact vs each prompt alone (counts of exact / split, with the first split
token), GPU memory after load. Exactness of the mat-vecs themselves is ra_bench's job (bit level); here a split
can also come from the parts of a pass outside the PTQ1_0 mat-vecs (prep, attention, DeltaNet by width).
Ends with a table (median over rounds) and RESULT: DONE.
"""
import argparse
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_bench as mb   # noqa: E402
import scale_bench as sb   # noqa: E402


def pct(v, p):
    if not v:
        return None
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--widths", default="3,4,5,6,7,8")
    ap.add_argument("--modes", default="0,1,2")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    widths = [int(x) for x in a.widths.split(",")]
    modes = [int(x) for x in a.modes.split(",")]
    N = max(widths)
    a.slots = N
    a.engine_cmd = [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin")]
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    P, kinds = sb.prompts(tok, serve, N, a.ctx, a.gen)
    mb.TOKS = P
    print(f"== ra_ab: widths {widths}, modes {modes}, {a.rounds} rounds, {a.gen} tokens; prompts "
          f"{', '.join(f'{k} {len(t)}' for k, t in zip(kinds, P))}", flush=True)
    res = {}      # (mode, w) -> list of per-round dicts
    alone = {}    # mode -> {pi: ids}
    mem = {}
    for r in range(a.rounds):
        order = modes if r % 2 == 0 else modes[::-1]
        for m in order:
            os.environ["BONSAI_AGENT_PTQ1_RS"] = str(m)
            print(f"\n== round {r + 1}, BONSAI_AGENT_PTQ1_RS={m}", flush=True)
            E = sb.Eng(a)
            mem[m] = E.mem
            print(f"  GPU memory after load: {E.mem}", flush=True)
            if m not in alone:
                alone[m] = {}
                for pi in range(N):
                    ids, _ = E.go([(0, pi, None)], f"alone, prompt {pi}", a.gen)
                    alone[m].update(ids)
            for w in widths:
                s0 = E.stat()
                ids, rec = E.go([(j, j, None) for j in range(w)], f"{w} agents", a.gen)
                s1 = E.stat()
                dp, dm = s1[0][w - 1] - s0[0][w - 1], s1[1][w - 1] - s0[1][w - 1]
                gaps = []
                for t in E.last["times"].values():
                    gaps += [(t[i + 1] - t[i]) * 1e3 for i in range(len(t) - 1)]
                ex, splits = 0, []
                for pi in range(w):
                    s = mb.first_split(ids[pi], alone[m][pi])
                    if s is None:
                        ex += 1
                    else:
                        splits.append(f"p{pi}@{s}")
                d = {"agg_tok_s": round(w * dp / (dm / 1e3), 1) if dm else None, "ms_per_pass": round(dm / dp, 2) if dp else None,
                     "per_agent_tok_s": round(st.median(x["tps"] for x in rec.values()), 1),
                     "itl_p50_ms": round(pct(gaps, 50), 1) if gaps else None, "itl_p95_ms": round(pct(gaps, 95), 1) if gaps else None,
                     "exact_vs_alone": f"{ex}/{w}", "splits": splits, "ids": ids}
                print(f"  RS={m} w={w}: {json.dumps({k: v for k, v in d.items() if k != 'ids'})}", flush=True)
                res.setdefault((m, w), []).append(d)
            E.e.quit()
            time.sleep(3)
    # cross-mode checks
    print("\n== checks", flush=True)
    ms = sorted(alone)
    for m in ms[1:]:
        same = all(alone[m][pi] == alone[ms[0]][pi] for pi in range(N))
        print(f"  CHECK width-1 ids RS={ms[0]} vs RS={m}: {'exact' if same else 'DIFFERENT'}", flush=True)
    for w in widths:
        if (1, w) in res and (2, w) in res and w <= 4:
            same = res[(1, w)][0]["ids"] == res[(2, w)][0]["ids"]
            print(f"  CHECK w={w} ids RS=1 vs RS=2 (same ra{w} kernels): {'exact' if same else 'DIFFERENT'}", flush=True)
    for (m, w), v in sorted(res.items()):
        rs = {json.dumps(x["ids"], sort_keys=True) for x in v}
        if len(rs) > 1:
            print(f"  NOTE RS={m} w={w}: ids differ between rounds", flush=True)
    print("\n## ra_ab summary (median over rounds)\n", flush=True)
    print("| width | RS | agg tok/s | ms/pass | per-agent tok/s | ITL p50 ms | ITL p95 ms | exact vs alone | splits | vs RS=0 | vs RS=1 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    med = lambda v, k: round(st.median(x[k] for x in v if x[k] is not None), 2) if any(x[k] is not None for x in v) else None
    for w in widths:
        for m in modes:
            v = res.get((m, w))
            if not v:
                continue
            ag = med(v, "agg_tok_s")
            b0 = med(res[(0, w)], "agg_tok_s") if (0, w) in res else None
            b1 = med(res[(1, w)], "agg_tok_s") if (1, w) in res else None
            print(f"| {w} | {m} | {ag} | {med(v, 'ms_per_pass')} | {med(v, 'per_agent_tok_s')} | {med(v, 'itl_p50_ms')} | {med(v, 'itl_p95_ms')} | "
                  f"{v[0]['exact_vs_alone']} | {' '.join(v[0]['splits']) or '-'} | {round(ag / b0, 3) if ag and b0 else '-'} | {round(ag / b1, 3) if ag and b1 else '-'} |")
    print(f"\nGPU memory after load by mode: {mem}")
    if a.out:
        json.dump({f"{m}:{w}": [{k: x[k] for k in x if k != 'ids'} for x in v] for (m, w), v in res.items()}, open(a.out, "w"), indent=1)
    print("RESULT: DONE", flush=True)


if __name__ == "__main__":
    main()
