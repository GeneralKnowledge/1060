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

Paired follow-up (user 2026-12-13, run_ra_paired.sh): --rounds 6 --modes 1,2 --widths 5,6,7,8 adds, per width, the
paired RS=2/RS=1 throughput ratio per round (adjacent engine loads) with mean, SD and a 95% t-interval.
--classify: every split from the first round is classified in that mode's engine: the prompt runs alone in pick mode
(AGEN .. S: the host receives the candidates of every token and picks the top one, so the ids are the normal solo
ids), and at the split position the solo top-2 logit gap is recorded. near-tie = the grouped token is the solo
runner-up and the gap < 0.1 (nats; the logit gap equals the log-probability gap); otherwise genuine.
(Fixed 2026-12-13: pick mode prints no "A a T" lines, so the first version collected no ids and every split came
back unclassified. Classification alone: --rounds 1 --modes 1,2 --widths 5,6,7,8 --classify, a few minutes.)
--prof: one more engine per mode with BONSAI_AGENT_PROFILE=1: APROF over a run at each width, GPU us per kernel.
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


def solo_gap(E, pi, s, G):
    """prompt pi alone on agent 0 in pick mode up to token s; returns (top-2 candidates at s, ids)"""
    t = mb.TOKS[pi]
    E.e.send(f"ASEQ 0 {len(t)} {','.join(map(str, t))}")
    while not (ln := E.e.rd()).startswith("OK"):
        if not ln.startswith("["):
            raise SystemExit(f"ASEQ -> {ln}")
    E.e.send(f"AGEN 0 {s + 1} - S")
    ids, top2 = [], None
    while True:
        ln = E.e.rd()
        f = ln.split()
        if ln.startswith("A 0 C"):
            c = [(int(x.split(":")[0]), float(x.split(":")[1])) for x in f[3:5]]
            if len(ids) == s:
                top2 = c
            E.e.send(f"APICK 0 {c[0][0]}")
            ids.append(c[0][0])   # pick mode prints no "A 0 T" line: the picked token is the generated one
        elif ln.startswith("A 0 DONE"):
            return top2, ids
        elif ln.startswith("A 0 ERR") or ln.startswith("ERR"):
            raise SystemExit(ln)


def prof(E, w, G):
    """APROF over one run of w agents; returns the PROF lines"""
    E.e.send("APROF 1000")
    while not (ln := E.e.rd()).startswith("OK"):
        if ln.startswith("ERR"):
            return [ln]
    E.go([(j, j, None) for j in range(w)], f"{w} agents (profiled)", G)
    E.e.send("APROF")
    out = []
    while True:
        ln = E.e.rd()
        if ln.startswith("OK prof") or ln.startswith("ERR"):
            return out
        if ln.startswith("PROF"):
            out.append(ln)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--widths", default="3,4,5,6,7,8")
    ap.add_argument("--modes", default="0,1,2")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--out", default="")
    ap.add_argument("--classify", action="store_true")
    ap.add_argument("--prof", action="store_true")
    ap.add_argument("--tie", type=float, default=0.1)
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
    classified, pending = {}, []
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
                if a.classify and (m, w) not in classified and splits:   # first run of this mode: classify after all widths
                    classified[(m, w)] = []
                    pending.append((w, list(splits), ids))
            for w, splits, ids in pending:
                for sp in splits:
                    pi, sp_at = int(sp[1:].split("@")[0]), int(sp.split("@")[1])
                    top2, sids = solo_gap(E, pi, sp_at, a.gen)
                    g = ids[pi][sp_at] if sp_at < len(ids[pi]) else None
                    same_prefix = sids[:sp_at] == alone[m][pi][:sp_at]
                    if not top2 or len(top2) < 2:
                        kind = "unclassified (no candidates)"
                    else:
                        gap = top2[0][1] - top2[1][1]
                        kind = (f"near-tie (gap {gap:.4f})" if g == top2[1][0] and gap < a.tie else
                                f"GENUINE (grouped {g}, solo top-2 {top2}, gap {gap:.4f})")
                    line = f"RS={m} w={w} prompt {pi} token {sp_at}: {kind}; solo prefix {'matches' if same_prefix else 'DIFFERS'}"
                    classified[(m, w)].append(line)
                    print(f"  SPLIT {line}", flush=True)
            pending.clear()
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
    if 1 in modes and 2 in modes and a.rounds >= 2:
        print("\n## paired RS=2 / RS=1 aggregate tok/s, per round (adjacent engine loads)\n")
        print("| width | rounds | ratios | mean | SD | 95% CI (t) |")
        print("|---|---|---|---|---|---|")
        T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
        for w in widths:
            v1, v2 = res.get((1, w), []), res.get((2, w), [])
            rr = [y["agg_tok_s"] / x["agg_tok_s"] for x, y in zip(v1, v2) if x["agg_tok_s"] and y["agg_tok_s"]]
            if len(rr) < 2:
                continue
            mu, sd = st.mean(rr), st.stdev(rr)
            h = T.get(len(rr) - 1, 2.0) * sd / len(rr) ** 0.5
            print(f"| {w} | {len(rr)} | {' '.join(f'{x:.4f}' for x in rr)} | {mu:.4f} | {sd:.4f} | {mu - h:.4f} .. {mu + h:.4f} |")
    if classified:
        print("\n## split classification (solo top-2 gap at the split token)\n")
        for v in classified.values():
            for ln in v:
                print(f"- {ln}")
    if a.prof:
        print("\n## whole-pass profile by width (BONSAI_AGENT_PROFILE=1, one engine per mode)\n")
        os.environ["BONSAI_AGENT_PROFILE"] = "1"
        for m in modes:
            os.environ["BONSAI_AGENT_PTQ1_RS"] = str(m)
            E = sb.Eng(a)
            for w in widths:
                for ln in prof(E, w, a.gen):
                    print(f"RS={m} w={w} {ln}", flush=True)
            E.e.quit()
            time.sleep(3)
        os.environ.pop("BONSAI_AGENT_PROFILE", None)
    if a.out:
        json.dump({f"{m}:{w}": [{k: x[k] for k in x if k != 'ids'} for x in v] for (m, w), v in res.items()}, open(a.out, "w"), indent=1)
    print("RESULT: DONE", flush=True)


if __name__ == "__main__":
    main()
