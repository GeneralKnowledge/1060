#!/usr/bin/env python3
"""8 and 16 agents on one GPU (agent table + GEMM decode, multi_agent.h): correctness, speed, fairness, memory.

    python3 scale_bench.py --model 9B-Q2_0.gguf --agents 8 --ctx 8192 [--gen 128]
    python3 scale_bench.py --model 9B-Q2_0.gguf --agents 16 --ctx 4096

One engine load (BONSAI_AGENTS=N). Prompts of mixed length: short questions (~30-60 tokens), harness tasks with a
~700-token system prompt, and long documents (~1.5-2K tokens), N different prompts.

  1 crossover: the same 4 prompts at 4 agents with the mat-vec trunk (AGEMM 5) and with the GEMM trunk (AGEMM 1),
    then N agents with the 8-column GEMM tiles (AGEMM 1 0) and the 16-column tiles (AGEMM 1 9): ms per pass and
    tok/s by width (STAT). These are speed runs; ids are compared in 2.
  2 correctness with uniform kernels (AGEMM 1 9: every pass uses the 16-column GEMM, whatever the number of
    agents): each prompt alone = the reference; all N at once; N staggered (half start, the rest join one by one
    while the others decode, long prompts among them). Every agent's ids must equal its reference (exact).
  3 default policy (mat-vec up to 4 agents, GEMM above): all N at once and staggered; ids vs the reference are
    INFO (a pass's kernels depend on how many agents run, so near-ties may split), plus speed.
  Fairness (staggered runs): each running agent's decode rate before a join and while the newcomer's prompt is
  processed, the newcomer's TTFT; per-agent rate min / median / max.
  Memory: nvidia-smi after loading (all memory is reserved at start) and at the end.
"""
import argparse
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_bench as mb   # noqa: E402

LONG_DOC = ("Background notes for the budget-tracker project. " + " ".join(
    f"Section {i}: the module budget/part{i}.py stores rows as (date, category, amount_cents, note); it validates dates in "
    f"ISO format, rejects amounts over one million, and its tests live in tests/test_part{i}.py with {3 + i % 4} cases." for i in range(40)))


def prompts(tok, serve, n, ctx, gen):
    out, kinds = [], []
    for i in range(n):
        k = i % 4
        if k in (0, 2):
            m = [{"role": "user", "content": mb.PROMPTS[(i // 2) % len(mb.PROMPTS)] + f" (request {i})"}]
            kinds.append("short")
        elif k == 1:
            m = [{"role": "system", "content": mb.SYSTEM}, {"role": "user", "content": mb.TASKS[(i // 4) % len(mb.TASKS)] + f" (request {i})"}]
            kinds.append("task")
        else:
            m = [{"role": "user", "content": LONG_DOC[: 4000 + 1500 * ((i // 4) % 3)] + f"\n\nRequest {i}: list the modules whose tests have 5 or 6 cases."}]
            kinds.append("long")
        t = tok.encode(serve.render_fallback(m, enable_thinking=False))
        out.append(t[-(ctx - gen - 64):] if len(t) > ctx - gen - 64 else t)   # fits the agent context
    return out, kinds


class Eng(mb.Agents):
    def cmd(self, s):
        self.e.send(s)
        while True:
            ln = self.e.rd()
            if ln.startswith("OK"):
                return ln
            if not ln.startswith("["):
                raise SystemExit(f"{s} -> {ln}")

    def go(self, jobs, label, G, extra=None, gens=None):
        """jobs: [(agent, prompt index, join_after)] join_after = None or (agent, n tokens). Returns ids, records.
        extra: {prompt index: text added to its ASEQ (e.g. "K 640")}; self.how[prompt index] = where its reuse came from."""
        extra, gens = extra or {}, gens or {}
        if not hasattr(self, "how"):
            self.how = {}
        s0 = self.stat()
        T0 = time.time()
        ids = {ag: [] for ag, _, _ in jobs}
        times = {ag: [] for ag, _, _ in jobs}
        rec = {}
        started = {}

        def start(group):
            for ag, pi in group:
                t = mb.TOKS[pi]
                self.e.send(f"ASEQ {ag} {len(t)} {','.join(map(str, t))}" + (f" {extra[pi]}" if pi in extra else ""))
                while True:
                    ln = self.e.rd()
                    if ln.startswith("OK"):
                        self.how[pi] = ln.split()[-1]
                        break
                    if ln.startswith("A "):
                        handle(ln)
                        continue
                    if not ln.startswith("["):
                        raise SystemExit(f"ASEQ -> {ln}")
            self.e.send("\n".join(f"AGEN {ag} {gens.get(pi, G)} -" for ag, pi in group))
            for ag, _ in group:
                started[ag] = time.time()

        def handle(ln):
            f = ln.split()
            ag = int(f[1])
            if f[2] == "T":
                ids[ag].append(int(f[3]))
                times[ag].append(time.time())
            elif f[2] == "DONE":
                n, pms, dms = int(f[3]), float(f[6]), float(f[7])
                rec[ag] = dict(n=n, ttft=pms, tps=(n - 1) / (dms / 1e3) if dms > 0 else 0)
            elif f[2] == "ERR":
                raise SystemExit(ln)

        start([(ag, pi) for ag, pi, after in jobs if after is None])
        while len(rec) < len(jobs):
            ln = self.e.rd()
            if ln.startswith("A "):
                handle(ln)
            elif ln.startswith("ERR"):
                raise SystemExit(ln)
            for ag, pi, after in jobs:
                if ag not in started and after and len(ids[after[0]]) >= after[1]:
                    start([(ag, pi)])
        wall = time.time() - T0
        s1 = self.stat()
        widths = []
        for w in range(len(s1[0])):
            dp, dm = s1[0][w] - s0[0][w], s1[1][w] - s0[1][w]
            if dp:
                widths.append(f"{w + 1}: {dp} x {dm / dp:.1f} ms = {(w + 1) * dp / (dm / 1e3):.1f} tok/s")
        tot = sum(r["n"] for r in rec.values())
        rates = sorted(r["tps"] for r in rec.values())
        print(f"  {label}: wall {wall:.1f} s, {tot} tokens = {tot / wall:.1f} tok/s total incl. prompts; per-agent decode "
              f"min {rates[0]:.1f} / median {statistics.median(rates):.1f} / max {rates[-1]:.1f} tok/s; passes by width: {'; '.join(widths)}", flush=True)
        # fairness: for each join, the decode rate of the agents already running before it and while its prompt runs
        for ag, pi, after in jobs:
            if not after or ag not in started:
                continue
            tj = started[ag]
            tf = times[ag][0] if times[ag] else tj
            bef, dur = [], []
            for o in ids:
                if o == ag or not times[o]:
                    continue
                tb = [t for t in times[o] if tj - 3 <= t < tj]
                td = [t for t in times[o] if tj <= t < tf]
                if len(tb) > 1:
                    bef.append((len(tb) - 1) / (tb[-1] - tb[0]))
                if len(td) > 1:
                    dur.append((len(td) - 1) / (td[-1] - td[0]))
            fmt = lambda v: f"{statistics.mean(v):.1f}" if v else "-"
            print(f"    join agent {ag} ({len(mb.TOKS[pi])}-token prompt): TTFT {rec[ag]['ttft']:.0f} ms; running agents' decode "
                  f"{fmt(bef)} tok/s before, {fmt(dur)} while it prefilled", flush=True)
        self.last = dict(times=times, started=started, wall=wall, t0=T0, rec=rec)   # for join_bench
        return {pi: ids[ag] for ag, pi, _ in jobs}, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--engine", default="")
    a = ap.parse_args()
    N, G = a.agents, a.gen
    a.slots = N
    a.engine_cmd = a.engine.split() if a.engine else [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin")]
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    P, kinds = prompts(tok, serve, N, a.ctx, G)
    mb.TOKS = P + [tok.encode(serve.render_fallback([{"role": "user", "content": p}], enable_thinking=False)) for p in mb.PROMPTS]
    base4 = list(range(N, N + 4))
    print(f"== scale_bench: {N} agents x {a.ctx} context, {G} tokens each; prompts {', '.join(f'{k} {len(t)}' for k, t in zip(kinds, P))}; "
          f"GPU memory before: {mb.gpu_mem()}", flush=True)
    E = Eng(a)
    print(f"  GPU memory with {N} agents loaded (all reserved): {E.mem}", flush=True)
    bad, info = 0, [0, 0]
    print("== 1. crossover: 4 agents mat-vec vs GEMM; N agents with 8- vs 16-column GEMM tiles", flush=True)
    E.cmd("AGEMM 5 0")
    E.go([(j, base4[j], None) for j in range(4)], "4 agents, mat-vec trunk", G)
    E.cmd("AGEMM 1 0")
    E.go([(j, base4[j], None) for j in range(4)], "4 agents, GEMM trunk (8-column tiles)", G)
    E.go([(j, j, None) for j in range(N)], f"{N} agents, GEMM 8-column tiles where <= 8", G)
    E.cmd("AGEMM 1 9")
    E.go([(j, j, None) for j in range(N)], f"{N} agents, GEMM 16-column tiles", G)
    print("== 2. correctness with uniform kernels (AGEMM 1 9): alone vs together vs staggered joins", flush=True)
    ref = {}
    for i in range(N):
        got, _ = E.go([(0, i, None)], f"alone, prompt {i} ({kinds[i]})", G)
        ref.update(got)
    both = [("all at once", [(j, j, None) for j in range(N)]),
            ("staggered joins", [(j, j, None if j < N // 2 else (j - N // 2, G // 4)) for j in range(N)]),
            ("other slots", [(N - 1 - j, j, None) for j in range(N)])]
    for label, jobs in both:
        got, _ = E.go(jobs, label, G)
        for pi, ids in got.items():
            s = mb.first_split(ids, ref[pi])
            if s is not None:
                bad += 1
                print(f"  CHECK {label}, prompt {pi} ({kinds[pi]}) vs alone: SPLIT at token {s}", flush=True)
        print(f"  CHECK {label}: {sum(mb.first_split(ids, ref[pi]) is None for pi, ids in got.items())}/{len(got)} exact vs alone", flush=True)
    print("== 3. default policy (mat-vec up to 4 agents, GEMM above): speed; ids vs 2's reference = INFO", flush=True)
    E.cmd("AGEMM 5 0")
    for label, jobs in both[:2]:
        got, _ = E.go(jobs, f"default policy, {label}", G)
        for pi, ids in got.items():
            info[mb.first_split(ids, ref[pi]) is not None] += 1
    print(f"  INFO default policy vs uniform-kernel reference: {info[0]} exact, {info[1]} split (near-ties expected: kernels change with the number of agents)", flush=True)
    print(f"  GPU memory at the end (used,total MiB): {mb.gpu_mem()}", flush=True)
    E.e.quit()
    print(f"RESULT: {'PASS' if not bad else 'FAIL'} ({N} agents)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
