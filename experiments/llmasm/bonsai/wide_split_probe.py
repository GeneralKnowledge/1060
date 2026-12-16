#!/usr/bin/env python3
"""Classify the 8- and 16-agent output differences (autotune modes, bundle 2: ids differ from each prompt run alone
at 8 and 16 agents, so the tuner would not pick them): near-tie or genuine.

Above 4 generating agents the agent engine's decode trunk switches from the mat-vec to the GEMM, so a column's logits
can differ in the last bits from the same column decoded alone. This script, on one agent engine (BONSAI_AGENTS=16):
1. reference: each of autotune's 4 prompts (en, code, fr, zh; thinking off) alone on agent 0, greedy, --gen tokens;
2. for N in --widths (8, 16): N agents at once (agent i gets prompt i % 4, no stop tokens, so the width stays N),
   greedy; each agent's first token that differs from its prompt's reference;
3. every run is host-picked (AGEN ... S; the host always takes the first candidate = the argmax), so each step's
   top-64 logits come from the real decoded state. At an agent's first split k, its prompt's alone run and its
   own width-N run share ids[:k] and pick different tokens at k: those two candidate lists are compared.
   (Bundle 3, 5115cac, rebuilt state instead: prompt + ids[:k-1] cold, one forced decode pass. That state is not
   the decoded one, both paths then picked the same token, and the rule judged gaps of a non-split: wrong method.)
   BONSAI_AGENT_PICK_MS=5000 so no pass leaves a slow pick behind (the width stays N).
4. serve_check.tie_report (both top-2 gaps < 0.1 nats, logits within 0.1, picks in each other's top 2).
Prints INFO / SPLIT lines; "SPLIT SUMMARY N: e exact agents, t near-tie, g genuine". RESULT PASS = no genuine split.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve                                   # noqa: E402
import serve_check as sc                       # noqa: E402
from autotune import PROMPTS                   # noqa: E402
from agent_split_probe import Agents           # noqa: E402


class Wide(Agents):
    def aseq(self, ag, toks):   # other agents' token lines may come first while they generate
        self.tx(f"ASEQ {ag} {len(toks)} {','.join(map(str, toks))}")
        while True:
            r = self.rd().split()
            if r[:1] == ["OK"]:
                return
            if r[:1] != ["A"]:
                raise SystemExit(f"FAIL ASEQ {ag} -> {' '.join(r)[:80]}")

    def gen_all(self, jobs, n):
        """jobs {agent: toks}: all at once, n tokens each, no stops, host-picked (argmax) ->
        ({agent: ids}, {agent: [candidates dict per generated token]})"""
        for ag, toks in jobs.items():
            self.aseq(ag, toks)
        for ag in jobs:
            self.tx(f"AGEN {ag} {n} - S")
        ids, cands, done = {ag: [] for ag in jobs}, {ag: [] for ag in jobs}, set()
        while len(done) < len(jobs):
            f = self.rd().split()
            if f[:1] != ["A"]:
                continue
            ag = int(f[1])
            if f[2] == "C":
                c = [(int(x), float(y)) for x, y in (p.split(":") for p in f[3:])]
                cands[ag].append(dict(c))
                ids[ag].append(c[0][0])   # the pick (the engine echoes it as "A a T id")
                self.tx(f"APICK {ag} {c[0][0]}")
            elif f[2] == "DONE":
                done.add(ag)
            elif f[2] == "ERR":
                raise SystemExit("FAIL agent error: " + " ".join(f))
        return ids, cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--widths", default="8,16")
    ap.add_argument("--agent-ctx", type=int, default=2048)
    ap.add_argument("--gen", type=int, default=96)
    ap.add_argument("--prompt-set", default="autotune", choices=["autotune", "multi"],
                    help="multi = multi_bench.py's 4 prompts (the mixed-width agent correctness bench)")
    ap.add_argument("--repeat", action="store_true", help="run every width twice: the two runs must be identical (state check)")
    a = ap.parse_args()
    widths = [int(x) for x in a.widths.split(",")]
    a.agents = max(widths)
    meta = serve.gguf_meta(a.model)
    tok = serve.Tokenizer(meta)
    P = PROMPTS
    if a.prompt_set == "multi":
        import multi_bench
        P = {f"m{i}": t for i, t in enumerate(multi_bench.PROMPTS)}
    langs = list(P)
    prompts = [tok.encode(serve.render_fallback([{"role": "user", "content": P[l]}], enable_thinking=False)) for l in langs]
    print(f"prompts {langs}: {[len(p) for p in prompts]} tokens; widths {widths}; {a.gen} tokens each", flush=True)
    os.environ.setdefault("BONSAI_AGENT_PICK_MS", "5000")
    E = Wide(a)
    ref, rc = [], []
    for p in prompts:
        ids, c = E.gen_all({0: p}, a.gen)
        ref.append(ids[0]); rc.append(c[0])
    bad = 0
    # alone again: the engine must reproduce its own reference (anything else = state carried between runs)
    for pi, p in enumerate(prompts):
        ids, _ = E.gen_all({1 % a.agents: p}, a.gen)
        if ids[1 % a.agents] != ref[pi]:
            k = next((j for j in range(min(len(ids[1 % a.agents]), len(ref[pi]))) if ids[1 % a.agents][j] != ref[pi][j]), None)
            print(f"STATE prompt {langs[pi]}: alone on agent {1 % a.agents} differs from alone on agent 0 at token {k}", flush=True); bad += 1
    print(f"STATE alone on another agent slot: {'all identical' if not bad else 'DIFFERENT'}", flush=True)
    for N in widths:
        got, gc = E.gen_all({i: prompts[i % len(prompts)] for i in range(N)}, a.gen)
        if a.repeat:
            got2, _ = E.gen_all({i: prompts[i % len(prompts)] for i in range(N)}, a.gen)
            same = all(got2[i] == got[i] for i in range(N))
            print(f"STATE width {N} run twice: {'identical' if same else 'DIFFERENT'}", flush=True)
            bad += not same
        res = [0, 0, 0]
        for i in range(N):
            pi = i % len(prompts)
            r, g = ref[pi], got[i]
            k = next((j for j in range(min(len(r), len(g))) if r[j] != g[j]), None)
            if k is None:
                res[0] += 1
                continue
            if k >= len(rc[pi]) or k >= len(gc[i]):
                raise SystemExit(f"FAIL agent {i}: no candidates at token {k}")
            tie = sc.tie_report(f"width {N}, agent {i} ({langs[pi]}) at token {k}", rc[pi][k], gc[i][k],
                                la="alone", lb=f"{N} agents")
            res[1 if tie else 2] += 1
            # numeric vs state: arithmetic-order effects move logits by hundredths; a wrong state moves them by much more
            ca, cb = rc[pi][k], gc[i][k]
            common = [t for t in sorted(ca, key=lambda t: -ca[t])[:16] if t in cb]
            dmax = max(abs(ca[t] - cb[t]) for t in common) if common else float("inf")
            kind = "near-tie" if tie else ("GENUINE (numeric: logits within 0.5)" if dmax < 0.5 else "GENUINE (STATE SUSPECT: logits differ by %.2f)" % dmax)
            print(f"SPLIT width {N} agent {i} {langs[pi]}@{k}: alone {r[k]} vs {g[k]}: {kind}", flush=True)
        print(f"SPLIT SUMMARY {N}: {res[0]} exact agents, {res[1]} near-tie, {res[2]} genuine", flush=True)
        bad += res[2]
    E.quit()
    print("RESULT:", "PASS" if not bad else f"FAIL ({bad} agents with a genuine split)")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
