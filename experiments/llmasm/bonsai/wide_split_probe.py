#!/usr/bin/env python3
"""Classify the 8- and 16-agent output differences (autotune modes, bundle 2: ids differ from each prompt run alone
at 8 and 16 agents, so the tuner would not pick them): near-tie or genuine.

Above 4 generating agents the agent engine's decode trunk switches from the mat-vec to the GEMM, so a column's logits
can differ in the last bits from the same column decoded alone. This script, on one agent engine (BONSAI_AGENTS=16):
1. reference: each of autotune's 4 prompts (en, code, fr, zh; thinking off) alone on agent 0, greedy, --gen tokens;
2. for N in --widths (8, 16): N agents at once (agent i gets prompt i % 4, no stop tokens, so the width stays N),
   greedy; each agent's first token that differs from its prompt's reference;
3. per distinct (prompt, k) split: the next-token logits at position k on both kernel paths, from the same state:
   agent 0 gets prompt + ref[:k-1], the host forces ref[k-1] (AGEN ... S, APICK), and the DECODE pass that follows
   gives the top-64 logits for position k. Once alone (width 1: mat-vec trunk) and once while N - 1 filler agents
   generate (width N: the default policy's trunk). k = 0 (a split at the prompt's own pass) is compared the same
   way on the prefill pass.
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
        """jobs {agent: toks}: all at once, n tokens each, no stops -> {agent: ids}"""
        for ag, toks in jobs.items():
            self.aseq(ag, toks)
        for ag in jobs:
            self.tx(f"AGEN {ag} {n} -")
        ids, done = {ag: [] for ag in jobs}, set()
        while len(done) < len(jobs):
            f = self.rd().split()
            if f[:1] != ["A"]:
                continue
            ag = int(f[1])
            if f[2] == "T":
                ids[ag].append(int(f[3]))
            elif f[2] == "DONE":
                done.add(ag)
            elif f[2] == "ERR":
                raise SystemExit("FAIL agent error: " + " ".join(f))
        return ids

    def fill(self, fillers, toks):
        """fillers generate (long) until stopped; returns once each has produced 2 tokens"""
        for ag in fillers:
            self.aseq(ag, toks)
        for ag in fillers:
            self.tx(f"AGEN {ag} 1500 -")
        got = {ag: 0 for ag in fillers}
        while min(got.values()) < 2:
            f = self.rd().split()
            if f[:1] == ["A"] and f[2] == "T" and int(f[1]) in got:
                got[int(f[1])] += 1

    def unfill(self, fillers):
        for ag in fillers:
            self.tx(f"ASTOP {ag}")
        left = set(fillers)
        while left:
            f = self.rd().split()
            if f[:1] == ["A"] and f[2] == "DONE":
                left.discard(int(f[1]))

    def forced(self, prompt, ref, k):
        """top-64 logits for position k: prompt + ref[:k-1] cold, force ref[k-1], the decode pass after it"""
        toks = prompt + ref[:max(k - 1, 0)]
        self.aseq(0, toks)
        self.tx(f"AGEN 0 {2 if k else 1} - S")
        n, cands = 0, None
        while True:
            f = self.rd().split()
            if f[:1] != ["A"] or int(f[1]) != 0:
                continue
            if f[2] == "C":
                c = [(int(x), float(y)) for x, y in (p.split(":") for p in f[3:])]
                if (k and n == 1) or (not k and n == 0):
                    cands = dict(c)
                self.tx(f"APICK 0 {ref[k - 1] if (k and n == 0) else c[0][0]}")
                n += 1
            elif f[2] == "DONE":
                return cands
            elif f[2] == "ERR":
                raise SystemExit("FAIL agent error: " + " ".join(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--widths", default="8,16")
    ap.add_argument("--agent-ctx", type=int, default=2048)
    ap.add_argument("--gen", type=int, default=96)
    a = ap.parse_args()
    widths = [int(x) for x in a.widths.split(",")]
    a.agents = max(widths)
    meta = serve.gguf_meta(a.model)
    tok = serve.Tokenizer(meta)
    langs = list(PROMPTS)
    prompts = [tok.encode(serve.render_fallback([{"role": "user", "content": PROMPTS[l]}], enable_thinking=False)) for l in langs]
    print(f"prompts {langs}: {[len(p) for p in prompts]} tokens; widths {widths}; {a.gen} tokens each", flush=True)
    E = Wide(a)
    ref = [E.gen_all({0: p}, a.gen)[0] for p in prompts]
    bad = 0
    for N in widths:
        got = E.gen_all({i: prompts[i % len(prompts)] for i in range(N)}, a.gen)
        splits = {}
        exact = 0
        for i in range(N):
            pi = i % len(prompts)
            r, g = ref[pi], got[i]
            k = next((j for j in range(min(len(r), len(g))) if r[j] != g[j]), None)
            if k is None:
                exact += 1
            else:
                splits.setdefault((pi, k), []).append(i)
        print(f"INFO width {N}: {exact}/{N} agents exact; splits (prompt, token): "
              + (", ".join(f"{langs[pi]}@{k} (agents {ags})" for (pi, k), ags in sorted(splits.items())) or "none"), flush=True)
        res = [exact, 0, 0]
        for (pi, k), ags in sorted(splits.items()):
            c1 = E.forced(prompts[pi], ref[pi], k)                 # width 1
            fillers = list(range(1, N))
            E.fill(fillers, prompts[(pi + 1) % len(prompts)])
            cN = E.forced(prompts[pi], ref[pi], k)                 # width N
            E.unfill(fillers)
            if c1 is None or cN is None:
                raise SystemExit("FAIL no candidates from the engine (AGEN ... S)")
            tie = sc.tie_report(f"width {N}, {langs[pi]} at token {k}", c1, cN, la="alone (mat-vec trunk)", lb=f"{N} agents")
            res[1 if tie else 2] += len(ags)
            print(f"SPLIT width {N} {langs[pi]}@{k}: {'near-tie' if tie else 'GENUINE'} ({len(ags)} agents)", flush=True)
        print(f"SPLIT SUMMARY {N}: {res[0]} exact agents, {res[1]} near-tie, {res[2]} genuine", flush=True)
        bad += res[2]
    E.quit()
    print("RESULT:", "PASS" if not bad else f"FAIL ({bad} agents with a genuine split)")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
