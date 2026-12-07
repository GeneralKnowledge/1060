#!/usr/bin/env python3
"""Classify where a 9B agent's greedy answer differs from the default engine's (run_table.sh found ours-agents4
splitting from ours-plain even with one conversation, 2026-12-07): near-tie or genuine.

    python3 agent_split_probe.py --model 9B-Q2_0.gguf [--agents 4] [--agent-ctx 8192] [--gen 256]

For each of table_bench.py's 4 prompts (rendered with serve.py's template, thinking off, as serve.py does):
1. the default engine (bonsai_serve, no MTP) greedy ids, and the agent engine (BONSAI_AGENTS=N, the prompt alone
   on agent 0) greedy ids;
2. at the first differing token k, both engines' top-64 logits for the next token after prompt + ids[:k]
   (cold runs: the default engine after RESET, the agent engine on another agent);
3. serve_check's near-tie rule (both top-2 gaps < 0.1 nats, logits within 0.1, picks in each other's top 2).
Prints INFO lines per prompt and "SPLIT SUMMARY: e exact, t near-tie, g genuine". RESULT: PASS unless genuine.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve                                   # noqa: E402
import serve_check as sc                       # noqa: E402
from table_bench import PROMPTS                # noqa: E402


class Agents:
    def __init__(self, a):
        env = dict(os.environ, BONSAI_AGENTS=str(a.agents), BONSAI_AGENT_CTX=str(a.agent_ctx))
        env.pop("BONSAI_MTP", None)
        exe = os.environ.get("BONSAI_AGENTS_EXE") or os.environ.get("BONSAI_SERVE_EXE") or os.path.join(HERE, "bonsai_serve")
        self.p = subprocess.Popen([exe, a.model, os.path.join(HERE, "bonsai_kernels.cubin"), str(a.agent_ctx)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, bufsize=0)
        while not self.rd().startswith("READY"):
            pass

    rd = sc.Eng.rd
    tx = sc.Eng.tx

    def run(self, ag, toks, n, stops, pick=False):
        """prompt toks on agent ag, n tokens; pick: host-picked (returns the first token's top-64 logits too)"""
        self.tx(f"ASEQ {ag} {len(toks)} {','.join(map(str, toks))}")
        r = self.rd().split()
        assert r[0] == "OK", r
        self.tx(f"AGEN {ag} {n} {','.join(map(str, stops)) or '-'}" + (" S" if pick else ""))
        ids, cands = [], None
        while True:
            f = self.rd().split()
            if f[:1] != ["A"] or int(f[1]) != ag:
                continue
            if f[2] == "T":
                ids.append(int(f[3]))
            elif f[2] == "C":
                c = [(int(x), float(y)) for x, y in (p.split(":") for p in f[3:])]
                if cands is None:
                    cands = dict(c)
                self.tx(f"APICK {ag} {c[0][0]}")
            elif f[2] == "DONE":
                return ids, cands
            elif f[2] == "ERR":
                raise SystemExit("FAIL agent error: " + " ".join(f))

    def quit(self):
        try:
            self.tx("QUIT"); self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--agent-ctx", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=256)
    a = ap.parse_args()
    meta = serve.gguf_meta(a.model)
    tok, tmpl = serve.Tokenizer(meta), serve.Template(meta)
    stops = sorted({t for s in ("<|im_end|>", "<|endoftext|>") for t in tok.encode(s, special=True)})
    prompts = [tok.encode(tmpl.render([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False), special=True)
               for p in PROMPTS]
    print(f"template: {tmpl.kind}; prompts {[len(p) for p in prompts]} tokens; stops {stops}", flush=True)

    e = sc.Eng(argparse.Namespace(model=a.model, mtp="", nd=0, ctx=8192))
    ref = []
    for p in prompts:
        e.tx("RESET"); e.rd(); e.seq(p); ids, _ = e.gen("G", a.gen, stops); ref.append(ids)
    e.tx("QUIT"); e.p.wait(timeout=30)
    ag = Agents(a)
    got = [ag.run(0, p, a.gen, stops)[0] for p in prompts]
    splits = []
    for i, (r, g) in enumerate(zip(ref, got)):
        k = next((j for j in range(min(len(r), len(g))) if r[j] != g[j]), None)
        if k is None:
            print(f"INFO prompt {i}: exact ({len(r)} vs {len(g)} tokens)", flush=True)
        else:
            print(f"INFO prompt {i}: first split at generated token {k} (default {r[k]}, agent {g[k]})", flush=True)
            splits.append((i, k))
    probes = {}
    for i, k in splits:
        _, probes[(i, "agent")] = ag.run(1, prompts[i] + ref[i][:k], 1, stops, pick=True)
        if probes[(i, "agent")] is None:
            raise SystemExit("FAIL the agent engine sent no candidates (AGEN ... S)")
    ag.quit()
    e = sc.Eng(argparse.Namespace(model=a.model, mtp="", nd=0, ctx=8192))
    res = [len(prompts) - len(splits), 0, 0]
    for i, k in splits:
        c_def = sc.probe(e, prompts[i] + ref[i][:k])
        tie = sc.tie_report(f"prompt {i} at token {k}", c_def, probes[(i, "agent")], la="default engine", lb="agent engine")
        res[1 if tie else 2] += 1
        print(f"INFO prompt {i}: {'near-tie' if tie else 'GENUINE'}", flush=True)
    e.tx("QUIT"); e.p.wait(timeout=30)
    print(f"SPLIT SUMMARY: {res[0]} exact, {res[1]} near-tie, {res[2]} genuine (agents {a.agents}, agent ctx {a.agent_ctx})")
    print("RESULT:", "PASS" if not res[2] else "FAIL (genuine split)")
    return 0 if not res[2] else 1


if __name__ == "__main__":
    sys.exit(main())
