#!/usr/bin/env python3
"""Several 9B agents on one GPU (bonsai_serve BONSAI_AGENTS=N, multi_agent.h): speed, memory and correctness.

    python3 multi_bench.py --model 9B-Q2_0.gguf [--mtp 9B-PQ2_0-MTP.gguf] [--gen 192] [--ctx 8192]

1. the stock server engine (one conversation, MTP off) on every prompt: reference ids and tok/s
   (and with --mtp the everyday MTP setup, speed only)
2. the agent engine with N = 4 slots: every prompt alone (1 agent), then 2, 3 and 4 agents at once, then a
   staggered run (agents join while others are generating). Each agent's ids are compared with its prompt
   run alone and with the stock engine: exact, or the first split position (no logits here; splits get
   classified with split_arbiter-style follow-ups, not counted as near-ties).
Speed: per-agent decode tok/s (from its first to last token) and aggregate tok/s of the lockstep passes by
width (STAT: tokens / pass time), plus the wall-clock throughput of each phase. GPU memory from nvidia-smi.
Prints RESULT: PASS when every agent run is token-identical to the same prompt alone.
--engine CMD runs a different engine binary (the CPU self-test passes a fake).
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PROMPTS = [
    "Here is a short story opening. Continue it for a few paragraphs, keeping the tone.\n\nThe lighthouse keeper had not "
    "spoken to anyone in eleven days when the boat appeared.",
    "Write a Python function that parses a CSV file of transactions (date, amount, category) and returns the total "
    "spent per category per month. Include type hints and a short docstring.",
    "Explain step by step how to solve: a train leaves at 9:40 and travels 210 km at 84 km/h, then waits 25 minutes, "
    "then travels 96 km at 72 km/h. When does it arrive?",
    "You are a planning agent. Break the task 'build a command-line budget tracker with tests' into 5 small subtasks "
    "that independent helper agents could do in parallel. For each, give the files it touches and how to test it.",
]


# a harness-style system prompt shared by every agent (shared-prefix test)
TOOLS = ["read_file(path)", "write_file(path, text)", "run_tests(pattern)", "search(regex, glob)", "list_dir(path)",
         "apply_patch(diff)", "run_shell(cmd, timeout)", "ask_planner(question)", "report(summary)", "spawn_helper(task)"]
SYSTEM = ("You are one of several helper agents working in parallel on a software project. A planner splits the user's "
          "request into small subtasks and hands each to a free agent. Work only on your subtask, keep changes small, and "
          "report what you did.\n\nTools (call one per message as JSON {\"tool\": name, \"args\": {...}}):\n" +
          "".join(f"{i + 1}. {t}: " + ["reads a UTF-8 file and returns its text with line numbers",
                                      "replaces a file; create parent directories first with run_shell",
                                      "runs pytest on matching tests and returns failures with tracebacks",
                                      "searches the repository and returns matching lines with file names",
                                      "lists files and folders with sizes", "applies a unified diff; fails on conflicts",
                                      "runs a shell command in the project folder; no network",
                                      "asks the planner a question when the subtask is unclear",
                                      "ends your turn with a short summary for the planner",
                                      "asks the planner to give part of your subtask to another agent"][i] + "\n"
                  for i, t in enumerate(TOOLS)) +
          "\nRules:\n" + "".join(f"- Rule {i + 1}: {r}\n" for i, r in enumerate([
              "read the files you change before changing them", "run the tests after every change",
              "never delete tests to make them pass", "prefer the standard library", "write type hints",
              "keep functions under forty lines", "explain failures you cannot fix", "do not touch files owned by other agents",
              "ask the planner before adding a dependency", "stop after three failed attempts and report"] * 4)))
TASKS = ["Subtask: add a function parse_amount(text) to budget/money.py that accepts '12.50', '£12.50' and '-3' and returns cents.",
         "Subtask: write tests in tests/test_report.py for monthly_totals() covering an empty file and two categories.",
         "Subtask: the CLI command 'budget add' crashes on a missing --date; make it default to today and add a test.",
         "Subtask: review budget/storage.py for bugs in how it appends rows to the CSV and list them with line numbers."]


def gpu_mem():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "n/a"


class Proc:
    def __init__(self, cmd, env):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, bufsize=0)
        self.buf = b""

    def rd(self):
        while b"\n" not in self.buf:
            d = self.p.stdout.read1(65536) if hasattr(self.p.stdout, "read1") else os.read(self.p.stdout.fileno(), 65536)
            if not d:
                raise SystemExit(f"engine exited (rc {self.p.poll()})")
            self.buf += d
        ln, self.buf = self.buf.split(b"\n", 1)
        return ln.decode(errors="replace")

    def send(self, s):
        self.p.stdin.write((s + "\n").encode()); self.p.stdin.flush()

    def ready(self, tag):
        t0 = time.time()
        while True:
            ln = self.rd()
            if ln.startswith("["):
                if "agents]" in ln or "buffers" in ln or "uploaded" in ln:
                    print(f"  {tag}: {ln}", flush=True)
                continue
            if ln.startswith("READY"):
                print(f"  {tag}: ready in {time.time() - t0:.1f} s ({ln}); GPU memory used/total MiB: {gpu_mem()}", flush=True)
                return ln.split()
            print(f"  {tag}: {ln}", flush=True)

    def quit(self):
        try:
            self.send("QUIT"); self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


def stock_run(a, env_extra, prompts, tag):
    env = dict(os.environ); env.pop("BONSAI_AGENTS", None); env.pop("BONSAI_MTP", None); env.update(env_extra)
    e = Proc(a.engine_cmd + [str(max(a.ctx, 4096))], env)
    e.ready(tag)
    out = []
    for i, t in enumerate(prompts):
        e.send("RESET")
        while not e.rd().startswith("OK"): pass
        e.send(f"SEQ {len(t)} - {','.join(map(str, t))}")
        ln = e.rd()
        while ln.startswith("["): ln = e.rd()
        if not ln.startswith("OK"): raise SystemExit(f"{tag}: SEQ -> {ln}")
        e.send(f"GEN G {a.gen} -")
        ids = []
        while True:
            ln = e.rd()
            if ln.startswith("T "): ids += [int(x) for x in ln.split()[1:]]
            elif ln.startswith("DONE"):
                f = ln.split(); n, dec_ms = int(f[1]), float(f[5])
                tps = (n - 1) / (dec_ms / 1e3) if dec_ms > 0 else 0
                print(f"  {tag} prompt {i}: {n} tokens, prompt {len(t)} tok, TTFT {float(f[4]):.0f} ms, decode {tps:.1f} tok/s", flush=True)
                out.append((ids[:a.gen], tps)); break
            elif not ln.startswith("["): raise SystemExit(f"{tag}: {ln}")
    e.quit()
    return out


class Agents:
    def __init__(self, a):
        env = dict(os.environ); env.pop("BONSAI_MTP", None)
        env.update(getattr(a, "env", {}))   # e.g. mtp_bench: BONSAI_AGENT_MTP + BONSAI_MTP
        env["BONSAI_AGENTS"] = str(a.slots); env["BONSAI_AGENT_CTX"] = str(a.ctx)
        self.e = Proc(a.engine_cmd, env)
        self.a = a
        f = self.e.ready("agents")
        self.mem = gpu_mem()

    def stat(self):
        self.e.send("ASTAT")
        while True:
            ln = self.e.rd()
            if ln.startswith("STAT"):
                v = ln.split()[1:]; n = len(v) // 2
                return [int(x) for x in v[:n]], [float(x) for x in v[n:]]

    def clear(self):
        self.e.send("PCLEAR")
        while not self.e.rd().startswith("OK"): pass

    def run(self, jobs, label, save=0, gen=None):
        """jobs: list of (agent, prompt index, start_after) with start_after = None (now) or (agent, n tokens)."""
        a = self.a
        G = gen or a.gen
        s0 = self.stat()
        ids = {ag: [] for ag, _, _ in jobs}; done = {}; started = set(); t0 = time.time(); reused = {}

        def start(group):   # all ASEQs first, then the AGENs in one write: the engine reads every pending
            for ag, pi in group:   # command before its next pass, so the group starts in the same pass
                t = TOKS[pi]
                self.e.send(f"ASEQ {ag} {len(t)} {','.join(map(str, t))}" + (f" K {save}" if save else ""))
                while True:
                    ln = self.e.rd()
                    if ln.startswith("OK"):
                        f = ln.split(); reused[ag] = (int(f[2]), float(f[3]), f[4] if len(f) > 4 else "") if len(f) > 3 else (0, 0.0, ""); break
                    if ln.startswith("A "): handle(ln); continue
                    if not ln.startswith("["): raise SystemExit(f"ASEQ -> {ln}")
            self.e.send("\n".join(f"AGEN {ag} {G} -" for ag, _ in group)); started.update(ag for ag, _ in group)

        def handle(ln):
            f = ln.split(); ag = int(f[1])
            if f[2] == "T": ids[ag].append(int(f[3]))
            elif f[2] == "DONE":
                n, pms, dms = int(f[3]), float(f[6]), float(f[7])
                done[ag] = dict(n=n, ttft=pms, tps=(n - 1) / (dms / 1e3) if dms > 0 else 0, t=time.time() - t0)

        start([(ag, pi) for ag, pi, after in jobs if after is None])
        while len(done) < len(jobs):
            ln = self.e.rd()
            if ln.startswith("A "): handle(ln)
            elif ln.startswith("ERR"): raise SystemExit(ln)
            for ag, pi, after in jobs:
                if ag not in started and after and len(ids[after[0]]) >= after[1]: start([(ag, pi)])
        wall = time.time() - t0
        s1 = self.stat()
        widths = []
        for w in range(len(s1[0])):
            dp, dm = s1[0][w] - s0[0][w], s1[1][w] - s0[1][w]
            if dp: widths.append(f"{w + 1} agents: {dp} passes, {dm / dp:.1f} ms/pass = {(w + 1) * dp / (dm / 1e3):.1f} tok/s total")
        tot = sum(d["n"] for d in done.values())
        print(f"  {label}: wall {wall:.1f} s, {tot} tokens = {tot / wall:.1f} tok/s incl. prompts; lockstep {'; '.join(widths)}", flush=True)
        for ag, pi, _ in jobs:
            d = done[ag]
            r = reused.get(ag, (0, 0.0, ""))
            print(f"    agent {ag} prompt {pi} ({len(TOKS[pi])} tok): {d['n']} tok, TTFT {d['ttft']:.0f} ms, decode {d['tps']:.1f} tok/s"
                  + (f", reused {r[0]} tokens from {r[2] or 'cache'} ({r[1]:.0f} ms)" if r[0] else ""), flush=True)
        self.last_reused = {pi: reused.get(ag, (0, 0.0, "")) for ag, pi, _ in jobs}
        return {pi: ids[ag] for ag, pi, _ in jobs}


def first_split(x, y):
    for i, (p, q) in enumerate(zip(x, y)):
        if p != q: return i
    return None if len(x) == len(y) else min(len(x), len(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--gen", type=int, default=192)
    ap.add_argument("--ctx", type=int, default=8192, help="context per agent")
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--engine", default="", help="engine command (default: bonsai_serve MODEL CUBIN)")
    ap.add_argument("--skip-stock", action="store_true")
    ap.add_argument("--alone-only", action="store_true", help="only the prompts alone (for an A/B of engine settings)")
    ap.add_argument("--ids-out", default="", help="write the alone ids (json)")
    ap.add_argument("--ids-ref", default="", help="compare the alone ids with this file (another setting's --ids-out)")
    a = ap.parse_args()
    a.engine_cmd = a.engine.split() if a.engine else [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin")]
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    global TOKS
    TOKS = [tok.encode(serve.render_fallback([{"role": "user", "content": p}], enable_thinking=False)) for p in PROMPTS]
    print(f"== multi_bench: {len(TOKS)} prompts ({', '.join(str(len(t)) for t in TOKS)} tokens), {a.gen} tokens each, "
          f"agent context {a.ctx}; GPU memory before: {gpu_mem()}", flush=True)
    bad = 0
    stock = None
    if not a.skip_stock:
        print("== 1. stock server engine, one conversation, MTP off (reference ids)", flush=True)
        stock = stock_run(a, {}, TOKS, "stock")
        if a.mtp:
            print("== 1b. stock server engine with MTP (2 drafts): the everyday single-agent speed", flush=True)
            stock_run(a, {"BONSAI_MTP": a.mtp, "BONSAI_ND": "2"}, TOKS, "stock+MTP")
    print(f"== 2. agent engine, {a.slots} slots", flush=True)
    ag = Agents(a)
    print(f"  GPU memory with the agent engine loaded (used,total MiB): {ag.mem}", flush=True)
    alone = {}
    for i in range(len(TOKS)):
        alone.update(ag.run([(0, i, None)], f"alone, prompt {i}"))
    counts = {"exact": 0, "split": 0}
    import json
    if a.ids_out: json.dump({str(k): v for k, v in alone.items()}, open(a.ids_out, "w"))
    if a.ids_ref:
        ref = json.load(open(a.ids_ref))
        for i in range(len(TOKS)):
            s = first_split(alone[i], ref[str(i)])
            print(f"  CHECK alone vs {os.path.basename(a.ids_ref)}, prompt {i}: {'exact' if s is None else f'SPLIT at token {s}'}", flush=True)
            if s is not None: bad += 1
    if stock:
        for i in range(len(TOKS)):
            s = first_split(alone[i], stock[i][0])
            print(f"  CHECK agent-alone vs stock, prompt {i}: {'exact' if s is None else f'SPLIT at token {s}'}", flush=True)
            if s is not None: bad += 1
    runs = [("2 agents", [(0, 0, None), (1, 1, None)]),
            ("3 agents", [(0, 0, None), (1, 1, None), (2, 2, None)]),
            ("4 agents", [(0, 0, None), (1, 1, None), (2, 2, None), (3, 3, None)][:a.slots]),
            ("4 agents, other slots/prompts", [(3, 0, None), (2, 1, None), (1, 2, None), (0, 3, None)][:a.slots]),
            (f"staggered (2 start, 2 join after {a.gen // 5} / {2 * a.gen // 5} tokens)",
             [(0, 0, None), (1, 1, None), (2, 2, (0, a.gen // 5)), (3, 3, (1, 2 * a.gen // 5))][:a.slots])]
    if not a.alone_only:   # shared system prompt: cold vs reused prefix, ids must be identical
        msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": t}] for t in TASKS]
        P = [tok.encode(serve.render_fallback(m, enable_thinking=False)) for m in msgs]
        k = min(len(x) for x in P)
        for x in P[1:]: k = min(k, next((i for i, (p, q) in enumerate(zip(P[0], x)) if p != q), k))
        TOKS.extend(P); idx = list(range(len(TOKS) - len(P), len(TOKS)))
        print(f"== 3. shared system prompt: {len(P)} agents, prompts {', '.join(str(len(x)) for x in P)} tokens, common prefix {k}", flush=True)
        cold = {}
        for i in idx:
            ag.clear()
            cold.update(ag.run([(0, i, None)], f"cold (no cache), task {i - idx[0]}", save=k))
        ag.clear()
        ag.run([(0, idx[0], None)], "saver: task 0 alone, snapshot at the prefix", save=k)
        warm = ag.run([(j, i, None) for j, i in enumerate(idx[1:])], f"{len(idx) - 1} agents reusing the prefix", save=k)
        warm[idx[0]] = None
        for i in idx[1:]:
            s_ = first_split(warm[i], cold[i])
            counts["exact" if s_ is None else "split"] += 1
            print(f"  CHECK reused prefix vs cold, task {i - idx[0]}: {'exact' if s_ is None else f'SPLIT at token {s_}'}", flush=True)
            if s_ is not None: bad += 1
    if not a.alone_only:   # multi-turn: a second turn continues each agent's live state (only the new tokens)
        print("== 4. two-turn conversations: turn 2 continues the agent's own state", flush=True)
        G1 = min(64, a.gen)
        suffix = tok.encode("<|im_end|>\n<|im_start|>user\nNow summarise that in two sentences.<|im_end|>\n"
                            "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ag.clear()
        flows = {}
        for agents in ((0, 1), (2, 3)):
            if max(agents) >= a.slots: continue
            t1 = ag.run([(agents[0], 0, None), (agents[1], 1, None)], f"turn 1 on agents {agents}", gen=G1)
            idx2 = []
            for pi in (0, 1):
                TOKS.append(TOKS[pi] + t1[pi] + suffix); idx2.append(len(TOKS) - 1)
            t2 = ag.run([(agents[0], idx2[0], None), (agents[1], idx2[1], None)], f"turn 2 on agents {agents}")
            for k, pi in enumerate((0, 1)):
                r = ag.last_reused[idx2[k]]
                ok = r[2] == "live" and r[0] == len(TOKS[pi]) + G1 - 1
                print(f"  CHECK turn 2, prompt {pi}, agents {agents}: reused {r[0]} tokens from {r[2] or 'nothing'} "
                      f"(expected live {len(TOKS[pi]) + G1 - 1}): {'ok' if ok else 'FAIL'}", flush=True)
                if not ok: bad += 1
            flows[agents] = (t1, t2, idx2)
        if (2, 3) in flows:   # the same two-turn flow on other agent slots: identical ids (isolation, determinism)
            for k in (0, 1):
                same = flows[(0, 1)][0][k] == flows[(2, 3)][0][k] and flows[(0, 1)][1][flows[(0, 1)][2][k]] == flows[(2, 3)][1][flows[(2, 3)][2][k]]
                counts["exact" if same else "split"] += 1
                print(f"  CHECK two-turn flow, prompt {k}: agents 0/1 vs 2/3 {'exact' if same else 'DIFFERENT'}", flush=True)
                if not same: bad += 1
        # cold reference for turn 2 (the whole sequence from scratch, batched prefill over all of it): splits here
        # come from processing order (generated tokens one per pass vs 16 per prefill pass), so info only
        t1, t2, idx2 = flows[(0, 1)]
        cold = ag.run([(0, idx2[0], None), (1, idx2[1], None)], "turn 2 cold (no reuse), reference")
        for k in (0, 1):
            s_ = first_split(t2[idx2[k]], cold[idx2[k]])
            print(f"  INFO turn 2 continued vs cold, prompt {k}: {'exact' if s_ is None else f'split at token {s_} (processing order; not classified)'}", flush=True)
    if a.alone_only: runs = []
    for label, jobs in runs:
        got = ag.run(jobs, label)
        for pi, ids in got.items():
            s = first_split(ids, alone[pi])
            counts["exact" if s is None else "split"] += 1
            print(f"  CHECK {label}, prompt {pi} vs alone: {'exact' if s is None else f'SPLIT at token {s}'}", flush=True)
            if s is not None: bad += 1
    ag.e.quit()
    print(f"== agent runs vs alone: {counts['exact']} exact, {counts['split']} split (splits are not classified here)")
    print(f"RESULT: {'PASS' if not bad else 'FAIL'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
