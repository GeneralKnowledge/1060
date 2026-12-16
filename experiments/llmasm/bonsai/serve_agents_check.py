#!/usr/bin/env python3
"""Throughput mode through the HTTP server (serve.py --agents N) on the GPU, against the default server.

    python3 serve_agents_check.py --model 9B-Q2_0.gguf [--mtp 9B-PQ2_0-MTP.gguf] [--agents 4] [--gen 128]

A  default serve.py without MTP (reference answers, one request at a time) and with MTP (latency baseline)
B  serve.py --agents N:
   B1 each prompt alone: answer vs the default server, TTFT and tok/s vs the default server without MTP
   B2 the same prompts all at once: answers must equal B1 (lockstep must not change an answer); total tok/s
   B3 agent-harness shape: 2 x N JSON-schema requests (greedy, host-picked) at once with a shared system prompt;
      answers vs the default server's, valid JSON, prefix-cache reuse
   B4 two-turn conversations at once: turn 2 must continue from the agent's turn-boundary checkpoint
      (cache_from ckpt/live) and equal the default server's turn 2
   B5 a request while all agents are busy waits for a free agent (no error), VRAM after start
Answers are compared as text: exact or differ (differences between paths are near-ties per multi_bench /
serve_check; this check cannot classify them, so they are INFO). PASS needs B2 == B1, B4 reuse, valid JSON, no errors.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from multi_bench import PROMPTS, SYSTEM, TASKS   # noqa: E402

SCHEMA = {"type": "object", "properties": {"thought": {"type": "string", "maxLength": 400},
          "action": {"enum": ["write", "read", "run", "test", "done"]}, "path": {"type": "string", "maxLength": 160},
          "content": {"type": "string"}}, "required": ["thought", "action", "path", "content"]}
NT = {"enable_thinking": False}
OK = [True]


def check(name, cond, info=""):
    OK[0] &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  {info}"), flush=True)


def smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:   # noqa: BLE001
        return "?"


class Srv:
    def __init__(self, a, port, extra, tag):
        self.port, self.tag = port, tag
        cmd = [sys.executable, os.path.join(HERE, "serve.py"), "--model", a.model, "--port", str(port), "--ctx", str(a.ctx)] + extra
        print(f"== {tag}: {' '.join(cmd)}", flush=True)
        self.log = open(os.path.join(a.out, f"server_{tag}.log"), "w")
        self.p = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 600:
            if self.p.poll() is not None:
                raise SystemExit(f"{tag}: server exited ({self.p.returncode}), see server_{tag}.log")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
                break
            except Exception:   # noqa: BLE001
                time.sleep(1)
        print(f"{tag}: ready after {time.time() - t0:.0f} s; nvidia-smi used,total MiB {smi()}", flush=True)

    def chat(self, body):
        r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                   data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=1800)
        o = json.loads(r.read())
        return o["choices"][0]["message"].get("content", ""), o["timings"], o["usage"]

    def many(self, bodies):   # all at once; (results, wall s)
        res = [None] * len(bodies)

        def run(i):
            try:
                res[i] = self.chat(bodies[i])
            except Exception as e:   # noqa: BLE001
                res[i] = e
        th = [threading.Thread(target=run, args=(i,)) for i in range(len(bodies))]
        t0 = time.time()
        for t in th:
            t.start()
            time.sleep(0.05)   # keep the arrival order
        for t in th:
            t.join()
        return res, time.time() - t0

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(timeout=60)
        except Exception:   # noqa: BLE001
            self.p.kill()
        self.log.close()
        time.sleep(3)


def plain(p, g):
    return {"messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": g, "chat_template_kwargs": NT}


def jreq(i, g):
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASKS[i % len(TASKS)]}],
            "temperature": 0, "max_tokens": g, "chat_template_kwargs": NT,
            "response_format": {"type": "json_schema", "json_schema": {"name": "action", "schema": SCHEMA}}}


def turn2(i, ans, g):
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASKS[i]},
                         {"role": "assistant", "content": ans}, {"role": "user", "content": "Good. Now write the test for it, as code only."}],
            "temperature": 0, "max_tokens": g, "chat_template_kwargs": NT}


def turn1(i, g):
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASKS[i]}],
            "temperature": 0, "max_tokens": g, "chat_template_kwargs": NT}


def same(x, y):
    if x == y:
        return "exact"
    k = next((i for i, (c, d) in enumerate(zip(x, y)) if c != d), min(len(x), len(y)))
    return f"differ at char {k} ({x[max(0, k - 20):k + 20]!r} vs {y[max(0, k - 20):k + 20]!r})"


def tps(t):
    return t["predicted_per_second"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--agent-ctx", type=int, default=8192)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--port", type=int, default=8131)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    N, G = a.agents, a.gen
    nconv = min(2, N)

    # ---- A: the default server, one request at a time
    S = Srv(a, a.port, [], "default")
    ref = [S.chat(plain(p, G)) for p in PROMPTS[:N]]
    jref = [S.chat(jreq(i, 2 * G)) for i in range(N)]
    t1ref = [S.chat(turn1(i, G)) for i in range(nconv)]
    t2ref = [S.chat(turn2(i, t1ref[i][0], G)) for i in range(nconv)]
    for i, (c, t, u) in enumerate(ref):
        print(f"default   prompt {i}: TTFT {t['prompt_ms']:.0f} ms, {tps(t):.1f} tok/s, {u['completion_tokens']} tokens", flush=True)
    S.stop()
    if a.mtp:
        S = Srv(a, a.port, ["--mtp", a.mtp], "default+MTP")
        for i, p in enumerate(PROMPTS[:N]):
            c, t, u = S.chat(plain(p, G))
            print(f"default+MTP prompt {i}: TTFT {t['prompt_ms']:.0f} ms, {tps(t):.1f} tok/s; answer vs default: {same(c, ref[i][0])}", flush=True)
        S.stop()

    # ---- B: throughput mode
    S = Srv(a, a.port, ["--agents", str(N), "--agent-ctx", str(a.agent_ctx)], f"agents{N}")
    ex = [0, 0]
    alone = []
    for i, p in enumerate(PROMPTS[:N]):   # B1
        c, t, u = S.chat(plain(p, G))
        alone.append(c)
        v = same(c, ref[i][0]); ex[v != "exact"] += 1
        print(f"B1 alone  prompt {i}: TTFT {t['prompt_ms']:.0f} ms (default {ref[i][1]['prompt_ms']:.0f}), {tps(t):.1f} tok/s "
              f"(default {tps(ref[i][1]):.1f}); answer vs default: {v}", flush=True)
    res, wall = S.many([plain(p, G) for p in PROMPTS[:N]])   # B2
    errs = [r for r in res if isinstance(r, Exception)]
    check(f"B2 {N} requests at once: no errors", not errs, errs[:2])
    if not errs:
        tot = sum(u["completion_tokens"] for _, _, u in res)
        for i, (c, t, u) in enumerate(res):
            print(f"B2 together prompt {i}: agent {t['agent']}, {tps(t):.1f} tok/s, TTFT {t['prompt_ms']:.0f} ms", flush=True)
        print(f"B2 total: {tot} tokens in {wall:.2f} s = {tot / wall:.1f} tok/s (wall, incl. prompts); "
              f"sum of per-request decode rates {sum(tps(t) for _, t, _ in res):.1f}", flush=True)
        check(f"B2 answers together == alone ({N} prompts)", all(res[i][0] == alone[i] for i in range(N)),
              [same(res[i][0], alone[i]) for i in range(N)])
    res, wall = S.many([jreq(i, 2 * G) for i in range(2 * N)])   # B3
    errs = [r for r in res if isinstance(r, Exception)]
    check(f"B3 {2 * N} JSON-schema requests at once: no errors", not errs, errs[:2])
    if not errs:
        valid = 0
        for i, (c, t, u) in enumerate(res):
            try:
                o = json.loads(c)
                valid += set(o) == set(SCHEMA["properties"])
            except ValueError:
                pass
            v = same(c, jref[i % N][0]); ex[v != "exact"] += 1
            print(f"B3 json {i}: agent {t['agent']}, reused {t['cache_n']} from {t['cache_from']}, {tps(t):.1f} tok/s; vs default: {v}", flush=True)
        tot = sum(u["completion_tokens"] for _, _, u in res)
        print(f"B3 total: {tot} tokens in {wall:.2f} s = {tot / wall:.1f} tok/s", flush=True)
        check(f"B3 valid JSON {valid}/{2 * N}", valid == 2 * N or valid >= 2 * N - sum(r[2]["completion_tokens"] >= 2 * G for r in res))
    r1, _ = S.many([turn1(i, G) for i in range(nconv)])   # B4
    r2, _ = S.many([turn2(i, r1[i][0], G) for i in range(nconv)]) if not any(isinstance(r, Exception) for r in r1) else (r1, 0)
    if any(isinstance(r, Exception) for r in r2):
        check("B4 two-turn conversations", False, r2)
    else:
        for i in range(nconv):
            t = r2[i][1]
            v1, v2 = same(r1[i][0], t1ref[i][0]), same(r2[i][0], t2ref[i][0]); ex[v1 != "exact"] += 1; ex[v2 != "exact"] += 1
            print(f"B4 conv {i}: turn 1 agent {r1[i][1]['agent']}, turn 2 agent {t['agent']} reused {t['cache_n']} of "
                  f"{r2[i][2]['prompt_tokens']} from {t['cache_from']}, TTFT {t['prompt_ms']:.0f} ms (default {t2ref[i][1]['prompt_ms']:.0f}, "
                  f"reused {t2ref[i][1]['cache_n']}); turn 1 vs default {v1}; turn 2 vs default {v2}", flush=True)
        check("B4 turn 2 continues its agent's conversation (ckpt or live)", all(r2[i][1]["cache_from"] in ("ckpt", "live") for i in range(nconv)),
              [r2[i][1] for i in range(nconv)])
    res, wall = S.many([plain(PROMPTS[i % len(PROMPTS)], G // 2) for i in range(N + 2)])   # B5
    errs = [r for r in res if isinstance(r, Exception)]
    check(f"B5 {N + 2} requests on {N} agents: the extra ones wait, no errors", not errs, errs[:2])
    print(f"B5 nvidia-smi used,total MiB {smi()}", flush=True)
    S.stop()
    print(f"INFO answers vs the default server: {ex[0]} exact, {ex[1]} differ (near-tie class unknown at this level)")
    print(f"RESULT: {'PASS' if OK[0] else 'FAIL'}")
    return 0 if OK[0] else 1


if __name__ == "__main__":
    sys.exit(main())
