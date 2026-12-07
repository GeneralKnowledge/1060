#!/usr/bin/env python3
"""Where do the HTTP-level agent-vs-plain text differences come from? (table run ad574a3: serve.py --agents 4 differs
from plain serve.py at chars 51 / 618 on 2 of the 4 table prompts, while agent_split_probe.py found the engines
themselves exact on all 4 at the token level.)

Same 4 prompts and request body as table_bench.py (temperature 0, thinking off, cache_prompt), not streamed. Each
server configuration gets every prompt twice: a fresh request, then the same request again (prompt reuse / prefix
cache / turn checkpoints in play). Configurations, one server at a time:
  plain      serve.py (no MTP)                                   = table "ours-plain"
  agents     serve.py --agents 4 --agent-ctx 8192                = table "ours-agents4"
  agents-nc  same with BONSAI_AGENT_CKPT=0 BONSAI_PREFIX_SLOTS=0 (no checkpoints, no prefix cache)
  agents-1   serve.py --agents 1 (one agent: lockstep width 1)
Every (config, prompt, attempt) text is compared with plain's fresh text: first differing character or "same".
RESULT PASS when every text equals plain fresh; otherwise the pattern says which mechanism is involved.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table_bench as tb   # noqa: E402

CFGS = [("plain", [], {}), ("agents", ["--agents", "4", "--agent-ctx", "8192"], {}),
        ("agents-nc", ["--agents", "4", "--agent-ctx", "8192"], {"BONSAI_AGENT_CKPT": "0", "BONSAI_PREFIX_SLOTS": "0"}),
        ("agents-1", ["--agents", "1", "--agent-ctx", "8192"], {})]


def ask(url, content, gen):
    with tb.post(url, tb.body(content, gen, False), 600) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--port", type=int, default=8111)
    ap.add_argument("--configs", default="", help="comma list (default all)")
    ap.add_argument("--serve", default=os.path.join(HERE, "serve.py"))
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    texts = {}
    want = [c for c in CFGS if not a.configs or c[0] in a.configs.split(",")]
    for name, extra, env in want:
        e = {k: v for k, v in os.environ.items() if not k.startswith(("BONSAI_AGENT", "BONSAI_PREFIX"))}
        e.update(env)
        log = open(f"/tmp/http_split_{name}.log", "w")
        p = subprocess.Popen([sys.executable, a.serve, "--model", a.model, "--profile", "off", "--port", str(a.port)] + extra,
                             stdout=log, stderr=subprocess.STDOUT, env=e)
        try:
            t0 = time.time()
            while True:
                try:
                    urllib.request.urlopen(url + "/health", timeout=2).read()
                    break
                except Exception:
                    if p.poll() is not None or time.time() - t0 > 600:
                        print(f"FAIL {name}: server did not start (see /tmp/http_split_{name}.log)", flush=True)
                        raise SystemExit(1)
                    time.sleep(0.5)
            for i, pr in enumerate(tb.PROMPTS):
                for att in ("fresh", "repeat"):
                    texts[(name, i, att)] = ask(url, pr, a.gen)
            print(f"INFO {name}: {len(tb.PROMPTS)} prompts x 2 done", flush=True)
        finally:
            for c in subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split():
                subprocess.run(["kill", c])
            p.terminate()
            p.wait(timeout=60)
            time.sleep(3)
    bad = 0
    for name, _, _ in want:
        row = []
        for i in range(len(tb.PROMPTS)):
            for att in ("fresh", "repeat"):
                ref, t = texts.get(("plain", i, "fresh")), texts.get((name, i, att))
                if ref is None or t is None:
                    row.append(f"p{i} {att} -")
                    continue
                if t == ref:
                    row.append(f"p{i} {att} same")
                else:
                    k = next((j for j, (x, y) in enumerate(zip(t, ref)) if x != y), min(len(t), len(ref)))
                    row.append(f"p{i} {att} DIFF@{k} ({ref[max(0, k - 12):k + 12]!r} vs {t[max(0, k - 12):k + 12]!r})")
                    bad += 1
        print(f"SPLIT {name}: " + "; ".join(row), flush=True)
    print(f"RESULT: {'PASS (every text = plain fresh)' if not bad else f'DIFF ({bad} texts differ from plain fresh; pattern above)'}")


if __name__ == "__main__":
    main()
