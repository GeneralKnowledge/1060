#!/usr/bin/env python3
"""Merge-wave gate on the real GPU: do default requests give the same text on the merged tree as on the base tree?

Integration plan (/mnt/project-files/integration/plan.md, merge wave 1): a wave may change defaults only where the
merged PRs say so. This starts serve.py from each tree in turn (its own bonsai_serve + bonsai_kernels.cubin), one
server at a time, and sends the same greedy requests to both:
  - the 4 table prompts (table_bench.PROMPTS), fresh then repeated (prompt reuse in play), not streamed
  - one streamed table prompt
  - 2 short JSON-schema requests (json_bench: short-enum, short-list) = the GEN C path PR 31 added
JSON-schema requests are compared in "json9" (merged tree, BONSAI_JSON_GREEDY=0 = GEN S vs default GEN C): the base
gkdu7e serve.py crashes on integer enum candidates (serve.py:488 'int'.startswith, fixed by PR 31 itself), so base vs
merged cannot judge PR 31's fast path (laptop run w1-20261213T055834Z).
Configurations (each base vs merged): plain9 (9B Q2_0 + MTP: the daily setup), agents9 (--agents 4 --agent-ctx 8192,
requests one at a time), and, when the files exist, ptq9 (9B PTQ1_0 repack, no MTP) and plain27 (27B PTQ1_0, fewer
prompts, shorter outputs; its load from the HDD is ~3-4 min).
Per text: "same" or DIFF@char with context. A DIFF is not a verdict by itself: PTQ1_0 kernels changed in PR 32 and
near-ties are accepted on the default paths (user 2026-12-06); classify with the engine probes before any decision.
RESULT PASS = every text identical. Exit 0 either way unless a server failed (exit 2).

    python3 wave_ab.py --base ~/1060-wave1-base/experiments/llmasm/bonsai --merged . --out wave_ab.json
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

# PR 32's PTQ1_0 prompt defaults, reverted (its documented reverts): the half-block prompt GEMM is not bit-identical
# to g16w4 (float order) and the 9B PTQ1_0 uses per-64 prompt activation scales (lossy vs per-32). "*rev" configs run
# the merged tree with these: identical to base => every ptq9/plain27 difference comes from those two defaults.
PF_REVERT = {"BONSAI_PF_PTQ1G": "k_ptq1g16w4", "BONSAI_PF_SCALE": "32"}
# merge wave 2: agent mode's new Q2_0 defaults reverted (PR 43 per-64 scales, LOSSY by user decision; PR 44 shared
# prefill, exact by design). agents9rev identical to base => agents9's differences are exactly those defaults.
AGENT_REVERT = {"BONSAI_SV_SCALE": "32", "BONSAI_PF_SCALE": "32", "BONSAI_AGENT_SPF": "0"}
MD = os.path.expanduser(os.environ.get("MD", "~/1060/models"))


def first(pattern_dir, must, avoid=()):
    if not os.path.isdir(pattern_dir):
        return ""
    for f in sorted(os.listdir(pattern_dir)):
        if f.endswith(".gguf") and all(m in f for m in must) and not any(x.lower() in f.lower() for x in avoid):
            return os.path.join(pattern_dir, f)
    return ""


def json_requests():
    try:
        import json_bench as jb
        return [(n, m, rf, mx) for n, m, rf, mx in jb.requests() if n.startswith("short-")]
    except Exception as e:   # experiments/agent missing: run without the JSON cases, say so
        print(f"INFO json requests unavailable ({e}); GEN C path not covered", flush=True)
        return []


def post(url, body, timeout=1800):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if body.get("stream"):
            out = []
            for ln in r:
                ln = ln.decode().strip()
                if ln.startswith("data: ") and ln != "data: [DONE]":
                    ch = json.loads(ln[6:]).get("choices") or []
                    if ch:
                        out.append(ch[0].get("delta", {}).get("content") or "")
            return "".join(out)
        return json.loads(r.read())["choices"][0]["message"]["content"]


def cases(cfg, gen):
    n = 2 if cfg.startswith("plain27") else len(tb.PROMPTS)
    g = min(gen, 96) if cfg.startswith("plain27") else gen
    out = []
    for i, p in enumerate(tb.PROMPTS[:n]):
        for att in ("fresh", "repeat"):
            out.append((f"p{i}-{att}", tb.body(p, g, False)))
    out.append(("p0-stream", tb.body(tb.PROMPTS[0], g, True)))
    if cfg == "json9":
        out = []
        for name, msgs, rf, mx in json_requests():
            out.append((name, {"messages": msgs, "temperature": 0, "seed": 1, "max_tokens": min(mx, 2 * gen),
                               "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False},
                               "response_format": rf}))
    return out


def serve(tree, args, port, log, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("BONSAI_", "NVP_")) or k == "BONSAI_SERVE_EXE"}   # defaults only (EXE: CPU self-test)
    e.update(env or {})
    return subprocess.Popen([sys.executable, os.path.join(tree, "serve.py"), "--profile", "off", "--port", str(port)] + args,
                            stdout=log, stderr=subprocess.STDOUT, env=e, cwd=tree)


def stop(p):
    for c in subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split():
        subprocess.run(["kill", c])
    p.terminate()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
    time.sleep(3)
    gpu_idle()


def gpu_idle(limit_mib=400, wait_s=120):
    """the next server needs the VRAM and pinned host memory back (ptq9 base failed with 'pinned host memory for
    embedding (212 MiB) unavailable' right after the previous server): wait until GPU memory is back near idle"""
    t0 = time.time()
    while time.time() - t0 < wait_s:
        try:
            used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, timeout=10).stdout.split()[0])
        except Exception:
            return   # no nvidia-smi (CPU self-test)
        if used <= limit_mib:
            return
        time.sleep(2)
    print(f"INFO GPU memory still in use after {wait_s} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="bonsai dir of the base tree (gkdu7e)")
    ap.add_argument("--merged", default=HERE)
    ap.add_argument("--configs", default="plain9,agents9,json9,ptq9,plain27")
    ap.add_argument("--gen", type=int, default=160)
    ap.add_argument("--port", type=int, default=8131)
    ap.add_argument("--out", default="wave_ab.json")
    ap.add_argument("--logdir", default="/tmp")
    a = ap.parse_args()
    def pick(env, path, must, avoid=()):
        v = os.environ.get(env) or (path if os.path.exists(path) else first(MD, must, avoid))
        return v if v and os.path.exists(v) else ""
    m9 = pick("M9", f"{MD}/Ternary-Bonsai-2-9B-Q2_0.gguf", ["9B", "Q2_0"], ["mtp", "PQ2"])
    mtp = pick("MTP", f"{MD}/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf", ["9B", "PQ2_0-MTP"])
    p9 = pick("M9P", f"{MD}/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf", ["9B", "PTQ1_0"], ["mtp"])
    m27 = pick("M27", "", ["27B", "PTQ1_0"], ["mtp"])
    cfgs = {"plain9": (m9, ["--model", m9] + (["--mtp", mtp] if mtp else [])),
            "json9": (m9, ["--model", m9] + (["--mtp", mtp] if mtp else [])),
            "agents9": (m9, ["--model", m9, "--agents", "4", "--agent-ctx", "8192"]),
            "ptq9": (p9, ["--model", p9]),
            "plain27": (m27, ["--model", m27, "--ctx", "2048"]),   # default ctx: 'vram alloc 64 MiB failed' on both trees
            "ptq9rev": (p9, ["--model", p9]),
            "agents9rev": (m9, ["--model", m9, "--agents", "4", "--agent-ctx", "8192"]),
            "plain27rev": (m27, ["--model", m27, "--ctx", "2048"])}
    # wave 3 (2026-12-15): per-side environments. n0 = the merged tree with PF_NARROW off (PR 45's only default change in
    # single-stream mode); agents9x32 = per-32 on both (base forced, merged default since 2026-12-15); agents9x64 = per-64 on
    # both (base default, merged opted in).
    for k in ("plain9", "ptq9", "plain27"):
        cfgs[k + "n0"] = cfgs[k]
    cfgs["agents9x32"] = cfgs["agents9x64"] = cfgs["agents9"]
    SIDE_ENV = {"plain9n0": ({}, {"BONSAI_PF_NARROW": "0"}), "ptq9n0": ({}, {"BONSAI_PF_NARROW": "0"}),
                "plain27n0": ({}, {"BONSAI_PF_NARROW": "0"}),
                "agents9x32": ({"BONSAI_SV_SCALE": "32", "BONSAI_PF_SCALE": "32"}, {}),
                "agents9x64": ({}, {"BONSAI_SV_SCALE": "64", "BONSAI_PF_SCALE": "64"})}
    url = f"http://127.0.0.1:{a.port}"
    res, bad, failed = {}, 0, 0
    for cfg in a.configs.split(","):
        model, sargs = cfgs[cfg]
        if not model:
            print(f"SKIP {cfg}: model file not found in {MD}", flush=True)
            continue
        cs = cases(cfg, a.gen)
        sides = ((("base", a.base, SIDE_ENV[cfg][0]), ("merged", a.merged, SIDE_ENV[cfg][1])) if cfg in SIDE_ENV
                 else (("base", a.merged, {"BONSAI_JSON_GREEDY": "0"}), ("merged", a.merged, {})) if cfg == "json9"
                 else (("base", a.base, {}), ("merged", a.merged, AGENT_REVERT if cfg == "agents9rev" else PF_REVERT)) if cfg.endswith("rev")
                 else (("base", a.base, {}), ("merged", a.merged, {})))
        for side, tree, env in sides:
            lp = os.path.join(a.logdir, f"wave_ab_{cfg}_{side}.log")
            p, tl = None, None
            for attempt in (1, 2):   # one retry: a start failure right after another server is not a verdict
                p = serve(tree, sargs, a.port, open(lp, "a"), env)
                t0 = time.time()
                while True:
                    try:
                        urllib.request.urlopen(url + "/health", timeout=2).read()
                        tl = time.time() - t0
                        break
                    except Exception:
                        if p.poll() is not None or time.time() - t0 > 900:
                            break
                        time.sleep(0.5)
                if tl is not None:
                    break
                print(f"INFO {cfg} {side}: server did not start (attempt {attempt}, see {lp})", flush=True)
                stop(p)
                time.sleep(20)
            if tl is None:
                print(f"FAIL {cfg} {side}: server did not start twice (see {lp})", flush=True)
                failed += 1
                continue
            try:
                errs = 0
                for name, body in cs:
                    t1 = time.time()
                    try:
                        res[(cfg, side, name)] = post(url, body)
                    except Exception as e:   # one request's failure is reported, the others still run
                        print(f"FAIL {cfg} {side} {name}: {e}", flush=True)
                        errs += 1
                    res[(cfg, side, name, "s")] = round(time.time() - t1, 2)
                failed += errs
                print(f"INFO {cfg} {side}: load {tl:.0f} s, {len(cs)} requests "
                      f"{sum(res[(cfg, side, n, 's')] for n, _ in cs):.0f} s, {errs} failed", flush=True)
            finally:
                stop(p)
        row = []
        for name, _ in cs:
            b, m = res.get((cfg, "base", name)), res.get((cfg, "merged", name))
            if b is None or m is None:
                row.append(f"{name} -")
            elif b == m:
                row.append(f"{name} same")
            else:
                k = next((j for j, (x, y) in enumerate(zip(b, m)) if x != y), min(len(b), len(m)))
                row.append(f"{name} DIFF@{k} ({b[max(0, k - 12):k + 12]!r} vs {m[max(0, k - 12):k + 12]!r})")
                bad += 1
        print(f"AB {cfg}: " + "; ".join(row), flush=True)
    json.dump({"|".join(map(str, k)): v for k, v in res.items()}, open(a.out, "w"), indent=1)
    print(f"RESULT: {'PASS (every text identical base vs merged)' if not bad and not failed else f'DIFF {bad} texts, {failed} server failures'}")
    sys.exit(2 if failed else 0)


if __name__ == "__main__":
    main()
