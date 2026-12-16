#!/usr/bin/env python3
"""After an autotune run: check that the context the user asked for is the one that is validated, saved and used
(user review 2026-12-07, after the stale engine-cap probe made the tuner fall back to 32768).

    python3 autotune_verify.py --run autotune_runs/<time> --model 9B.gguf --mtp MTP.gguf --want 65536 [--port 8097]

CHECK lines, each PASS / FAIL:
1. selected ctx (run profile.json "ctx") == --want, or, if lower, the fit says VRAM is the limit (reported, FAIL)
2. the fit check filled the whole context (verified, fill_tokens >= ctx - 64)
3. the persistent profile (~/.local/share/bonsai/profiles/<key>.json, what serve.py loads) has the same ctx and
   the same creation time as this run's profile.json
4. serve.py --profile auto (no --ctx) loads that profile and its engine starts with that ctx (log + READY), and
   answers one request
RESULT: PASS when all pass.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--want", type=int, default=65536)
    ap.add_argument("--port", type=int, default=8097)
    a = ap.parse_args()
    bad = []

    def check(name, ok, info=""):
        print(f"CHECK {'PASS' if ok else 'FAIL'} {name}" + (f": {info}" if info else ""), flush=True)
        if not ok:
            bad.append(name)

    with open(os.path.join(a.run, "profile.json")) as f:
        prof = json.load(f)
    ctx, fit = prof.get("ctx"), prof.get("fit") or {}
    why = (f"fit says VRAM holds {fit.get('fit_ctx')} tokens, engine cap {fit.get('engine_cap')}" if fit else "no fit record")
    check(f"selected ctx = requested {a.want}", ctx == a.want, f"selected {ctx}; {why}")
    check("fit check filled the whole context", bool(fit.get("verified")) and (fit.get("fill_tokens") or 0) >= (ctx or 0) - 64,
          f"verified {fit.get('verified')}, filled {fit.get('fill_tokens')} tokens in {fit.get('fill_s')} s"
          + (f", error {fit.get('error')}" if fit.get("error") else ""))
    import tune_key
    saved, path = tune_key.load_profile(a.model, a.mtp)
    check("persistent profile = this run", bool(saved) and saved.get("ctx") == ctx and saved.get("created_utc") == prof.get("created_utc"),
          f"{path}: ctx {saved and saved.get('ctx')}, created {saved and saved.get('created_utc')} (run {prof.get('created_utc')})")

    cmd = [sys.executable, os.path.join(HERE, "serve.py"), "--model", a.model, "--port", str(a.port), "--profile", "auto"]
    if a.mtp:
        cmd += ["--mtp", a.mtp]
    log_path = os.path.join(a.run, "verify_server.log")
    env = {k: v for k, v in os.environ.items()   # only the profile may set engine knobs (paths stay)
           if not k.startswith(("BONSAI_", "NVP_")) or k in ("BONSAI_SERVE_EXE", "BONSAI_PROFILE_DIR")}
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    up = False
    try:
        for _ in range(900):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2); up = True; break
            except Exception:
                if p.poll() is not None:
                    break
                time.sleep(0.5)
        text = open(log_path).read()
        m = re.search(r"profile: (\S+): ctx (\d+)", text)
        r = re.search(r"engine ready: vocab \d+, ctx (\d+)", text)
        check("serve.py loaded the profile", bool(m) and m.group(1).rstrip(":") == path and int(m.group(2)) == ctx,
              m.group(0) if m else "no 'profile:' line")
        check(f"engine started with ctx {ctx}", bool(r) and int(r.group(1)) == ctx, r.group(0) if r else "no 'engine ready' line")
        ans = ""
        if up:
            body = {"messages": [{"role": "user", "content": "Say hello in five words."}], "max_tokens": 16, "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False}}
            req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                ans = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["message"]["content"]
            except Exception as ex:
                ans = ""; print("request failed:", ex)
        check("server answers a request", bool(ans.strip()), repr(ans[:60]))
    finally:
        p.terminate()
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    print("RESULT:", "PASS" if not bad else f"FAIL ({'; '.join(bad)})")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
