"""Server self-test for activity/1.0: a request without the contract fields behaves exactly as before.

Runs a baseline serve.py and a candidate serve.py against the same fake engine (CPU only, no model) with the same
plain requests, one at a time, and compares (1) every command line serve.py sends the engine and (2) the response
content (text, finish reason, token counts; ids and timestamps are left out). Modes: single, --agents 2, and,
where the candidate has it, --agents 2 --agent-policy against the baseline's --agents 2.

  python3 serve_absent_fields.py --baseline <ref> --candidate <ref|WORKTREE> [--repo <git dir>]

A ref is a git ref of the 1060 repo (serve.py and serve_selftest/ are taken from it); WORKTREE = the checkout.
Exit 0 = identical in every mode."""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

REL = "experiments/llmasm/bonsai"
MSG = [{"role": "user", "content": "Say hello."}]
NOTHINK = {"enable_thinking": False}
REQUESTS = [
    {"messages": MSG, "temperature": 0, "chat_template_kwargs": NOTHINK},
    {"messages": MSG, "temperature": 0, "max_tokens": 3, "chat_template_kwargs": NOTHINK},
    {"messages": MSG, "temperature": 0, "stop": ["world"], "chat_template_kwargs": NOTHINK},
    {"messages": MSG, "temperature": 0, "stream": True, "chat_template_kwargs": NOTHINK},
    {"messages": [{"role": "user", "content": "Reply in json."}], "temperature": 0, "max_tokens": 200,
     "response_format": {"type": "json_object"}, "chat_template_kwargs": NOTHINK},
    {"messages": MSG + [{"role": "assistant", "content": "Hello, world! This is the test."},
                        {"role": "user", "content": "Again."}], "temperature": 0, "chat_template_kwargs": NOTHINK},
]


def export(repo, ref, dst):
    """serve.py + serve_selftest/ of a ref (or the worktree) into dst, keeping their relative layout."""
    os.makedirs(os.path.join(dst, "serve_selftest"))
    if ref == "WORKTREE":
        src = os.path.join(repo, REL)
        shutil.copy(os.path.join(src, "serve.py"), dst)
        for f in os.listdir(os.path.join(src, "serve_selftest")):
            if f.endswith(".py"):
                shutil.copy(os.path.join(src, "serve_selftest", f), os.path.join(dst, "serve_selftest"))
        return
    def show(path):
        return subprocess.run(["git", "-C", repo, "show", f"{ref}:{REL}/{path}"], check=True, capture_output=True).stdout
    with open(os.path.join(dst, "serve.py"), "wb") as f:
        f.write(show("serve.py"))
    names = subprocess.run(["git", "-C", repo, "ls-tree", "--name-only", f"{ref}:{REL}/serve_selftest"], check=True,
                           capture_output=True, text=True).stdout.split()
    for n in names:
        if n.endswith(".py"):
            with open(os.path.join(dst, "serve_selftest", n), "wb") as f:
                f.write(show(f"serve_selftest/{n}"))


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def post(port, body):
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                                      data=json.dumps(body).encode(),
                                                      headers={"Content-Type": "application/json"}), timeout=60)
    raw = r.read().decode()
    if body.get("stream"):
        text, fin = "", None
        for ln in raw.splitlines():
            if ln.startswith("data: ") and ln != "data: [DONE]":
                ch = json.loads(ln[6:])["choices"][0]
                text += (ch.get("delta") or {}).get("content") or ""
                fin = ch.get("finish_reason") or fin
        return {"stream_text": text, "finish_reason": fin}
    d = json.loads(raw)
    ch = d["choices"][0]
    return {"content": ch["message"].get("content"), "reasoning": ch["message"].get("reasoning_content"),
            "finish_reason": ch.get("finish_reason"), "usage": d.get("usage")}


def run(serve_dir, fake_dir, gguf, flags, work):
    """Start serve.py with the fake engine (stdin logged), send REQUESTS one at a time."""
    log = os.path.join(work, "engine_stdin.log")
    exe = os.path.join(work, "fake_serve")
    with open(exe, "w") as f:
        f.write(f'#!/bin/bash\ntee -a "{log}" | exec python3 "{fake_dir}/serve_selftest/fake_engine.py" "$@"\n')
    os.chmod(exe, 0o755)
    port = free_port()
    env = dict(os.environ, BONSAI_SERVE_EXE=exe, PYTHONHASHSEED="0")
    p = subprocess.Popen([sys.executable, os.path.join(serve_dir, "serve.py"), "--model", gguf, "--ctx", "4096",
                          "--port", str(port)] + flags, env=env, stdout=open(os.path.join(work, "server.log"), "w"),
                         stderr=subprocess.STDOUT)
    try:
        for _ in range(80):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
                break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("server did not start: " + open(os.path.join(work, "server.log")).read()[-800:])
        out = [post(port, b) for b in REQUESTS]
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    time.sleep(0.2)
    with open(log) as f:
        return out, f.read().splitlines()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="absent-")
    try:
        base, cand = os.path.join(tmp, "base"), os.path.join(tmp, "cand")
        export(a.repo, a.baseline, base)
        export(a.repo, a.candidate, cand)
        gguf = os.path.join(tmp, "tiny.gguf")
        subprocess.run([sys.executable, os.path.join(cand, "serve_selftest", "make_gguf.py"), gguf], check=True,
                       capture_output=True)
        with open(os.path.join(cand, "serve.py")) as f:
            has_policy = "--agent-policy" in f.read()
        modes = [("single", [], []), ("agents 2", ["--agents", "2"], ["--agents", "2"])]
        if has_policy:
            modes.append(("agents 2 + --agent-policy", ["--agents", "2"], ["--agents", "2", "--agent-policy"]))
        ok = True
        for name, bflags, cflags in modes:
            wb, wc = os.path.join(tmp, name.replace(" ", "_") + "_b"), os.path.join(tmp, name.replace(" ", "_") + "_c")
            os.makedirs(wb)
            os.makedirs(wc)
            # one fake engine for both sides (the candidate's), so only serve.py differs
            rb, lb = run(base, cand, gguf, bflags, wb)
            rc, lc = run(cand, cand, gguf, cflags, wc)
            same_out, same_cmd = rb == rc, lb == lc
            ok &= same_out and same_cmd
            print(f"{'PASS' if same_out and same_cmd else 'FAIL'} {name}: responses {'identical' if same_out else 'DIFFER'}, "
                  f"engine commands {'identical' if same_cmd else 'DIFFER'} ({len(lc)} lines)")
            if not same_out:
                for i, (x, y) in enumerate(zip(rb, rc)):
                    if x != y:
                        print(f"  request {i}: baseline {json.dumps(x)[:200]}\n             candidate {json.dumps(y)[:200]}")
            if not same_cmd:
                for i, (x, y) in enumerate(zip(lb + [""] * len(lc), lc + [""] * len(lb))):
                    if x != y:
                        print(f"  first differing command {i}: baseline {x[:160]!r} candidate {y[:160]!r}")
                        break
        print("ALL PASS" if ok else "SOME FAIL")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
