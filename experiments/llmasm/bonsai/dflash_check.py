#!/usr/bin/env python3
"""Track A DFlash transfer check (2026-12-12): how many tokens per verify pass a block drafter gives Bonsai-9B.

Acceptance only, no speed: runs llama-server on the CPU (PrismML fork: PQ2_0 Bonsai + a DFlash-family drafter, and the
PQ2_0-MTP file for our MTP head as the same-harness baseline;
greedy) on the 4 table prompts plus one copy-heavy edit prompt, and reads draft_n / draft_n_accepted from the server
timings. tokens per pass (tau) = generated / verify passes, verify passes = generated - accepted drafts.
Compare with our MTP head on the same 4 prompts (fork draft log, 2026-12-07): 2.47 at 2 drafts, 2.90 at 3 drafts.

    python3 dflash_check.py --server ~/llama.cpp/build/bin/llama-server --model Bonsai-Q2_0.gguf \
        --draft name=path[,type] ... --nmax 3,7,15 --gen 256 --out runs.jsonl
    python3 dflash_check.py --report runs.jsonl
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

EDIT_PROMPT = ("Rewrite this Python function with type hints and a docstring. Keep the logic and names exactly the same.\n\n"
               "def merge_counts(a, b):\n    out = dict(a)\n    for k, v in b.items():\n        if k in out:\n"
               "            out[k] = out[k] + v\n        else:\n            out[k] = v\n    return out\n\n"
               "def top_n(counts, n):\n    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
               "    return [k for k, _ in items[:n]]\n\n"
               "def normalise(counts):\n    total = sum(counts.values())\n    if total == 0:\n        return {}\n"
               "    return {k: v / total for k, v in counts.items()}\n")


def prompts():
    from table_bench import PROMPTS
    return [(f"table{i}", p) for i, p in enumerate(PROMPTS)] + [("edit", EDIT_PROMPT)]


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def up(url, proc, limit=900):
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def run_config(a, label, draft, dtype, nmax, model=None):
    port = a.port
    url = f"http://127.0.0.1:{port}"
    cmd = [a.server, "-m", model or a.model, "-c", str(a.ctx), "-t", str(a.threads), "--host", "127.0.0.1", "--port", str(port),
           "-np", "1", "--jinja", "--no-warmup"]
    if draft == "mtp":   # the target file carries its own MTP head (Prism fork)
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(nmax), "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"]
    elif draft:
        cmd += ["-md", draft, "--spec-draft-n-max", str(nmax)]
        if dtype:
            cmd += ["--spec-type", dtype]
    log = open(os.path.join(a.logdir, f"server_{label}_{nmax}.log"), "w")
    print("starting:", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    recs = []
    try:
        if not up(url, p):
            print(f"FAIL {label} n{nmax}: server did not start (see {log.name})", flush=True)
            return recs
        for name, content in prompts():
            body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "top_k": 1, "max_tokens": a.gen,
                    "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
            t0 = time.time()
            r = post(url + "/v1/chat/completions", body)
            tm = r.get("timings", {})
            text = r["choices"][0]["message"].get("content") or ""
            n = tm.get("predicted_n") or r.get("usage", {}).get("completion_tokens") or 0
            dn, da = tm.get("draft_n") or 0, tm.get("draft_n_accepted") or 0
            passes = max(1, n - da)
            rec = dict(label=label, nmax=nmax if draft else 0, prompt=name, gen=n, draft_n=dn, draft_acc=da,
                       tau=n / passes if draft else 1.0, secs=time.time() - t0, tok_s=tm.get("predicted_per_second"), text=text)
            print(f"{label} n{nmax} {name}: {n} tokens, drafted {dn} accepted {da}, tau {rec['tau']:.2f}, "
                  f"{rec['tok_s'] or 0:.2f} tok/s", flush=True)
            recs.append(rec)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    finally:
        p.terminate()
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    return recs


def report(path):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    plain = {r["prompt"]: r["text"] for r in recs if r["label"] == "plain"}
    names = [n for n, _ in prompts()]
    out = ["# DFlash transfer check on Bonsai-9B (PrismML llama.cpp fork, cloud CPU, greedy, acceptance only)", "",
           "tau = tokens per verify pass = generated / (generated - accepted drafts). Ours for reference, same 4 table prompts "
           "(fork MTP draft log 2026-12-07): MTP 2 drafts 2.47, 3 drafts 2.90. Speculative texts can differ from plain at near-ties (CPU batch vs single), so tau is measured on slightly different continuations.", "",
           "| drafter | n-max | " + " | ".join(names) + " | table0-3 | all | same text as plain |",
           "|---" * (len(names) + 5) + "|"]
    groups = {}
    for r in recs:
        if r["label"] != "plain":
            groups.setdefault((r["label"], r["nmax"]), []).append(r)
    for (lab, nm), rs in groups.items():
        by = {r["prompt"]: r for r in rs}
        def pooled(keys):
            g = sum(by[k]["gen"] for k in keys if k in by); a = sum(by[k]["draft_acc"] for k in keys if k in by)
            return g / max(1, g - a) if g else 0
        same = sum(1 for k in by if k in plain and by[k]["text"] == plain[k])
        cells = [f"{by[k]['tau']:.2f}" if k in by else "-" for k in names]
        out.append(f"| {lab} | {nm} | " + " | ".join(cells) + f" | {pooled([n for n in names if n.startswith('table')]):.2f} | "
                   f"{pooled(names):.2f} | {same}/{len([k for k in by if k in plain])} |")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report")
    ap.add_argument("--server"); ap.add_argument("--model")
    ap.add_argument("--draft", action="append", default=[], help="label=path[,spec-type]")
    ap.add_argument("--nmax", default="3,7,15"); ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=4096); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=8123); ap.add_argument("--out", default="dflash_runs.jsonl")
    ap.add_argument("--mtp-model", default="", help="target GGUF with a built-in MTP head (runs label 'mtp')")
    ap.add_argument("--mtp-nmax", default="2,3")
    ap.add_argument("--logdir", default="."); ap.add_argument("--plain", action="store_true", help="also run without a drafter")
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    if a.plain:
        run_config(a, "plain", None, None, 0)
    if a.mtp_model:
        for nm in [int(x) for x in a.mtp_nmax.split(",")]:
            run_config(a, "mtp", "mtp", None, nm, model=a.mtp_model)
    for d in a.draft:
        lab, rest = d.split("=", 1)
        path, _, dtype = rest.partition(",")
        for nm in [int(x) for x in a.nmax.split(",")]:
            run_config(a, lab, path, dtype or None, nm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
