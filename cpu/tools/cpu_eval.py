#!/usr/bin/env python3
"""Quality + output-identity check for the CPU track (experiment 1). Stdlib only.

    cpu_eval.py --out DIR --data DIR --ternc BIN --model-pq2 F.gguf \
        --engine NAME=server:BIN:MODEL ... --engine NAME=ternc:FMT ... [--n-gsm 20] [--n-code 10] [--threads 6]

The first engine is the reference (it also tokenizes and detokenizes). Greedy, thinking off (empty <think>),
up to --max-tokens per item. For each engine: GSM8K accuracy (last number vs gold), code tasks (tests run with
python3 -I in a temp dir, 10 s timeout) and, against the reference, token identity per item:
exact / near-tie (at the first different token either engine's top-2 logit gap < 0.1) / genuine.
Writes DIR/eval.json and DIR/EVAL.md.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

TEMPLATE = "<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
GSM_SUFFIX = "\nSolve it step by step, then give the final answer on the last line as: The answer is <number>."
STOPS = [151645, 151643]
NEAR_TIE = 0.1


def post(port, path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def start_server(binp, model, port, threads, ctx, log):
    p = subprocess.Popen([binp, "-m", model, "-t", str(threads), "--port", str(port), "-c", str(ctx), "-ngl", "0",
                          "--no-warmup", "-np", "1"], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(240):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return p
        except Exception:
            pass
        if p.poll() is not None:
            sys.exit(f"server {binp} {model} exited, see log")
        time.sleep(0.5)
    p.kill()
    sys.exit("server did not start")


def server_generate(port, ids, n):
    d = post(port, "/completion", {"prompt": ids, "n_predict": n, "temperature": 0, "top_k": 1, "n_probs": 2,
                                   "cache_prompt": False, "stop": [], "return_tokens": True, "samplers": ["top_k"]})
    toks, gaps = [], []
    for p in d.get("completion_probabilities", []):
        toks.append(p["id"])
        tl = p.get("top_logprobs") or p.get("probs") or []
        if len(tl) >= 2 and "logprob" in tl[0]:
            gaps.append(tl[0]["logprob"] - tl[1]["logprob"])
        else:
            gaps.append(float("nan"))
    t = d.get("timings", {})
    return toks, gaps, t.get("predicted_per_second", 0.0), t.get("prompt_per_second", 0.0)


def ternc_generate(binp, model, fmt, prompts, n, threads, workdir):
    bf = Path(workdir) / f"prompts_{fmt}.txt"
    bf.write_text("\n".join(",".join(map(str, p)) for p in prompts) + "\n")
    cmd = [binp, "batch", model, "--fmt", fmt, "--threads", str(threads), "--n", str(n), "--ctx", "4096",
           "--batch-file", str(bf), "--stop", ",".join(map(str, STOPS))]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()
    res, cur = [], None
    for line in out:
        if line.startswith("ids:"):
            pairs = [x.split(":") for x in line[4:].split()]
            cur = ([int(a) for a, _ in pairs], [float(b) for _, b in pairs])
        elif line.startswith("stats:"):
            m = dict(zip(line.split()[1::2], line.split()[2::2]))
            res.append((cur[0], cur[1], float(m.get("gen_tps", 0)), float(m.get("prompt_tps", 0))))
    return res


def strip_stop(toks):
    return toks[:-1] if toks and toks[-1] in STOPS else toks


def grade_gsm(text, gold):
    m = re.findall(r"answer is\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.I) or re.findall(r"-?[\d,]*\.?\d+", text)
    if not m:
        return False
    try:
        return abs(float(m[-1].replace(",", "")) - float(gold.replace(",", ""))) < 1e-6
    except ValueError:
        return False


def grade_code(text, tests):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m[0] if m else text
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.py"
        f.write_text(code + "\n\n" + tests + "\n")
        try:
            r = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, timeout=10)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def compare(ref, ours):
    (rt, rg), (ot, og) = ref, ours
    rt, ot = strip_stop(rt), strip_stop(ot)
    n = min(len(rt), len(ot))
    for i in range(n):
        if rt[i] != ot[i]:
            g = min(rg[i] if i < len(rg) else 9, og[i] if i < len(og) else 9)
            return ("near-tie" if g < NEAR_TIE else "genuine"), i
    if len(rt) != len(ot):
        return "length", n
    return "exact", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ternc", required=True)
    ap.add_argument("--model-pq2", required=True)
    ap.add_argument("--engine", action="append", required=True)
    ap.add_argument("--n-gsm", type=int, default=20)
    ap.add_argument("--n-code", type=int, default=10)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=512)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    gsm = [json.loads(l) for l in (data / "gsm8k-test-first50.jsonl").read_text().splitlines() if l.strip()][:a.n_gsm]
    code = [json.loads(l) for l in (data / "code-tasks-v0.jsonl").read_text().splitlines() if l.strip()][:a.n_code]
    items = [("gsm", g["id"], g["question"] + GSM_SUFFIX, g["answer"]) for g in gsm] + \
            [("code", c["id"], c["prompt"], c["tests"]) for c in code]
    engines = []
    for e in a.engine:
        name, spec = e.split("=", 1)
        engines.append((name, spec.split(":")))
    log = open(out / "servers.log", "ab")
    # reference server: tokenizer + detokenizer for everyone
    ref_name, ref_spec = engines[0]
    assert ref_spec[0] == "server", "first engine must be a server"
    port0 = 8190
    srv0 = start_server(ref_spec[1], ref_spec[2], port0, a.threads, 4096, log)
    prompts = [post(port0, "/tokenize", {"content": TEMPLATE.format(u=u), "add_special": False,
                                         "parse_special": True})["tokens"] for _, _, u, _ in items]
    results = {}
    try:
        for k, (name, spec) in enumerate(engines):
            t0 = time.time()
            if spec[0] == "server":
                if k == 0:
                    port, srv = port0, None
                else:
                    port, srv = port0 + k, start_server(spec[1], spec[2], port0 + k, a.threads, 4096, log)
                gens = [server_generate(port, p, a.max_tokens) for p in prompts]
                if srv:
                    srv.terminate(); srv.wait()
            else:
                gens = ternc_generate(a.ternc, a.model_pq2, spec[1], prompts, a.max_tokens, a.threads, out)
            rows = []
            for (kind, iid, _, gold), (toks, gaps, gtps, ptps) in zip(items, gens):
                text = post(port0, "/detokenize", {"tokens": strip_stop(toks)})["content"]
                ok = grade_gsm(text, gold) if kind == "gsm" else grade_code(text, gold)
                rows.append({"kind": kind, "id": iid, "ok": ok, "toks": toks, "gaps": gaps, "gen_tps": gtps,
                             "prompt_tps": ptps, "text": text})
            results[name] = {"rows": rows, "wall_s": time.time() - t0}
            ng = sum(r["ok"] for r in rows if r["kind"] == "gsm")
            nc = sum(r["ok"] for r in rows if r["kind"] == "code")
            print(f"[eval] {name}: gsm {ng}/{len(gsm)} code {nc}/{len(code)} ({time.time() - t0:.0f} s)", flush=True)
    finally:
        srv0.terminate()
    ref = results[ref_name]["rows"]
    md = ["| engine | GSM8K | code | vs " + ref_name + ": exact / near-tie / genuine / length | median gen tok/s |",
          "|---|---|---|---|---|"]
    for name, _ in engines:
        rows = results[name]["rows"]
        cls = [compare((r0["toks"], r0["gaps"]), (r["toks"], r["gaps"]))[0] for r0, r in zip(ref, rows)]
        for r, c in zip(rows, cls):
            r["vs_ref"] = c
        tps = sorted(r["gen_tps"] for r in rows)
        md.append(f"| {name} | {sum(r['ok'] for r in rows if r['kind'] == 'gsm')}/{len(gsm)} "
                  f"| {sum(r['ok'] for r in rows if r['kind'] == 'code')}/{len(code)} "
                  f"| {cls.count('exact')} / {cls.count('near-tie')} / {cls.count('genuine')} / {cls.count('length')} "
                  f"| {tps[len(tps) // 2]:.1f} |")
    tern = [n for n, s in engines if s[0] == "ternc"]
    for n in tern[1:]:
        same = sum(x["toks"] == y["toks"] and x["gaps"] == y["gaps"]
                   for x, y in zip(results[tern[0]]["rows"], results[n]["rows"]))
        md.append(f"\n{n} vs {tern[0]} (own engine, other weight format): identical ids and logit gaps on {same}/{len(items)} items")
    (out / "eval.json").write_text(json.dumps(results))
    (out / "EVAL.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
