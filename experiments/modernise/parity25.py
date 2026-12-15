#!/usr/bin/env python3
"""parity25.py - our no-CUDA engine vs the PrismML fork (llama-server) on one 27B PTQ1_0 GGUF, at several prompt lengths.

Older Model Modernisation Study, step M0 (thread "Modernise Bonsai with Qwen4 ideas"). A 64-token smoke test is not
enough to show that a new checkpoint (Ternary Bonsai 2.5 27B, Qwen3.8 base) runs correctly in our engine, so this
compares greedy continuations after prompts whose lengths straddle the boundaries where the two implementations
change code paths: the DeltaNet conv window (4), prefill tiles and DeltaNet chunks (16/64), the fork's micro-batch
(512), and longer prompts where attention over thousands of positions and many recurrent-state updates dominate.

For every length: RESET, prompt, NGEN greedy tokens with host-side picks (our top-1/top-2 gap at every position),
then the fork on the same ids (n_probs 2: its own top-2 gap). The first differing position is classed
  exact     identical NGEN tokens
  near-tie  first difference where either side's top-2 gap < TIE nats (the project's rule; later tokens diverge)
  genuine   anything else (a failure)
Both engines run one after the other (the GPU holds one 27B). Usage:
  parity25.py MODEL CUBIN FORK_BIN_DIR --lengths 4,5,63,64,65,... --ngen 48 --json out.json [--ngl 56] [--tie 0.1]
"""
import argparse, json, lzma, os, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BON = os.path.join(HERE, "..", "llmasm", "bonsai")
sys.path.insert(0, BON)
import serve  # noqa: E402  GGUF tokenizer
from serve27_check import Engine  # noqa: E402  stdin/stdout driver of bonsai_serve


def corpus(name):
    return lzma.open(os.path.join(BON, "kvq_corpus", name + ".txt.xz"), "rt", encoding="utf-8").read()


def fork_run(fork, model, prompts, ngen, ngl, ctx, port, log):
    cmd = [os.path.join(fork, "llama-server"), "-m", model, "-ngl", str(ngl), "-fa", "1", "-np", "1", "-c", str(ctx),
           "--port", str(port), "--host", "127.0.0.1"]
    lf = open(log, "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, GGML_NO_BACKTRACE="1"))
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(url + "/health", timeout=2).read(); break
            except Exception:
                if p.poll() is not None:
                    raise SystemExit(f"fork llama-server exited ({p.returncode}); see {log}")
                time.sleep(1)
        out = []
        for name, toks in prompts:
            body = {"prompt": toks, "n_predict": ngen, "temperature": 0, "top_k": 1, "cache_prompt": False,
                    "n_probs": 2, "ignore_eos": True}
            req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=3600))
            probs = r.get("completion_probabilities", [])
            ids = [q["id"] for q in probs]
            gaps = []
            for q in probs:
                tl = q.get("top_logprobs") or q.get("probs") or []
                lp = [t.get("logprob", t.get("prob")) for t in tl]
                gaps.append(lp[0] - lp[1] if len(lp) >= 2 and lp[0] is not None and lp[1] is not None else 99.0)
            t = r.get("timings", {})
            out.append(dict(ids=ids, gaps=gaps, second=[(q.get("top_logprobs") or [{}, {}])[1].get("id") if len(q.get("top_logprobs") or []) > 1 else None for q in probs],
                            prompt_ms=t.get("prompt_ms"), decode_tps=t.get("predicted_per_second")))
            print(f"[fork] {name}: {len(ids)} tokens, prompt {t.get('prompt_ms', 0):.0f} ms, decode {t.get('predicted_per_second', 0):.2f} tok/s", flush=True)
        return out
    finally:
        p.terminate()
        try:
            p.wait(timeout=60)
        except Exception:
            p.kill()


EOG = {248044, 248045, 248046}   # <|endoftext|>, <|im_start|>, <|im_end|> (Qwen3.5 vocab)


def classify(ours, ours_gaps, ref, ref_gaps, ref_second, tie):
    n = min(len(ours), len(ref))
    d = next((i for i in range(n) if ours[i] != ref[i]), None)
    if d is None:
        return ("exact", None, None, None) if len(ours) == len(ref) else ("short", n, None, None)
    if ours[d] in EOG:   # the fork runs with ignore_eos (end tokens masked), our engine does not: same text up to the end
        return ("end", d, ours_gaps[d] if d < len(ours_gaps) else None, ref_gaps[d] if d < len(ref_gaps) else None)
    og = ours_gaps[d] if d < len(ours_gaps) else 99.0
    rg = ref_gaps[d] if d < len(ref_gaps) else 99.0
    swapped = ref_second[d] == ours[d] if d < len(ref_second) else False
    kind = "near-tie" if min(og, rg) < tie and (swapped or og < tie) else "genuine"
    return kind, d, og, rg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("cubin"); ap.add_argument("fork")
    ap.add_argument("--lengths", default="1,4,5,63,64,65,256,511,512,513,1024,2049,4097")
    ap.add_argument("--code-lengths", default="513,2049", help="lengths also run on source code instead of prose")
    ap.add_argument("--ngen", type=int, default=48)
    ap.add_argument("--ngl", type=int, default=56, help="fork layers on the GPU (the rest on the CPU: a reference, not a race)")
    ap.add_argument("--tie", type=float, default=0.1)
    ap.add_argument("--port", type=int, default=8191)
    ap.add_argument("--json", required=True); ap.add_argument("--logdir", default=".")
    a = ap.parse_args()
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    prose = tok.encode(corpus("prose"), add_bos=False)
    code = tok.encode(corpus("code"), add_bos=False)
    prompts = [(f"prose-{L}", prose[:L]) for L in map(int, a.lengths.split(","))]
    prompts += [(f"code-{L}", code[:L]) for L in map(int, filter(None, a.code_lengths.split(",")))]
    need = max(len(p) for _, p in prompts) + a.ngen + 8
    exe = os.environ.get("BONSAI_SERVE_EXE") or os.path.join(BON, "bonsai_serve")
    E = Engine(exe, a.model, a.cubin, None, os.path.join(a.logdir, "parity_engine.log"))
    print(f"[ours] engine ready in {E.load_s:.0f} s, max_ctx {E.ctx}", flush=True)
    ours = []
    for name, P in prompts:
        if len(P) + a.ngen > E.ctx:
            print(f"[ours] {name}: skipped (needs {len(P) + a.ngen} > max_ctx {E.ctx})"); ours.append(None); continue
        E.send("RESET"); E.line()
        E.seq(P)
        ids, gaps, d = E.gen("S", a.ngen)
        ours.append(dict(ids=ids, gaps=gaps, prompt_ms=d["prompt_ms"], decode_tps=1000 * (len(ids) - 1) / max(d["decode_ms"], 1)))
        print(f"[ours] {name}: {len(ids)} tokens, prompt {d['prompt_ms']:.0f} ms, decode {ours[-1]['decode_tps']:.2f} tok/s, min gap {min(gaps):.3f}", flush=True)
    E.quit()
    run = [(n, P) for (n, P), o in zip(prompts, ours) if o is not None]
    ref = fork_run(a.fork, a.model, run, a.ngen, a.ngl, min(need, E.ctx + 64), a.port, os.path.join(a.logdir, "parity_fork.log"))
    rows, it = [], iter(ref)
    for (name, P), o in zip(prompts, ours):
        if o is None:
            rows.append(dict(prompt=name, len=len(P), kind="skipped")); continue
        f = next(it)
        kind, d, og, rg = classify(o["ids"], o["gaps"], f["ids"], f["gaps"], f["second"], a.tie)
        rows.append(dict(prompt=name, len=len(P), kind=kind, first_diff=d, our_gap=og, fork_gap=rg,
                         ours_prompt_ms=o["prompt_ms"], ours_tps=round(o["decode_tps"], 2),
                         fork_prompt_ms=f["prompt_ms"], fork_tps=f["decode_tps"], ours_ids=o["ids"], fork_ids=f["ids"]))
    json.dump(dict(model=a.model, ngen=a.ngen, tie=a.tie, rows=rows), open(a.json, "w"), indent=1)
    print(f"\n| prompt | tokens | result | first diff | our gap | fork gap | ours tok/s | fork tok/s |\n|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["kind"] == "skipped":
            print(f"| {r['prompt']} | {r['len']} | skipped (context) | | | | | |"); continue
        fd = "" if r["first_diff"] is None else r["first_diff"]
        g = lambda x: "" if x is None else f"{x:.3f}"
        print(f"| {r['prompt']} | {r['len']} | {r['kind']} | {fd} | {g(r['our_gap'])} | {g(r['fork_gap'])} | {r['ours_tps']} | {r['fork_tps'] or 0:.2f} |")
    k = [r["kind"] for r in rows if r["kind"] != "skipped"]
    print(f"\nPARITY: {k.count('exact')} exact, {k.count('end')} ended (ours stopped, fork ignores end tokens), {k.count('near-tie')} near-tie, {k.count('genuine')} genuine, {k.count('short')} short "
          f"of {len(k)} prompts -> {'PASS' if not (k.count('genuine') or k.count('short')) else 'FAIL'}")
    sys.exit(0 if not (k.count("genuine") or k.count("short")) else 1)


if __name__ == "__main__":
    main()
