#!/usr/bin/env python3
"""Is the plain server's checkpoint the cause of the HTTP-level split, and is it a near-tie?

http_split_check.py (bundle 2, 488a83a): plain serve.py differs from serve.py --agents N (any N, with or without
checkpoints / prefix cache) on one table prompt, at char 51 ('from typing' vs 'from datetime'), fresh and repeated.
agent_split_probe.py: the agent engine equals the default engine when the default engine gets a plain SEQ.
Difference left: plain serve.py sends SEQ with checkpoint positions (the second and the last "<|im_start|>"), so the
prompt's batched prefill passes break at those positions instead of every 16 tokens from 0 (different pass
boundaries = the batched-prefill near-tie class the user accepted on 2026-12-06).

For each table prompt, one default engine (ctx 32768, no MTP, as plain serve.py in the table run):
  A  SEQ without checkpoints, greedy GEN
  B  SEQ with serve.py's checkpoint positions, greedy GEN
At the first split: top-64 logits of the next token on both paths (cold run of prompt + common prefix), then
serve_check.tie_report (both top-2 gaps < 0.1, logits within 0.1, picks in each other's top 2).
RESULT PASS = no genuine split.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve            # noqa: E402
import serve_check as sc   # noqa: E402
from table_bench import PROMPTS   # noqa: E402


def cks(tok, p):   # = serve.py generate(): checkpoints at the second and the last <|im_start|>
    ims = tok.special.get("<|im_start|>")
    starts = [i for i, t in enumerate(p) if t == ims] if ims is not None else []
    return sorted(set(starts[1:2] + starts[-1:]))


def probe_ck(e, toks, ck):
    e.tx("RESET"); e.rd()
    e.seq(toks, ck)
    e.__dict__.pop("_got_first", None)
    e.gen("S", 1)
    return e.first_cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=32768)
    a = ap.parse_args()
    meta = serve.gguf_meta(a.model)
    tok, tmpl = serve.Tokenizer(meta), serve.Template(meta)
    stops = sorted({t for s in ("<|im_end|>", "<|endoftext|>") for t in tok.encode(s, special=True)})
    prompts = [tok.encode(tmpl.render([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False), special=True)
               for p in PROMPTS]
    e = sc.Eng(argparse.Namespace(model=a.model, mtp="", nd=0, ctx=a.ctx))
    res = [0, 0, 0]
    for i, p in enumerate(prompts):
        ck = cks(tok, p)
        e.tx("RESET"); e.rd(); e.seq(p); ra, _ = e.gen("G", a.gen, stops)
        e.tx("RESET"); e.rd(); e.seq(p, ck); rb, _ = e.gen("G", a.gen, stops)
        k = next((j for j in range(min(len(ra), len(rb))) if ra[j] != rb[j]), None)
        if k is None:
            print(f"INFO prompt {i} ({len(p)} tokens, checkpoints {ck}): exact ({len(ra)} tokens)", flush=True)
            res[0] += 1
            continue
        print(f"INFO prompt {i} ({len(p)} tokens, checkpoints {ck}): split at generated token {k}: "
              f"no ckpt {tok.decode(ra[max(0, k - 4):k + 3])!r} vs ckpt {tok.decode(rb[max(0, k - 4):k + 3])!r}", flush=True)
        ca = sc.probe(e, p + ra[:k])
        cb = probe_ck(e, p + ra[:k], ck)
        tie = sc.tie_report(f"prompt {i} at token {k}", ca, cb, la="SEQ without checkpoints", lb="SEQ with serve.py checkpoints")
        res[1 if tie else 2] += 1
        print(f"INFO prompt {i}: {'near-tie' if tie else 'GENUINE'}", flush=True)
    e.tx("QUIT"); e.p.wait(timeout=30)
    print(f"SPLIT SUMMARY: {res[0]} exact, {res[1]} near-tie, {res[2]} genuine (checkpoint pass boundaries vs none)")
    print("RESULT:", "PASS" if not res[2] else "FAIL (genuine split)")
    return 0 if not res[2] else 1


if __name__ == "__main__":
    sys.exit(main())
