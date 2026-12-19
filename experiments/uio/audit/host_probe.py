#!/usr/bin/env python3
"""Audit bundle part H: host-side cost of the serve path that no engine counter sees (measurement only).

    python3 host_probe.py --model 9B-Q2_0.gguf [--lens 2000,16000,32000]

Times, in serve.py's own code: GGUF metadata read + Tokenizer build, chat-template render, prompt encode at each
length (cold word cache and warm), streaming detokenisation one token at a time, and the sampled-decoding pick
(pick_sampled over 64 candidates). Text = this repository's C/Python/Markdown sources (varied, not repetitive).
Prints HOST lines; the last line is RESULT.
"""
import argparse
import glob
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BONSAI = os.path.join(HERE, "..", "..", "llmasm", "bonsai")
sys.path.insert(0, BONSAI)
import serve  # noqa: E402


def corpus():
    root = os.path.join(HERE, "..", "..")
    files = sorted(glob.glob(os.path.join(root, "**", "*.c"), recursive=True) + glob.glob(os.path.join(root, "**", "*.md"), recursive=True)
                   + glob.glob(os.path.join(root, "**", "*.py"), recursive=True))
    out = []
    for f in files:
        try:
            out.append(open(f, encoding="utf-8", errors="replace").read())
        except OSError:
            pass
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lens", default="2000,16000,32000")
    a = ap.parse_args()
    t = time.perf_counter(); meta = serve.gguf_meta(a.model); t_meta = time.perf_counter() - t
    t = time.perf_counter(); tok = serve.Tokenizer(meta); t_tok = time.perf_counter() - t
    print(f"HOST gguf_meta {t_meta * 1e3:.0f} ms, Tokenizer build {t_tok * 1e3:.0f} ms ({len(tok.tokens)} tokens)", flush=True)
    text = corpus()
    tpl = serve.Template(meta)
    msgs = [{"role": "user", "content": text[:20000]}]
    t = time.perf_counter()
    for _ in range(20):
        tpl.render(msgs, add_generation_prompt=True) if hasattr(tpl, "render") else None
    print(f"HOST template render (20 KB message) {(time.perf_counter() - t) / 20 * 1e3:.2f} ms ({tpl.kind})", flush=True)
    full = None
    for n in [int(x) for x in a.lens.split(",")]:
        chars = n * 4
        while True:   # grow the slice until it encodes to >= n tokens
            seg = text[:chars]
            tok.cache = {}
            t = time.perf_counter(); ids = tok.encode(seg); cold = time.perf_counter() - t
            if len(ids) >= n or chars >= len(text):
                break
            chars = int(chars * n / max(len(ids), 1) * 1.05) + 1000
        t = time.perf_counter(); ids2 = tok.encode(seg); warm = time.perf_counter() - t
        assert ids == ids2
        print(f"HOST encode {len(ids)} tokens ({len(seg)} chars): cold {cold * 1e3:.0f} ms ({len(ids) / cold:.0f} tok/s), "
              f"warm {warm * 1e3:.0f} ms ({len(ids) / warm:.0f} tok/s)", flush=True)
        full = ids
    ids = full[:4000]
    t = time.perf_counter()
    for i in range(len(ids)):
        tok.decode(ids[i:i + 1])
    dt = (time.perf_counter() - t) / len(ids)
    print(f"HOST detokenise one token at a time: {dt * 1e6:.1f} us/token ({len(ids)} tokens)", flush=True)
    rng = random.Random(1)
    cands = sorted([(i, rng.gauss(0, 3)) for i in range(64)], key=lambda c: -c[1])
    n = 20000
    t = time.perf_counter()
    for _ in range(n):
        serve.pick_sampled(cands, 0.7, 40, 0.95, 0.05, rng)
    print(f"HOST pick_sampled 64 candidates: {(time.perf_counter() - t) / n * 1e6:.1f} us/call", flush=True)
    print("RESULT: PASS (host probe)")


if __name__ == "__main__":
    main()
