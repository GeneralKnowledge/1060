#!/usr/bin/env python3
"""B1 A/B (upstream study stage 2, 2026-12-13): adaptive MTP drafts with and without the depth-0 arm
(BONSAI_ND_DEPTH0=1), plus plain decoding (no MTP) as the floor, on prompts with high and low draft acceptance.
Reports decode tok/s per prompt (median of rounds, rounds interleaved), ids vs plain (must be identical: every pass
shape verifies its drafts), and the engine's depth-0 counters.

  python3 b1_bench.py --model Q2.gguf --mtp MTP.gguf [--rounds 3] [--gen 256] [--d0-env 'BONSAI_ND_D0_MARGIN=0.05']
"""
import argparse
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ident_common import IEng, parse_env, first_split  # noqa: E402
import serve  # noqa: E402

PROMPTS = [
    ("prose", "Write a short, clear explanation of how a refrigerator keeps food cold, for a curious twelve-year-old."),
    ("code", "Write a Python function that parses an ISO 8601 date string and returns a datetime, with error handling."),
    ("hex", "Print 300 random hexadecimal characters with no spaces and no explanation."),
    ("words", "List 80 unrelated, unusual English words separated by commas, with no repetition and no commentary."),
    ("digits", "Write out 200 random decimal digits in groups of five, nothing else."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--d0-env", default="", help="extra env for the depth-0 engine (margin, probe, min)")
    ap.add_argument("--label", default="b1")
    a = ap.parse_args()
    meta = serve.gguf_meta(a.model)
    tok, tmpl = serve.Tokenizer(meta), serve.Template(meta)
    stops = sorted({t for s in ("<|im_end|>", "<|endoftext|>") for t in tok.encode(s, special=True)})
    prompts = [(n, tok.encode(tmpl.render([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False), special=True)) for n, p in PROMPTS]
    cfgs = [("plain", {}), ("adapt", {"BONSAI_MTP": a.mtp}), ("depth0", dict({"BONSAI_MTP": a.mtp, "BONSAI_ND_DEPTH0": "1"}, **parse_env(a.d0_env)))]
    res = {c: {n: {"tps": [], "ids": None} for n, _ in prompts} for c, _ in cfgs}
    notes = {}
    for r in range(a.rounds):   # rounds interleaved: one engine at a time (VRAM), all prompts per engine
        for c, env in cfgs:
            e = IEng(a.model, a.ctx, env, label=f"{a.label}-{c}")
            for n, p in prompts:
                e.reset(); e.seq(p)
                ids, done, _, _ = e.gen("G", a.gen, stops)
                tps = (done["n"] - 1) / (done["dms"] / 1000.0) if done["dms"] > 0 and done["n"] > 1 else 0.0
                res[c][n]["tps"].append(tps)
                if res[c][n]["ids"] is None:
                    res[c][n]["ids"] = ids
                d0 = [x for x in e.notes if "depth 0:" in x or "adaptive drafts:" in x]
                if d0 and r == 0:
                    notes[(c, n)] = d0[-2:]
                e.notes = []
            e.quit()
    bad = 0
    for n, _ in prompts:
        line = []
        for c, _ in cfgs:
            line.append(f"{c} {statistics.median(res[c][n]['tps']):6.1f}")
        def fs(x, y):   # compare the common length (a pass may emit past max_new in other engines; the real one trims)
            m = min(len(x), len(y))
            return first_split(x[:m], y[:m])
        k_a = fs(res["plain"][n]["ids"], res["adapt"][n]["ids"])
        k_d = fs(res["plain"][n]["ids"], res["depth0"][n]["ids"])
        bad += k_a is not None or k_d is not None
        ida = "ids = plain" if k_a is None and k_d is None else f"ids SPLIT (adapt @{k_a}, depth0 @{k_d})"
        rel = statistics.median(res["depth0"][n]["tps"]) / max(1e-9, statistics.median(res["adapt"][n]["tps"]))
        print(f"B1 {a.label} {n:7s}: {' | '.join(line)} tok/s; depth0/adapt {rel:.3f}x; {ida}", flush=True)
        for x in notes.get(("depth0", n), []):
            print(f"    {x}")
    print(f"B1 RESULT {a.label}: {'PASS (all ids = plain)' if not bad else f'FAIL ({bad} prompts differ from plain)'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
