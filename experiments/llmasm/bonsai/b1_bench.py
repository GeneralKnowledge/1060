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
CODE = """def load_items(path):
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, qty, price = line.split(",")
            items.append({"name": name, "qty": int(qty), "price": float(price)})
    return items


def total(items):
    return sum(item["qty"] * item["price"] for item in items)
"""
PARA = ("The committee met on Tuesday to review the budget for the coming year. After a long discussion, members agreed "
        "to increase spending on maintenance by ten percent, to postpone the new library wing until the spring, and to "
        "ask the treasurer for a monthly report on cash flow. The chair thanked everyone for their patience and closed "
        "the meeting at nine o'clock.")
COPY_PROMPTS = [   # copy-heavy (K2 prompt lookup)
    ("rename", "Rename the variable `items` to `rows` everywhere in this code and return the full code only:\n\n" + CODE),
    ("repeat", "Repeat the following paragraph exactly, then add one sentence summarising it:\n\n" + PARA),
    ("json", 'Rewrite this as YAML, keeping every value: [{"name": "apple", "qty": 3, "price": 0.5}, {"name": "pear", '
             '"qty": 7, "price": 0.75}, {"name": "plum", "qty": 12, "price": 0.2}, {"name": "kiwi", "qty": 4, "price": 0.6}]'),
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
    ap.add_argument("--configs", default="plain,adapt,depth0", help="plain, adapt, depth0, k2")
    ap.add_argument("--copy", action="store_true", help="also the copy-heavy prompts (K2)")
    ap.add_argument("--only", default="", help="comma list of prompt names")
    ap.add_argument("--k2-env", default="", help="extra env for the k2 engine")
    a = ap.parse_args()
    meta = serve.gguf_meta(a.model)
    tok, tmpl = serve.Tokenizer(meta), serve.Template(meta)
    stops = sorted({t for s in ("<|im_end|>", "<|endoftext|>") for t in tok.encode(s, special=True)})
    plist = PROMPTS + (COPY_PROMPTS if a.copy else [])
    if a.only:
        plist = [x for x in PROMPTS + COPY_PROMPTS if x[0] in a.only.split(",")]
    prompts = [(n, tok.encode(tmpl.render([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False), special=True)) for n, p in plist]
    allc = {"plain": {}, "adapt": {"BONSAI_MTP": a.mtp}, "depth0": dict({"BONSAI_MTP": a.mtp, "BONSAI_ND_DEPTH0": "1"}, **parse_env(a.d0_env)),
            "k2": dict({"BONSAI_MTP": a.mtp, "BONSAI_K2": "1"}, **parse_env(a.k2_env))}
    cfgs = [(c, allc[c]) for c in a.configs.split(",")]
    if cfgs[0][0] != "plain" or "adapt" not in dict(cfgs):
        raise SystemExit("--configs must start with plain and include adapt")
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
                d0 = [x for x in e.notes if "depth 0:" in x or "adaptive drafts:" in x or "prompt lookup" in x]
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
        ks = {c: fs(res["plain"][n]["ids"], res[c][n]["ids"]) for c, _ in cfgs[1:]}
        bad += any(k is not None for k in ks.values())
        ida = "ids = plain" if all(k is None for k in ks.values()) else "ids SPLIT (" + ", ".join(f"{c} @{k}" for c, k in ks.items() if k is not None) + ")"
        ad = statistics.median(res["adapt"][n]["tps"])
        rel = "; ".join(f"{c}/adapt {statistics.median(res[c][n]['tps']) / max(1e-9, ad):.3f}x" for c, _ in cfgs if c not in ("plain", "adapt"))
        print(f"B1 {a.label} {n:7s}: {' | '.join(line)} tok/s; {rel}; {ida}", flush=True)
        for c, _ in cfgs[2:]:
            for x in notes.get((c, n), []):
                print(f"    {c}: {x}")
    print(f"B1 RESULT {a.label}: {'PASS (all ids = plain)' if not bad else f'FAIL ({bad} prompts differ from plain)'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
