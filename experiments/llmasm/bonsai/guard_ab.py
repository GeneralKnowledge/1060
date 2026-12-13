#!/usr/bin/env python3
"""M1 side effect check (2026-12-13): the identity guard (bonsai_serve.c gemvc) replaces the PTQ1_0 fallback GEMM
k_ptq1g8w4 with per-column 1-column kernels for EVERY 3-4 column pass that has no exact multi-column kernel. On the
27B (hidden 5120, K % 4096 != 0) that includes the short 1-4 column prompt passes at the end of each prompt, so the
default 27B prompt path changes arithmetic (now = 1-column decoding) and maybe speed. This compares the base binary
(before the guard) with the new one on the same prompts: generated ids, prompt ms (TTFT of the engine), decode ms,
and which prompt passes ran as 1-4 column passes.

  python3 guard_ab.py --model 27B.gguf --old ./bonsai_serve_base --new ./bonsai_serve [--env 'BONSAI_MTP=...']
"""
import argparse
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ident_common import IEng, parse_env, passes_summary, first_split, tie  # noqa: E402
import serve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--env", default="")
    ap.add_argument("--new-env", default="", help="extra env for the new engine only (same binary A/B, e.g. BONSAI_PF_NARROW=1)")
    ap.add_argument("--label", default="27b")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--classify", action="store_true", help="classify id splits (near-tie / genuine) from GEN S trajectories")
    a = ap.parse_args()
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    base = ("The history of the printing press is a story of many small improvements. "
            "Explain, step by step, how movable type changed the cost of books in Europe, and give two examples.")
    words = base.split()
    prompts = []
    for n in (19, 31, 46, 63, 77):   # different remainders after the 16-column passes
        ids = tok.encode(" ".join((words * 4)[:n]))
        prompts.append(ids)
    env = parse_env(a.env)
    res = {}
    for name, exe in (("old", a.old), ("new", a.new)):
        e = IEng(a.model, a.ctx, dict(env, BONSAI_SERVE_EXE=exe, **(parse_env(a.new_env) if name == "new" else {})), label=f"{a.label}-{name}")
        out = []
        for r in range(a.rounds):
            for i, p in enumerate(prompts):
                e.reset()
                e.seq(p)
                ids, done, plog, _ = e.gen("G", a.gen)
                if r == 0:
                    out.append({"ids": ids, "pms": [done["pms"]], "dms": [done["dms"]], "plog": plog})
                    if a.classify:   # host-greedy rerun keeps every token's top-64 (same picks as G) to classify splits
                        e.reset(); e.seq(p); sids, _, _, _ = e.gen("S", a.gen)
                        out[-1]["sids"], out[-1]["allc"] = sids, list(e.allc)
                else:
                    out[i]["pms"].append(done["pms"])
                    out[i]["dms"].append(done["dms"])
        e.quit()
        res[name] = out
    same = 0
    for i, p in enumerate(prompts):
        o, n = res["old"][i], res["new"][i]
        k = first_split(o["ids"], n["ids"])
        pr, _ = passes_summary(n["plog"])
        cols = [x for x in pr if not x.startswith("pf@")]
        txt = "identical" if k is None else f"SPLIT at generated token {k} (old {o['ids'][k] if k < len(o['ids']) else '-'} new {n['ids'][k] if k < len(n['ids']) else '-'})"
        same += k is None
        if k is not None and a.classify:
            ks = first_split(o["sids"], n["sids"])
            if ks is None:
                txt += "; host-greedy (S) runs identical"
            elif ks < len(o["allc"]) and ks < len(n["allc"]):
                t, tt = tie(o["allc"][ks], n["allc"][ks])
                g2 = lambda c: sorted(c.values(), reverse=True)[:2]
                ga, gb = g2(o["allc"][ks]), g2(n["allc"][ks])
                acc = max(ga[0] - ga[1], gb[0] - gb[1]) < 0.1
                txt += (f"; S split at {ks}: {'near-tie' if t else 'strict-checker genuine'} ({tt}); top-2 gaps {ga[0] - ga[1]:.4f} / {gb[0] - gb[1]:.4f}"
                        f" -> {'near-tie' if acc else 'GENUINE'} under the accepted rule (gap < 0.1)")
        print(f"GUARD_AB {a.label} prompt {len(p)} tok: ids {txt}; prompt ms old {statistics.median(o['pms']):.1f} new {statistics.median(n['pms']):.1f}; "
              f"decode ms old {statistics.median(o['dms']):.1f} new {statistics.median(n['dms']):.1f}; short prompt passes {' '.join(cols) or 'none'}", flush=True)
    po = sum(statistics.median(x["pms"]) for x in res["old"])
    pn = sum(statistics.median(x["pms"]) for x in res["new"])
    print(f"GUARD_AB SUMMARY {a.label}: {same}/{len(prompts)} prompts identical ids; total prompt ms old {po:.0f} new {pn:.0f} ({pn / po:.3f}x)")


if __name__ == "__main__":
    main()
