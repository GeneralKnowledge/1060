#!/usr/bin/env python3
"""P1 (stage 1, 2026-12-13): execution-layout invariance of the single-serving prompt path.

Model determinism (same input + same execution path -> same output) is known. This tests the second property: the
same tokens give the same output whatever the pass layout, prefix reuse or checkpoint placement. In bonsai_serve a
prompt position goes through a 16-column batched prefill pass (Q2_0: per-64 activation scales by default, GEMM) or a
1-4 column prompt pass (per-32, mat-vec), and which one depends on where processing starts and where checkpoints cut.

Per prompt, against a COLD run (RESET, SEQ, everything from position 0):
  rem1 / rem15 / rem16 / rem17  cache holds the prompt minus its last 1 / 15 / 16 / 17 tokens (live reuse)
  start1 / start15 / start16    cache holds the first 1 / 15 / 16 tokens (prefill grid shifted by 1 / 15 / 0)
  ckrestore                     cold with a checkpoint at an odd position c, another prompt sharing [0, c), then the
                                prompt again: resumes from the restored checkpoint
  ckcuts                        cold, but SEQ asks for checkpoints at two odd positions (pass boundaries move)
  pf0                           cold on a second engine with BONSAI_PREFILL=0 (no batched passes) [--pf0]
Compared after the prompt: fingerprints (HASH: recurrent state, K/V of every attention layer, full logits of the
next token), the top-64 next-token logits (max |diff|), and greedy ids (GEN G). A split in ids is classified with
the top-64 logits at the split under both layouts (near-tie rule of serve_check). Logged: each layout's prompt pass
partition (BONSAI_PASS_LOG). No arithmetic is changed by this test.

Classes per (prompt, layout): exact (all fingerprints equal, ids equal) / numeric (ids equal, logits or state
differ) / near-tie (ids split, near-tie at the split) / genuine. RESULT: PASS when there is no genuine split (the
layout dependence itself is reported, not failed: it is the accepted batched-prefill near-tie class until decided).
"""
import argparse
import sys

from ident_common import HERE, IEng, first_split, maxdiff, parse_env, passes_summary, tie

sys.path.insert(0, HERE)
import serve   # noqa: E402

VARIANTS = ["rem1", "rem15", "rem16", "rem17", "start1", "start15", "start16", "ckrestore", "ckcuts"]


def prep(e, var, toks):
    """bring engine e to 'toks are the request' with the history of layout var; returns (reuse, how, ck asked)"""
    n = len(toks)
    e.reset()
    if var == "cold":
        return e.seq(toks) + ((),)
    if var.startswith("rem") or var.startswith("start"):
        o = int(var[3:] if var.startswith("rem") else var[5:])
        cut = n - o if var.startswith("rem") else o
        e.seq(toks[:cut]); e.gen("S", 1)          # cache = toks[:cut] (the generated token is not kept as context)
        return e.seq(toks) + ((),)
    c = (n // 2) | 1
    if var == "ckrestore":
        e.seq(toks, [c]); e.gen("S", 1)
        alt = toks[:c] + toks[c + 1:c + 9]         # shares exactly [0, c) (toks[c] != toks[c + 1] assumed; checked below)
        e.seq(alt); e.gen("S", 1)
        return e.seq(toks) + ((c,),)
    if var == "ckcuts":
        ck = sorted({(n // 3) | 1, c + 6 | 1} - {n - 1})
        return e.seq(toks, ck) + (tuple(ck),)
    raise ValueError(var)


def observe(e, var, toks, gen, stops):
    reuse, how, ck = prep(e, var, toks)
    _, _, plog, cands = e.gen("S", 1)
    h = e.hash()
    prep(e, var, toks)
    # host-greedy generation (same picks as GEN G) so every generated token's top-64 logits from THIS trajectory are
    # kept: a split is classified from the two real trajectories at the split (run 1 re-prefilled the history, which
    # runs other passes than decoding did and could not reproduce the split, e.g. both sides picking the same id)
    ids, _, plog_g, _ = e.gen("S", gen, stops)
    pr, _ = passes_summary(plog)
    return {"reuse": reuse, "how": how, "ck": ck, "cands": cands, "hash": h, "ids": ids, "allc": list(e.allc), "prompt_passes": pr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="q2")
    ap.add_argument("--env", default="", help="engine env, e.g. '' (defaults) or 'BONSAI_PF_SCALE=32'")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=96)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--pf0", action="store_true", help="also a cold run on an engine with BONSAI_PREFILL=0")
    ap.add_argument("--nprompts", type=int, default=4)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    from table_bench import PROMPTS
    meta = serve.gguf_meta(a.model)
    tok, tmpl = serve.Tokenizer(meta), serve.Template(meta)
    stops = sorted({t for s in ("<|im_end|>", "<|endoftext|>") for t in tok.encode(s, special=True)})

    def chat(text):
        return tok.encode(tmpl.render([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False), special=True)
    doc = " ".join(f"Note {i}: crate {i * 7 % 13} went from bay {i % 5} to bay {(i * 3) % 5} at hour {i % 24}." for i in range(45))
    prompts = [(f"table{i}", chat(p)) for i, p in enumerate(PROMPTS[:max(0, a.nprompts - 1)])] + [("doc", chat(doc + "\nWhich bay ended with the most crates?"))]
    variants = [v for v in a.variants.split(",") if v]
    env = parse_env(a.env)
    print(f"INFO layout probe {a.label}: {len(prompts)} prompts ({', '.join(f'{n} {len(t)} tok' for n, t in prompts)}), variants {variants}, "
          f"gen {a.gen}, env {env or '{}'}", flush=True)
    e = IEng(a.model, a.ctx, env, a.label, verbose=a.verbose)
    obs, todo = {}, []
    for name, toks in prompts:
        obs[(name, "cold")] = observe(e, "cold", toks, a.gen, stops)
        for v in variants:
            if v == "ckrestore" and toks[(len(toks) // 2) | 1] == toks[((len(toks) // 2) | 1) + 1]:
                print(f"INFO {name} ckrestore: skipped (tokens c and c+1 equal)"); continue
            obs[(name, v)] = observe(e, v, toks, a.gen, stops)
    if a.pf0:
        e.quit()
        e0 = IEng(a.model, a.ctx, dict(env, BONSAI_PREFILL="0"), a.label + "/pf0", verbose=a.verbose)
        for name, toks in prompts:
            obs[(name, "pf0")] = observe(e0, "cold", toks, a.gen, stops)
        e0.quit()
        e = IEng(a.model, a.ctx, env, a.label, verbose=a.verbose)
    classes = {}
    for name, toks in prompts:
        c0 = obs[(name, "cold")]
        print(f"INFO {name} cold: prompt passes {' '.join(c0['prompt_passes'][:10])}{' ...' if len(c0['prompt_passes']) > 10 else ''}", flush=True)
        for v in variants + (["pf0"] if a.pf0 else []):
            o = obs.get((name, v))
            if not o:
                continue
            same = {f: o["hash"][f] == c0["hash"][f] for f in ("state", "kv", "logits")}
            md, nc = maxdiff(c0["cands"], o["cands"])
            k = first_split(c0["ids"], o["ids"])
            cls = "exact" if k is None and all(same.values()) else "numeric" if k is None else None
            line = (f"{name} {v}: reuse {o['how']}@{o['reuse']}{' ck ' + ','.join(map(str, o['ck'])) if o['ck'] else ''}; "
                    f"prompt passes {' '.join(o['prompt_passes'][:8])}{' ...' if len(o['prompt_passes']) > 8 else ''}; "
                    f"state {'=' if same['state'] else 'DIFF'} kv {'=' if same['kv'] else 'DIFF'} logits {'=' if same['logits'] else 'DIFF'} "
                    f"(top-64 max |diff| {md:.5f} over {nc})")
            if cls is None:
                todo.append((name, v, toks + c0["ids"][:k], k, line))
                continue
            classes.setdefault(v, []).append(cls)
            print(f"INFO {line}; ids {'equal' if k is None else 'split'} ({len(c0['ids'])} tokens) -> {cls}", flush=True)
    for name, v, hist, k, line in todo:   # classify ids splits at the split, from the two actual trajectories
        ca, cb = obs[(name, "cold")]["allc"], obs[(name, v)]["allc"]
        if k >= len(ca) or k >= len(cb):
            cls, txt = "GENUINE", "one side stopped earlier (different length)"
        else:
            t, txt = tie(ca[k], cb[k])
            cls = "near-tie" if t else "GENUINE"
            g2 = lambda c: sorted(c.values(), reverse=True)[:2]
            ga, gb = g2(ca[k]), g2(cb[k])
            txt += f"; top-2 gaps {ga[0] - ga[1]:.4f} / {gb[0] - gb[1]:.4f} (accepted 2026-12-06 rule: split at top-2 gap < 0.1 = near-tie: {'yes' if max(ga[0] - ga[1], gb[0] - gb[1]) < 0.1 else 'no'})"
        classes.setdefault(v, []).append(cls)
        print(f"INFO {line}; ids SPLIT at generated token {k}: {cls} ({txt})", flush=True)
    e.quit()
    tot = {c: sum(cl.count(c) for cl in classes.values()) for c in ("exact", "numeric", "near-tie", "GENUINE")}
    for v, cl in classes.items():
        print(f"LAYOUT {a.label} {v}: " + ", ".join(f"{cl.count(c)} {c}" for c in ("exact", "numeric", "near-tie", "GENUINE")))
    print(f"LAYOUT SUMMARY {a.label}: {tot['exact']} exact, {tot['numeric']} numeric (same ids), {tot['near-tie']} near-tie, {tot['GENUINE']} genuine")
    print("RESULT:", "PASS (no genuine split)" + ("; layout-invariant" if tot["exact"] == sum(tot.values()) else "; NOT layout-invariant (see classes)")
          if not tot["GENUINE"] else "FAIL (genuine split)")
    return 0 if not tot["GENUINE"] else 1


if __name__ == "__main__":
    sys.exit(main())
