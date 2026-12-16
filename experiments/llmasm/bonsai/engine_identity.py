#!/usr/bin/env python3
"""M1 (stage 1, 2026-12-13): two engine configurations must produce the SAME token ids. Default use: plain decoding
(A) vs MTP decoding (B) with identical sampling settings, after upstream llm.asm PR #241 found MTP greedy tokens that
differed from --no-mtp (wrong context restore, different kernels in the verify batch, different attention split
thresholds). Also used for one-slot vs ring PTQ1_0 state (A and B both plain).

Each prompt runs in GEN G (GPU greedy) and GEN S (host picks, greedy = the sampled path's passes) on both engines.
Prompts: the serve_check styles, two filler prompts whose generation crosses the 256-position attention chunk
boundary (and 512), a ~1K prompt (batched prefill + remainder passes), and a two-turn chat whose second turn reuses
the live cache / a checkpoint. Engines run one at a time (6 GB GPU).

At the first divergent token: its index and position, both ids, the B pass that emitted it (pass number, position,
column count, accepted count, column of the token: 0 = the trunk's own column, >0 = an accepted draft) and the A
pass; then the top-64 logits at that point from cold runs on both engines -> exact / near-tie / genuine.
RESULT: PASS only if every comparison is exact (identity is the requirement; a near-tie split is reported as FAIL
with its class, so it can be traced to a kernel).

    python3 engine_identity.py --model M.gguf --label q2_adapt --a-env "" --b-env "BONSAI_MTP=/path/mtp.gguf"
"""
import argparse
import sys

from ident_common import HERE, IEng, first_split, locate, parse_env, passes_summary, tie

sys.path.insert(0, HERE)
import serve   # noqa: E402


def build_prompts(model, quick, prompt_set="suite"):
    import serve_check as sc
    meta = serve.gguf_meta(model)
    tok, tmpl = serve.Tokenizer(meta), serve.Template(meta)
    stops = sorted({t for s in ("<|im_end|>", "<|endoftext|>") for t in tok.encode(s, special=True)})

    def chat(text):
        return tok.encode(tmpl.render([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False), special=True)
    if prompt_set == "table":   # the 4 table_bench prompts as wave_ab.py sends them (one user message, thinking off)
        import table_bench as tb
        return tok, tmpl, stops, [(f"p{i}", chat(p), None) for i, p in enumerate(tb.PROMPTS)]

    P = [(name, toks, None) for name, toks in sc.style_prompts(model)]
    filler = "The river runs past the old mill, and the miller counts every sack of grain. "
    for target in (220, 470):   # generation crosses position 256 (and 512) from below
        n = 1
        while len(chat(filler * n + "Continue the story.")) < target:
            n += 1
        P.append((f"filler{target}", chat(filler * (n - 1) + "Continue the story."), None))
    if not quick:
        doc = " ".join(f"Item {i}: the shipment of {['oak', 'iron', 'salt', 'wool'][i % 4]} arrived at dock {i % 7} on day {i % 30}." for i in range(70))
        P.append(("doc1k", chat(doc + "\nWhich dock received the most shipments? Explain briefly."), None))
        # two turns: turn 2 = turn 1 + the answer + a follow-up, sent with serve.py-style checkpoints
        P.append(("twoturn", chat("Give three tips for keeping a sourdough starter healthy."),
                  "Now explain the second tip in more detail, in two sentences."))
    return tok, tmpl, stops, P


def run_engine(a, env, label, prompts, tok, tmpl, stops):
    e = IEng(a.model, a.ctx, env, label, verbose=a.verbose)
    res = {}
    for name, toks, follow in prompts:
        for mode in a.modes.split(","):
            e.reset()
            e.seq(toks)
            ids, done, plog, _ = e.gen(mode, a.gen, stops)
            res[(name, mode, 1)] = (toks, ids, plog, done)
            if follow:   # turn 2 reuses the cache: checkpoints as serve.py sends them (second and last <|im_start|>)
                t2 = toks + ids + tok.encode(tmpl.render([{"role": "user", "content": follow}], add_generation_prompt=True,
                                                         enable_thinking=False), special=True)
                ims = tok.special.get("<|im_start|>")
                starts = [i for i, t in enumerate(t2) if t == ims]
                ck = sorted(set(starts[1:2] + starts[-1:]))
                reuse, how = e.seq(t2, ck)
                ids2, done2, plog2, _ = e.gen(mode, a.gen, stops)
                res[(name, mode, 2)] = (t2, ids2, plog2, dict(done2, reuse=reuse, how=how))
    return e, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="config")
    ap.add_argument("--a-env", default="", help="engine A env, e.g. '' (plain)")
    ap.add_argument("--b-env", default="", help="engine B env, e.g. 'BONSAI_MTP=/m/mtp.gguf,BONSAI_ND_ADAPT=0,BONSAI_ND=1'")
    ap.add_argument("--a-name", default="plain")
    ap.add_argument("--b-name", default="MTP")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=160)
    ap.add_argument("--modes", default="G,S")
    ap.add_argument("--quick", action="store_true", help="styles + filler prompts only")
    ap.add_argument("--prompt-set", default="suite", choices=["suite", "table"], help="table = wave_ab.py's 4 prompts")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    tok, tmpl, stops, prompts = build_prompts(a.model, a.quick, a.prompt_set)
    print(f"INFO {a.label}: {len(prompts)} prompts x modes {a.modes}, gen {a.gen}, ctx {a.ctx}; A = {a.a_name} [{a.a_env or '-'}], B = {a.b_name} [{a.b_env or '-'}]", flush=True)
    ea, ra = run_engine(a, parse_env(a.a_env), a.a_name, prompts, tok, tmpl, stops)
    ea.quit()
    eb, rb = run_engine(a, parse_env(a.b_env), a.b_name, prompts, tok, tmpl, stops)
    splits, counts = [], [0, 0, 0]
    for key in ra:
        name, mode, turn = key
        toks, ia, pa, da = ra[key]
        tb, ib, pb, db = rb[key]
        prA, decA = passes_summary(pa)
        prB, decB = passes_summary(pb)
        cols = {c: decB.count(c) for c in sorted(set(decB))}
        extra = f", turn-2 reuse A {da.get('how')}@{da.get('reuse')} B {db.get('how')}@{db.get('reuse')}" if turn == 2 else ""
        if tb != toks:   # turn 2 prompt contains turn 1's answer: a turn-1 split already makes them differ
            print(f"INFO {a.label} {name}/{mode} turn {turn}: skipped (turn 1 differed)", flush=True)
            continue
        k = first_split(ia, ib)
        if k is None:
            counts[0] += 1
            print(f"INFO {a.label} {name}/{mode} turn {turn}: exact ({len(ia)} tokens; prompt {len(toks)}; B decode passes by columns {cols}{extra})", flush=True)
            continue
        la, lb = locate(pa, k), locate(pb, k)
        print(f"INFO {a.label} {name}/{mode} turn {turn}: FIRST DIVERGENT TOKEN {k} (position {len(toks) + k}): "
              f"{a.a_name} {ia[k] if k < len(ia) else 'end'} vs {a.b_name} {ib[k] if k < len(ib) else 'end'}; "
              f"text {tok.decode(ia[max(0, k - 4):k + 3])!r} vs {tok.decode(ib[max(0, k - 4):k + 3])!r}", flush=True)
        print(f"INFO {a.label} {name}/{mode} turn {turn}: pass config {a.b_name}: {lb}; {a.a_name}: {la}; "
              f"{a.b_name} decode passes by columns {cols}; prompt passes A {' '.join(prA[:12])}{' ...' if len(prA) > 12 else ''} | "
              f"B {' '.join(prB[:12])}{' ...' if len(prB) > 12 else ''}{extra}", flush=True)
        splits.append((key, toks + ia[:k]))
    # classify every split with the top-64 logits of the next token, cold run of the common history on both engines
    cb = {}
    for key, hist in splits:
        eb.reset(); eb.seq(hist); _, _, _, cb[key] = eb.gen("S", 1)
    eb.quit()
    if splits:
        ea = IEng(a.model, a.ctx, parse_env(a.a_env), a.a_name, verbose=a.verbose)
        for key, hist in splits:
            ea.reset(); ea.seq(hist); _, _, _, ca = ea.gen("S", 1)
            t, txt = tie(ca, cb[key])
            counts[1 if t else 2] += 1
            print(f"INFO {a.label} {key[0]}/{key[1]} turn {key[2]}: {'near-tie' if t else 'GENUINE'} ({txt})", flush=True)
        ea.quit()
    for n in eb.notes:
        if "identity guard" in n:
            print(f"INFO {a.label}: B engine: {n}", flush=True)
    print(f"SPLIT SUMMARY {a.label}: {counts[0]} exact, {counts[1]} near-tie, {counts[2]} genuine ({a.a_name} vs {a.b_name})")
    print("RESULT:", "PASS (identical)" if not splits else f"FAIL (not identical: {counts[1]} near-tie, {counts[2]} genuine)")
    return 0 if not splits else 1


if __name__ == "__main__":
    sys.exit(main())
