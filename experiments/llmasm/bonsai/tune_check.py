#!/usr/bin/env python3
"""Tune thread checks (bonsai_serve toggles): correctness of every new path against the old one, speeds, and
per-kernel GPU profiles. Exact matches, near-tie splits and genuine disagreements are counted separately and are
never merged into one pass rate.

Toggles (bonsai_serve.c, old path kept):
  BONSAI_SV_PREP     3 = k_prep_cols3 (new default), 1 = k_prep_cols (old)
  BONSAI_FUSE_DELTA  1 = k_cdelta_cols (new default), 0 = k_conv_cols + k_delta_cols (old)
  BONSAI_SV_ATT      2 = tiled decode attention (new default), 1 = k_attn_split (old)
  BONSAI_PF_ATT      2 = tiled prefill attention (new default), 1 = k_attn_split (old)
  BONSAI_SV_GEMV     _lb / _lb8 = decode mat-vecs with fewer registers (opt-in), default = old kernels

Phases: A correctness (prompt suite; each new toggle alone on the old path, all new, GEMV families vs defaults),
B speed (decode tok/s; cold TTFT at 2K / 16K / 30K new vs old, decode right after the long prompts),
C profiles (PROF after 2K and 8K prompts, new and old).
"""
import argparse
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve_check as sc  # noqa: E402

OLD = {"BONSAI_SV_PREP": "1", "BONSAI_FUSE_DELTA": "0", "BONSAI_SV_ATT": "1", "BONSAI_PF_ATT": "1"}
NEW = {"BONSAI_SV_PREP": "3", "BONSAI_FUSE_DELTA": "1", "BONSAI_SV_ATT": "2", "BONSAI_PF_ATT": "2"}
TOGGLE_NAMES = {"BONSAI_SV_PREP": "decode prep cols3", "BONSAI_FUSE_DELTA": "fused conv+DeltaNet",
                "BONSAI_SV_ATT": "tiled decode attention", "BONSAI_PF_ATT": "tiled prefill attention"}


def eng(a, env, ctx=None):
    keep = {k: os.environ.get(k) for k in list(env) + ["BONSAI_SV_GEMV", "BONSAI_SV_PROFILE"]}
    os.environ.pop("BONSAI_SV_GEMV", None); os.environ.pop("BONSAI_SV_PROFILE", None)
    os.environ.update(env)
    c0 = a.ctx
    if ctx: a.ctx = ctx
    try:
        return sc.Eng(a)
    finally:
        a.ctx = c0
        for k, v in keep.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v


def quit_(e):
    e.tx("QUIT"); e.p.wait(timeout=60)


def run_suite(e, suite, n):
    res = {}
    for nm, t in suite:
        e.tx("RESET"); e.rd()
        e.seq(t)
        res[nm] = e.gen("G", n)
    return res


def notes_prompt(model, ntok):
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(model))
    notes = [f"Entry {i}: the shipment of {(i * 37) % 500} crates arrived at dock {i % 9} on day {i % 28 + 1}; "
             f"inspector {['Ada', 'Ben', 'Chen', 'Dara'][i % 4]} signed it off." for i in range(ntok // 18 + 50)]
    body = tok.encode("\n".join(notes))[:ntok - 60]
    q = "\n\nWhich dock received the most crates? Explain briefly."
    a = tok.encode(serve.render_fallback([{"role": "user", "content": "Z"}], enable_thinking=False))
    b = tok.encode(serve.render_fallback([{"role": "user", "content": "Z" + q}], enable_thinking=False))
    zt = tok.encode("Z")
    i = next(j for j in range(len(a)) if a[j:j + len(zt)] == zt)   # chat prefix ends where the content starts
    # chat prefix + notes + question + end of turn / assistant prefix: the layout of a real request
    return a[:i] + body + b[i + len(zt):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--nd", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--toks", required=True, help="comma-separated prompt ids (the engine-check story prompt)")
    ap.add_argument("--ngen", type=int, default=48)
    ap.add_argument("--long", default="16000,30000", help="TTFT lengths beyond 2K ('' skips)")
    ap.add_argument("--phases", default="ABC")
    a = ap.parse_args()
    P = [int(x) for x in a.toks.split(",")]
    LP = (P * (2048 // len(P) + 1))[:2048]
    suite = [("2K prompt", LP), ("story", P)] + sc.style_prompts(a.model) + [(f"length {k}", P[:k]) for k in (15, 16, 17, 33)] + \
        sc.long_prompts(a.model)
    summary = []

    if "A" in a.phases:
        print(f"== A. correctness: {len(suite)} prompts x {a.ngen} greedy tokens per config", flush=True)
        # (label, env, baseline key): each new toggle alone on the old path, all new, GEMV families on the defaults
        cfgs = [("ALL NEW (defaults)", dict(NEW), "old")]
        for k in NEW:
            env = dict(OLD); env[k] = NEW[k]
            cfgs.append((f"{TOGGLE_NAMES[k]} alone", env, "old"))
        for g in ("_lb", "_lb8"):
            env = dict(NEW); env["BONSAI_SV_GEMV"] = g
            cfgs.append((f"decode mat-vec {g} (on defaults)", env, "new"))
        base = {}
        for key, env in (("old", OLD), ("new", NEW)):
            e = eng(a, env)
            base[key] = run_suite(e, suite, a.ngen)
            quit_(e)
        pending = {"old": [], "new": []}   # probes at divergence points, on the baseline engine
        rows = []
        for label, env, bk in cfgs:
            if label.startswith("ALL NEW"):
                R = base["new"]
                e = eng(a, env)
            else:
                e = eng(a, env)
                R = run_suite(e, suite, a.ngen)
            exact, pts = [], []
            for nm, t in suite:
                n, eq = sc.same(base[bk][nm][0], R[nm][0])
                if eq: exact.append(nm)
                else: pts.append((nm, t + base[bk][nm][0][:n], f"identical for {n}/{len(R[nm][0])}"))
            cand = [sc.probe(e, t) for _, t, _ in pts]
            quit_(e)
            rows.append([label, bk, exact, pts, cand])
            pending[bk].append(len(rows) - 1)
        tot = [0, 0, 0]
        for bk, idx in pending.items():
            if not any(rows[i][3] for i in idx): continue
            e = eng(a, OLD if bk == "old" else NEW)
            for i in idx:
                label, _, exact, pts, cand = rows[i]
                ties, real = [], []
                for (nm, t, info), c in zip(pts, cand):
                    tie = sc.tie_report(f"{label} vs {bk} path, {nm}", c, sc.probe(e, t), la=label, lb=f"{bk} path")
                    (ties if tie else real).append(f"{nm} ({info})")
                rows[i].append((ties, real))
            quit_(e)
        for r in rows:
            label, bk, exact, pts, cand = r[:5]
            ties, real = r[5] if len(r) > 5 else ([], [])
            tot[0] += len(exact); tot[1] += len(ties); tot[2] += len(real)
            line = (f"{label} vs {bk} path: {len(exact)} of {len(suite)} exact, {len(ties)} near-tie, {len(real)} genuine"
                    + (f" [near-tie: {'; '.join(ties)}]" if ties else "") + (f" [GENUINE: {'; '.join(real)}]" if real else ""))
            print("RESULT " + line, flush=True); summary.append(line)
        line = f"CORRECTNESS: {tot[0]} exact, {tot[1]} near-tie splits, {tot[2]} genuine disagreements"
        print("RESULT " + line, flush=True); summary.append(line)

    if "B" in a.phases:
        print("== B. speed (cold prompts; decode = greedy MTP tokens after the prompt)", flush=True)
        lens = [2048] + [int(x) for x in a.long.split(",") if x.strip()]
        prompts = {2048: LP}
        for n in lens[1:]:
            prompts[n] = notes_prompt(a.model, n)
        sp = {}
        for key, env in (("old", OLD), ("new", NEW), ("new+_lb8", dict(NEW, BONSAI_SV_GEMV="_lb8")), ("new+_lb", dict(NEW, BONSAI_SV_GEMV="_lb"))):
            e = eng(a, env)
            d = []
            for r in range(3):   # short-context decode: story prompt, 128 tokens
                e.tx("RESET"); e.rd(); e.seq(P)
                ids, st = e.gen("G", 128)
                d.append(st["n"] / st["decode_ms"] * 1e3)
            sp[(key, "decode short")] = statistics.median(d)
            print(f"SPEED {key}: decode after {len(P)}-token prompt {statistics.median(d):.1f} tok/s (runs {', '.join(f'{x:.1f}' for x in d)})", flush=True)
            if key in ("old", "new"):
                for n in lens:
                    e.tx("RESET"); e.rd(); e.seq(prompts[n])
                    ids, st = e.gen("G", 64)
                    sp[(key, f"TTFT {n}")] = st["prompt_ms"] / 1e3
                    sp[(key, f"decode {n}")] = st["n"] / st["decode_ms"] * 1e3
                    print(f"SPEED {key}: {len(prompts[n])}-token prompt {st['prompt_ms'] / 1e3:.2f} s ({len(prompts[n]) / st['prompt_ms'] * 1e3:.0f} tok/s), "
                          f"then decode {st['n'] / st['decode_ms'] * 1e3:.1f} tok/s", flush=True)
            quit_(e)
        for k in sorted({k for _, k in sp}):
            o, n_ = sp.get(("old", k)), sp.get(("new", k))
            if o and n_:
                faster = (o / n_) if k.startswith("TTFT") else (n_ / o)
                unit = "s" if k.startswith("TTFT") else "tok/s"
                line = f"SPEED {k}: old {o:.2f} {unit}, new {n_:.2f} {unit} = {faster:.3f}x"
                if k == "decode short":
                    line += "".join(f", {g} {sp[(g, k)]:.2f} ({sp[(g, k)] / n_:.3f}x new)" for g in ("new+_lb", "new+_lb8") if (g, k) in sp)
                print("RESULT " + line, flush=True); summary.append(line)

    if "C" in a.phases:
        print("== C. per-kernel GPU profiles (PROF: 3 runs, medians; [prof] lines)", flush=True)
        for key, env in (("new", NEW), ("old", OLD)):
            e = eng(a, dict(env, BONSAI_SV_PROFILE="1"))
            for n, t in ((2048, LP), (8000, notes_prompt(a.model, 8000))):
                print(f"-- profile {key}, after a {len(t)}-token prompt", flush=True)
                e.tx("RESET"); e.rd(); e.seq(t); e.gen("G", 8)
                e.tx("PROF"); r = e.rd()
                if not r.startswith("OK"): print("WARN prof:", r, flush=True)
            quit_(e)

    print("== SUMMARY", flush=True)
    for s in summary: print("  " + s, flush=True)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"tune_check done in {time.time() - t0:.0f} s", flush=True)
