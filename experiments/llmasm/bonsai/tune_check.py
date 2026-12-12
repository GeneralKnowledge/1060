#!/usr/bin/env python3
"""Tune thread checks (bonsai_serve toggles): correctness of every new path against the old one, speeds, and
per-kernel GPU profiles. Exact matches, near-tie splits and genuine disagreements are counted separately and are
never merged into one pass rate.

Toggles (bonsai_serve.c, old path kept):
  BONSAI_SV_PREP     3 = k_prep_cols3 (new default), 1 = k_prep_cols (old)
  BONSAI_FUSE_DELTA  1 = k_cdelta_cols (new default), 0 = k_conv_cols + k_delta_cols (old)
  BONSAI_SV_ATT      2 = tiled decode attention (new default), 1 = k_attn_split (old)
  BONSAI_PF_ATT      3 = tiled prefill attention with V staged (default), 2 = tiled, 1 = k_attn_split (old)

Phases: A correctness (prompt suite; each new toggle alone on the old path, all new),
B speed, interleaved A/B rounds with paired medians (decode tok/s; cold TTFT at 2K / 16K / 30K, decode after them),
C profiles (PROF after 2K and 8K prompts, new and old),
D prefill DeltaNet v4 (default) vs v2 (BONSAI_PF_DELTA=2, bit-identical by construction): TTFT A/B,
S LOSSY prefill activation scale per 64 (BONSAI_PF_SCALE=64) vs per 32: TTFT A/B,
F fidelity of coarser prefill scales: next-token logits after prompts vs the default and vs the one-token path.
"""
import argparse
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve_check as sc  # noqa: E402

OLD = {"BONSAI_PF_SCALE": "32", "BONSAI_PF_DELTA": "2", "BONSAI_SV_PREP": "1", "BONSAI_FUSE_DELTA": "0", "BONSAI_SV_ATT": "1", "BONSAI_PF_ATT": "1", "BONSAI_MTP_PICK": "0", "BONSAI_MTP_Q4": "0"}
NEW = {"BONSAI_PF_SCALE": "64", "BONSAI_PF_DELTA": "4", "BONSAI_SV_PREP": "3", "BONSAI_FUSE_DELTA": "1", "BONSAI_SV_ATT": "2", "BONSAI_PF_ATT": "3", "BONSAI_MTP_PICK": "1", "BONSAI_MTP_Q4": "1"}
TOGGLE_NAMES = {"BONSAI_PF_SCALE": "LOSSY prefill scale per 64", "BONSAI_PF_DELTA": "prefill DeltaNet v4", "BONSAI_SV_PREP": "decode prep cols3", "BONSAI_FUSE_DELTA": "fused conv+DeltaNet",
                "BONSAI_SV_ATT": "tiled decode attention", "BONSAI_PF_ATT": "tiled prefill attention",
                "BONSAI_MTP_PICK": "MTP draft head on the picked column", "BONSAI_MTP_Q4": "MTP layer Q4"}


FAULTS = []          # (where, error): an engine that died (GPU fault, timeout) is recorded and the run goes on
CUR = {"what": "-"}  # the request in flight, named in fault reports
LIVE = []            # engines started and not yet quit (killed after a fault)
ACC = {}             # phase A: configuration label -> ((drafted, accepted), baseline (drafted, accepted))


def guard(where, fn):
    """run fn(); if an engine dies (serve_check.Eng raises SystemExit on '[nvp] FAIL' or EOF), record it, kill the
    engines still running and return None, so one faulting configuration cannot hide the others' results"""
    try:
        return fn()
    except (SystemExit, AssertionError, BrokenPipeError, OSError) as ex:
        msg = f"ENGINE FAULT in {where} during {CUR['what']}: {ex}"
        print("RESULT " + msg, flush=True)
        FAULTS.append(msg)
        while LIVE:
            e = LIVE.pop()
            try: e.p.kill(); e.p.wait(timeout=30)
            except Exception: pass
        time.sleep(5)   # let the driver finish the channel teardown / GPU recovery before the next engine
        return None


def eng(a, env, ctx=None):
    keep = {k: os.environ.get(k) for k in list(env) + ["BONSAI_SV_GEMV", "BONSAI_SV_PROFILE"]}
    os.environ.pop("BONSAI_SV_GEMV", None); os.environ.pop("BONSAI_SV_PROFILE", None)
    os.environ.update(env)
    c0 = a.ctx
    if ctx: a.ctx = ctx
    try:
        CUR["what"] = "engine start " + ",".join(f"{k}={v}" for k, v in sorted(env.items()))
        e = sc.Eng(a)
        LIVE.append(e)
        return e
    finally:
        a.ctx = c0
        for k, v in keep.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v


def quit_(e):
    e.tx("QUIT"); e.p.wait(timeout=60)
    if e in LIVE: LIVE.remove(e)


def run_suite(e, suite, n):
    res = {}
    for nm, t in suite:
        CUR["what"] = f"prompt '{nm}' ({len(t)} tokens)"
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


def ab_rounds(a, cfg, lens, prompts, P, summary, label=""):
    """interleaved A/B (as hetero/stage1/run_ab.sh): each round runs "old" then "new" (order alternates per round),
    a fresh engine per configuration (two engines do not fit 6 GB at ctx 32K); speed-up = median of the per-round
    ratios (paired), every round's numbers printed"""
    meas = {}   # (metric, round) -> {"old": v, "new": v}
    for r in range(a.rounds):
        for key in (("old", "new") if r % 2 == 0 else ("new", "old")):
            def run_round(key=key, r=r):
                e = eng(a, cfg[key])
                CUR["what"] = f"round {r + 1} decode"
                e.tx("RESET"); e.rd(); e.seq(P)
                ids, st = e.gen("G", 128)
                meas.setdefault(("decode short tok/s", r), {})[key] = st["n"] / st["decode_ms"] * 1e3
                for n in lens:
                    if n >= 24000 and r >= a.long_rounds:
                        continue
                    CUR["what"] = f"round {r + 1}, {len(prompts[n])}-token prompt"
                    e.tx("RESET"); e.rd(); e.seq(prompts[n])
                    ids, st = e.gen("G", 64)
                    meas.setdefault((f"TTFT {n} s", r), {})[key] = st["prompt_ms"] / 1e3
                    meas.setdefault((f"decode after {n} tok/s", r), {})[key] = st["n"] / st["decode_ms"] * 1e3
                quit_(e)
            guard(f"{label}speed round {r + 1} {key}", run_round)
        row = "; ".join(f"{m} old {v.get('old', float('nan')):.2f} new {v.get('new', float('nan')):.2f}" for (m, rr), v in meas.items() if rr == r)
        print(f"SPEED {label}round {r + 1}: {row}", flush=True)
    for m in dict.fromkeys(k for k, _ in meas):
        pairs = [v for (mm, _), v in meas.items() if mm == m and "old" in v and "new" in v]
        if not pairs: continue
        # speed-up > 1 = new faster (time: old/new; throughput: new/old)
        ratios = [(p["old"] / p["new"]) if m.startswith("TTFT") else (p["new"] / p["old"]) for p in pairs]
        line = (f"SPEED {label}{m}: old median {statistics.median(p['old'] for p in pairs):.2f}, new median {statistics.median(p['new'] for p in pairs):.2f}, "
                f"paired speed-up median {statistics.median(ratios):.3f}x (min {min(ratios):.3f}, max {max(ratios):.3f}, {len(pairs)} rounds)")
        print("RESULT " + line, flush=True); summary.append(line)


def fidelity(a, suite, LP, summary):
    """phase F: how far coarser prefill activation scales move the next-token distribution at the end of a prompt.
    Every probe is a cold prompt; the top-64 logits after it are compared between configurations. Yardstick: the
    one-token path (BONSAI_PREFILL=0, the decode kernels with per-32 scales, no GEMM) against the default batched
    prefill, a difference already accepted (near-ties) when batched prefill became the default."""
    import math
    probes = [(nm, t) for nm, t in suite if len(t) <= 9000]
    probes += [(f"2K prefix {k}", LP[:k]) for k in (512, 1024, 1536)]
    big = [(f"notes {n}", notes_prompt(a.model, n)) for n in (int(x) for x in a.f_long.split(",") if x.strip())]
    cfgs = [("default (per 32)", dict(NEW, BONSAI_PF_SCALE="32"), True), ("one-token path (PREFILL=0)", dict(NEW, BONSAI_PF_SCALE="32", BONSAI_PREFILL="0"), False),
            ("scale per 64", dict(NEW, BONSAI_PF_SCALE="64"), True), ("scale per 64, per-32 GEMM", dict(NEW, BONSAI_PF_SCALE="64", BONSAI_PF_SCALE_GEMM32="1"), True),
            ("scale per 4096 (reference only)", dict(NEW, BONSAI_PF_SCALE="4096"), True)]
    print(f"== F. fidelity: {len(probes)} prompts (+ {len(big)} long, batched configurations only), top-64 next-token logits per configuration", flush=True)
    got = {}
    for label, env, do_big in cfgs:
        def run(label=label, env=env, do_big=do_big):
            e = eng(a, env)
            for nm, t in probes + (big if do_big else []):
                CUR["what"] = f"fidelity {label}: {nm} ({len(t)} tokens)"
                got[(label, nm)] = sc.probe(e, t)
            quit_(e)
        guard(f"fidelity {label}", run)

    def cmp(ca, cb):   # KL(a || b) over a's top-64 (both renormalised there), top-1 same, largest |logit diff| over a's top 16
        ids = sorted(ca, key=lambda i: -ca[i])
        lo = min(cb.values())
        la = [ca[i] for i in ids]; lb = [cb.get(i, lo) for i in ids]
        ma, mb = max(la), max(lb)
        pa = [math.exp(x - ma) for x in la]; pb = [math.exp(x - mb) for x in lb]
        za, zb = sum(pa), sum(pb)
        kl = sum(p / za * (math.log(p / za) - math.log(max(q / zb, 1e-30))) for p, q in zip(pa, pb))
        top_a = ids[0]; top_b = max(cb, key=lambda i: cb[i])
        dmax = max(abs(ca[i] - cb[i]) for i in ids[:16] if i in cb) if any(i in cb for i in ids[:16]) else float("nan")
        gap = la[0] - la[1]
        return kl, top_a == top_b, dmax, gap

    names = [nm for nm, _ in probes]
    for ref in ("default (per 32)", "one-token path (PREFILL=0)"):
        for label, _, do_big in cfgs:
            if label == ref: continue
            nms = names + ([nm for nm, _ in big] if do_big and ref.startswith("default") else [])
            rows = [(nm, cmp(got[(ref, nm)], got[(label, nm)])) for nm in nms if (ref, nm) in got and (label, nm) in got]
            if not rows: continue
            for nm, (kl, same, dm, gap) in rows:
                print(f"INFO FIDELITY {label} vs {ref}: {nm}: KL {kl:.2e}, top-1 {'same' if same else 'DIFFERENT'} (ref gap {gap:.3f}), max |logit diff| top-16 {dm:.3f}", flush=True)
            kls = sorted(r[1][0] for r in rows); dms = sorted(r[1][2] for r in rows)
            nsame = sum(r[1][1] for r in rows)
            line = (f"FIDELITY {label} vs {ref}: {len(rows)} prompts, top-1 same {nsame}/{len(rows)}, KL median {statistics.median(kls):.2e} "
                    f"max {kls[-1]:.2e}, max |logit diff| median {statistics.median(dms):.3f} max {dms[-1]:.3f}")
            print("RESULT " + line, flush=True); summary.append(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--nd", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--toks", required=True, help="comma-separated prompt ids (the engine-check story prompt)")
    ap.add_argument("--ngen", type=int, default=48)
    ap.add_argument("--long", default="16000,30000", help="TTFT lengths beyond 2K ('' skips)")
    ap.add_argument("--phases", default="ABC", help="A correctness, B old/new speed, C profiles, H trunk mat-vec hb vs defaults speed, M MTP draft-head pick vs defaults speed (ND 2 and 1), Q MTP layer Q4 vs Q8 speed, V prefill attention with V staged (BONSAI_PF_ATT=3) vs defaults speed (2K + --long), D prefill DeltaNet v4 (BONSAI_PF_DELTA=4) vs v2 speed (2K + --long), T Turing tensor-core prefill GEMM (BONSAI_PF_MMA) vs dp4a speed (2K + --long), W wider prefill passes 32 / 64 vs 16 on tensor cores (2K + --long)")
    ap.add_argument("--mma", action="store_true", help="phase A: add the Turing tensor-core prefill GEMM configurations (BONSAI_PF_MMA)")
    ap.add_argument("--w-variants", default="32,64", help="phase W: BONSAI_PREFILL pass widths to A/B against 16 (tensor cores)")
    ap.add_argument("--mma-variants", default="1,2", help="phase T: BONSAI_PF_MMA values to A/B against the dp4a GEMM")
    ap.add_argument("--a-only", default="", help="phase A: only configurations whose label matches this regex")
    ap.add_argument("--rounds", type=int, default=5, help="interleaved old/new rounds (phase B)")
    ap.add_argument("--prof-keys", default="new,old", help="phase C: which paths to profile (new, old)")
    ap.add_argument("--m-long", default="8000", help="phase M: prompt lengths besides 2048 (comma list, empty = 2K only)")
    ap.add_argument("--f-long", default="16000", help="phase F: long prompts probed with the batched configurations only")
    ap.add_argument("--long-rounds", type=int, default=3, help="rounds for prompts >= 24K tokens (each ~6 min per round)")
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
        cfgs.append(("trunk mat-vec hb (on defaults)", dict(NEW, BONSAI_SV_GEMV="hb"), "new"))
        cfgs.append(("MTP draft head on all columns (on defaults)", dict(NEW, BONSAI_MTP_PICK="0"), "new"))
        cfgs.append(("MTP layer Q8 (on defaults)", dict(NEW, BONSAI_MTP_Q4="0"), "new"))   # output identical, acceptance may change
        cfgs.append(("prefill attention without V staging (PF_ATT=2, on defaults)", dict(NEW, BONSAI_PF_ATT="2"), "new"))   # bit-identical by construction
        cfgs.append(("prefill DeltaNet v2 (PF_DELTA=2, on defaults)", dict(NEW, BONSAI_PF_DELTA="2"), "new"))   # bit-identical by construction
        cfgs.append(("LOSSY prefill activation scale per 32 (PF_SCALE=32, on defaults)", dict(NEW, BONSAI_PF_SCALE="32"), "new"))   # output changes on purpose
        if a.mma:   # Turing only (the engine refuses BONSAI_PF_MMA on the Pascal runtime): must be bit-identical
            cfgs.append(("prefill GEMM on tensor cores (PF_MMA=1, on defaults)", dict(NEW, BONSAI_PF_MMA="1"), "new"))
            cfgs.append(("prefill GEMM on tensor cores, 64-row CTAs (PF_MMA=2, on defaults)", dict(NEW, BONSAI_PF_MMA="2"), "new"))
            for w in (32, 64):   # wider passes: per-column GEMM / DeltaNet results unchanged; the prompt tail takes other pass widths
                cfgs.append((f"prefill passes of {w} on tensor cores (PREFILL={w}, PF_MMA=1, on defaults)", dict(NEW, BONSAI_PF_MMA="1", BONSAI_PREFILL=str(w)), "new"))
        if a.a_only:
            import re
            cfgs = [c for c in cfgs if re.search(a.a_only, c[0])]
        base = {}
        for key, env in (("old", OLD), ("new", NEW)):
            if not any(c[2] == key or (key == "new" and c[0].startswith("ALL NEW")) for c in cfgs):
                continue
            def run_base(env=env):
                e = eng(a, env); r = run_suite(e, suite, a.ngen); quit_(e); return r
            base[key] = guard(f"{key} path (baseline)", run_base)
        pending = {"old": [], "new": []}   # probes at divergence points, on the baseline engine
        rows = []
        for label, env, bk in cfgs:
            if base.get(bk) is None:
                print(f"RESULT {label}: not compared (the {bk} baseline faulted)", flush=True); continue
            if label.startswith("ALL NEW") and base.get("new") is None:
                continue

            def run_cfg(label=label, env=env, bk=bk):
                e = eng(a, env)
                R = base["new"] if label.startswith("ALL NEW") else run_suite(e, suite, a.ngen)
                exact, pts = [], []
                for nm, t in suite:
                    n, eq = sc.same(base[bk][nm][0], R[nm][0])
                    if eq: exact.append(nm)
                    else: pts.append((nm, t + base[bk][nm][0][:n], f"identical for {n}/{len(R[nm][0])}"))
                CUR["what"] = "probes at divergence points"
                cand = [sc.probe(e, t) for _, t, _ in pts]
                quit_(e)
                tot_acc = lambda RR: (sum(v[1]["drafted"] for v in RR.values()), sum(v[1]["accepted"] for v in RR.values()))
                ACC[label] = (tot_acc(R), tot_acc(base[bk]))   # draft acceptance (identical drafts -> identical counts)
                if "MTP layer Q" in label:   # drafts change on purpose: acceptance per prompt (languages, code, JSON)
                    for nm, _ in suite:
                        a1, b1 = R[nm][1], base[bk][nm][1]
                        print(f"INFO ACCEPT {label}: {nm}: {a1['accepted']}/{a1['drafted']} vs {bk} {b1['accepted']}/{b1['drafted']}", flush=True)
                return [label, bk, exact, pts, cand] + ([([], [])] if not pts else [])   # nothing to classify
            r = guard(label, run_cfg)
            if r is not None:
                rows.append(r)
                pending[bk].append(len(rows) - 1)
        tot = [0, 0, 0]
        for bk, idx in pending.items():
            idx = [i for i in idx if rows[i][3]]
            if not idx: continue

            def run_probes(bk=bk, idx=idx):
                e = eng(a, OLD if bk == "old" else NEW)
                for i in idx:
                    label, _, exact, pts, cand = rows[i]
                    ties, real = [], []
                    for (nm, t, info), c in zip(pts, cand):
                        CUR["what"] = f"baseline probe for {label}, {nm}"
                        tie = sc.tie_report(f"{label} vs {bk} path, {nm}", c, sc.probe(e, t), la=label, lb=f"{bk} path")
                        (ties if tie else real).append(f"{nm} ({info})")
                    rows[i].append((ties, real))
                quit_(e)
            guard(f"{bk} baseline probes", run_probes)
        for r in rows:
            label, bk, exact, pts, cand = r[:5]
            acc = ""
            if label in ACC:
                (da, aa), (db, ab) = ACC[label]
                acc = f"; MTP drafts accepted {aa}/{da} vs {bk} path {ab}/{db}"
            if len(r) <= 5:
                tot[0] += len(exact)
                line = f"{label} vs {bk} path: {len(exact)} of {len(suite)} exact, {len(pts)} split (not classified: baseline probes faulted){acc}"
                print("RESULT " + line, flush=True); summary.append(line)
                continue
            ties, real = r[5]
            tot[0] += len(exact); tot[1] += len(ties); tot[2] += len(real)
            line = (f"{label} vs {bk} path: {len(exact)} of {len(suite)} exact, {len(ties)} near-tie, {len(real)} genuine{acc}"
                    + (f" [near-tie: {'; '.join(ties)}]" if ties else "") + (f" [GENUINE: {'; '.join(real)}]" if real else ""))
            print("RESULT " + line, flush=True); summary.append(line)
        line = f"CORRECTNESS: {tot[0]} exact, {tot[1]} near-tie splits, {tot[2]} genuine disagreements"
        print("RESULT " + line, flush=True); summary.append(line)

    if "B" in a.phases:
        # interleaved A/B (as hetero/stage1/run_ab.sh): each round runs old then new (order alternates per round),
        # a fresh engine per configuration (two engines do not fit 6 GB at ctx 32K); the reported speed-up is the
        # median of the per-round ratios (paired), with every round's numbers printed
        print(f"== B. speed, interleaved A/B: {a.rounds} rounds (>= 24K tokens: {a.long_rounds}), paired medians", flush=True)
        lens = [2048] + [int(x) for x in a.long.split(",") if x.strip()]
        prompts = {2048: LP}
        for n in lens[1:]:
            prompts[n] = notes_prompt(a.model, n)
        ab_rounds(a, {"old": OLD, "new": NEW}, lens, prompts, P, summary)

    if "H" in a.phases:   # trunk mat-vec hb vs defaults: decode-bound, short and 2K prompts only
        print(f"== H. trunk mat-vec hb vs defaults, interleaved A/B: {a.rounds} rounds", flush=True)
        ab_rounds(a, {"old": NEW, "new": dict(NEW, BONSAI_SV_GEMV="hb")}, [2048], {2048: LP}, P, summary, label="hb vs defaults: ")

    if "M" in a.phases:   # MTP draft head on the picked column vs defaults, at 2 and 1 drafts
        nd0 = a.nd
        # 2K plus longer prompts (default 8000): the tail's draft-attention cost grows with context
        mlens = [2048] + [int(x) for x in a.m_long.split(",") if x.strip()]
        mprompts = {2048: LP}
        for n in mlens[1:]:
            mprompts[n] = notes_prompt(a.model, n)
        for nd in (2, 1):
            a.nd = nd
            print(f"== M. MTP pick vs defaults, ND {nd}, interleaved A/B: {a.rounds} rounds", flush=True)
            ab_rounds(a, {"old": dict(NEW, BONSAI_MTP_PICK="0"), "new": dict(NEW, BONSAI_MTP_PICK="1")}, mlens, mprompts, P, summary, label=f"MTP pick ND {nd}: ")
        a.nd = nd0

    if "Q" in a.phases:   # MTP layer Q4 (default) vs Q8, ND 2, 2K + M_LONG prompts
        qlens = [2048] + [int(x) for x in a.m_long.split(",") if x.strip()]
        qprompts = {2048: LP}
        for n in qlens[1:]:
            qprompts[n] = notes_prompt(a.model, n)
        print(f"== Q. MTP layer Q4 vs Q8, interleaved A/B: {a.rounds} rounds", flush=True)
        ab_rounds(a, {"old": dict(NEW, BONSAI_MTP_Q4="0"), "new": NEW}, qlens, qprompts, P, summary, label="MTP Q4: ")

    if "V" in a.phases:   # prefill attention: V rows through shared memory (k_attn_fl64v*) vs defaults; long prompts matter
        plens = [2048] + [int(x) for x in a.long.split(",") if x.strip()]
        vprompts = {2048: LP}
        for n in plens[1:]:
            vprompts[n] = notes_prompt(a.model, n)
        print(f"== V. prefill attention V staged vs defaults, interleaved A/B: {a.rounds} rounds ({a.long_rounds} for >= 24K)", flush=True)
        ab_rounds(a, {"old": dict(NEW, BONSAI_PF_ATT="2"), "new": NEW}, plens, vprompts, P, summary, label="attention V staged: ")

    if "D" in a.phases:   # prefill DeltaNet v4 (k_delta_pre4 + k_delta_pf4, default) vs v2: TTFT, decode unaffected
        dlens = [2048] + [int(x) for x in a.long.split(",") if x.strip()]
        dprompts = {2048: LP}
        for n in dlens[1:]:
            dprompts[n] = notes_prompt(a.model, n)
        print(f"== D. prefill DeltaNet v4 vs v2, interleaved A/B: {a.rounds} rounds ({a.long_rounds} for >= 24K)", flush=True)
        ab_rounds(a, {"old": dict(NEW, BONSAI_PF_DELTA="2"), "new": NEW}, dlens, dprompts, P, summary, label="prefill DeltaNet v4: ")

    if "S" in a.phases:   # LOSSY prefill activation scales per 64 (k_prep_cols3c64 + k_q2g16w4c) vs defaults: TTFT
        slens = [2048] + [int(x) for x in a.long.split(",") if x.strip()]
        sprompts = {2048: LP}
        for n in slens[1:]:
            sprompts[n] = notes_prompt(a.model, n)
        print(f"== S. prefill activation scale per 64 vs per 32, interleaved A/B: {a.rounds} rounds ({a.long_rounds} for >= 24K)", flush=True)
        ab_rounds(a, {"old": dict(NEW, BONSAI_PF_SCALE="32"), "new": NEW}, slens, sprompts, P, summary, label="prefill scale 64: ")

    if "T" in a.phases:   # Turing: Q2_0 prefill GEMM on int8 tensor cores (k_q2m16) vs dp4a (k_q2g16w4): TTFT
        tlens = [2048] + [int(x) for x in a.long.split(",") if x.strip()]
        tprompts = {2048: LP}
        for n in tlens[1:]:
            tprompts[n] = notes_prompt(a.model, n)
        for v in a.mma_variants.split(","):
            print(f"== T. prefill GEMM tensor cores (PF_MMA={v}) vs dp4a, interleaved A/B: {a.rounds} rounds ({a.long_rounds} for >= 24K)", flush=True)
            ab_rounds(a, {"old": NEW, "new": dict(NEW, BONSAI_PF_MMA=v)}, tlens, tprompts, P, summary, label=f"prefill tensor cores PF_MMA={v}: ")

    if "W" in a.phases:   # Turing: wider prefill passes (one weight read per 32 / 64 tokens) vs 16-token passes, both on tensor cores
        wlens = [2048] + [int(x) for x in a.long.split(",") if x.strip()]
        wprompts = {2048: LP}
        for n in wlens[1:]:
            wprompts[n] = notes_prompt(a.model, n)
        base16 = dict(NEW, BONSAI_PF_MMA="1")
        for w in a.w_variants.split(","):
            print(f"== W. prefill passes of {w} vs 16 (tensor cores), interleaved A/B: {a.rounds} rounds ({a.long_rounds} for >= 24K)", flush=True)
            ab_rounds(a, {"old": base16, "new": dict(base16, BONSAI_PREFILL=w)}, wlens, wprompts, P, summary, label=f"prefill passes of {w}: ")

    if "F" in a.phases:
        fidelity(a, suite, LP, summary)

    if "C" in a.phases:
        print("== C. per-kernel GPU profiles (PROF: 3 runs, medians; [prof] lines)", flush=True)
        for key, env in [kv for kv in (("new", NEW), ("old", OLD)) if kv[0] in a.prof_keys.split(",")]:
            def run_prof(key=key, env=env):
                e = eng(a, dict(env, BONSAI_SV_PROFILE="1"))
                for n, t in ((2048, LP), (8000, notes_prompt(a.model, 8000))):
                    print(f"-- profile {key}, after a {len(t)}-token prompt", flush=True)
                    CUR["what"] = f"profile after {len(t)} tokens"
                    e.tx("RESET"); e.rd(); e.seq(t); e.gen("G", 8)
                    e.tx("PROF"); r = e.rd()
                    if not r.startswith("OK"): print("WARN prof:", r, flush=True)
                quit_(e)
            guard(f"profile {key}", run_prof)

    print("== SUMMARY", flush=True)
    for s in summary + FAULTS: print("  " + s, flush=True)
    if FAULTS:
        print(f"TUNE CHECK: {len(FAULTS)} engine fault(s)", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"tune_check done in {time.time() - t0:.0f} s", flush=True)
