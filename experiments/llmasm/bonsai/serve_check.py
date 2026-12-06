#!/usr/bin/env python3
"""Engine-level checks of bonsai_serve (no HTTP): greedy vs host-sampled-greedy paths, prompt reuse from the
live cache and from checkpoints vs cold runs, and timings. Prints one PASS/FAIL line per check.

    python3 serve_check.py --model 9B-Q2_0.gguf --mtp 9B-PQ2_0-MTP.gguf --toks 1,2,3,... [--ref-ids a,b,c]
--ref-ids: greedy ids from bonsai_pascal (the proven engine) for the same prompt, compared with the serve path.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


class Eng:
    def __init__(self, a):
        env = dict(os.environ)
        if a.mtp:
            env["BONSAI_MTP"], env["BONSAI_ND"] = a.mtp, str(a.nd)
        self.p = subprocess.Popen([os.environ.get("BONSAI_SERVE_EXE") or os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin"), str(a.ctx)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, bufsize=0)
        t0 = time.time()
        while True:
            ln = self.rd()
            if ln.startswith("READY"):
                print(f"engine ready in {time.time() - t0:.1f} s: {ln}", flush=True)
                f = ln.split()
                self.ctx_max = int(f[2]) - int(f[3]) - 2   # the largest prompt bonsai_serve accepts (n + T + 2 <= ctx)
                break

    def rd(self):
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise SystemExit(f"FAIL engine exited (code {self.p.poll()})")
            ln = ln.decode().rstrip("\n")
            if ln.startswith("["):
                print("  engine:", ln, flush=True)
                if "FAIL" in ln:
                    raise SystemExit("FAIL engine error")
                continue
            return ln

    def tx(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def seq(self, toks, ck=()):
        self.tx(f"SEQ {len(toks)} {','.join(map(str, ck)) or '-'} {','.join(map(str, toks))}")
        r = self.rd().split()
        assert r[0] == "OK", r
        return int(r[1]), r[2]

    def gen(self, mode, n, stops=()):
        self.tx(f"GEN {mode} {n} {','.join(map(str, stops)) or '-'}")
        ids = []
        while True:
            ln = self.rd()
            if ln.startswith("T"):
                ids += [int(x) for x in ln.split()[1:]]
            elif ln.startswith("S"):   # greedy host picks: column 0's best; continue while it equals the next draft
                drafts = [int(x) for x in ln.split()[2:]]
                cands = []
                while True:
                    k = self.rd()
                    if k == "E":
                        break
                    cands.append([(int(a), float(b)) for a, b in (p.split(":") for p in k.split()[2:])])
                if not ids and not hasattr(self, "_got_first"):
                    self.first_cands = dict(cands[0])   # top-64 logits after the prompt (probe)
                    self._got_first = True
                picks = []
                for c in range(len(cands)):
                    t = cands[c][0][0]
                    picks.append(t)
                    if c + 1 >= len(cands) or t != drafts[c]:
                        break
                self.tx("P %d %s" % (len(picks), " ".join(map(str, picks))))
            elif ln.startswith("DONE"):
                f = ln.split()
                return ids, {"n": int(f[1]), "reason": f[2], "prompt_new": int(f[3]), "prompt_ms": float(f[4]), "decode_ms": float(f[5]),
                             "passes": int(f[6]), "drafted": int(f[7]), "accepted": int(f[8]), "cached": int(f[9])}
            else:
                raise SystemExit(f"FAIL unexpected line {ln[:80]}")


def probe(e, toks):
    """cold run of toks, one host-sampled pass: the top-64 logits of the next token"""
    e.tx("RESET"); e.rd()
    e.seq(toks)
    e.__dict__.pop("_got_first", None)
    e.gen("S", 1)
    return e.first_cands


def tie_report(name, ca, cb, la="batched prefill", lb="4-column passes"):
    """compare two paths' next-token logits at a divergence: picks, top-2 gaps, largest logit difference"""
    def top2(c):
        t = sorted(c.items(), key=lambda kv: -kv[1])
        return t[0], t[1]
    (a1, a2), (b1, b2) = top2(ca), top2(cb)
    common = [i for i in sorted(ca, key=lambda i: -ca[i])[:16] if i in cb]
    dmax = max(abs(ca[i] - cb[i]) for i in common) if common else float("nan")
    tie = (abs(a1[1] - a2[1]) < 0.1 and abs(b1[1] - b2[1]) < 0.1 and dmax < 0.1 and a1[0] in (b1[0], b2[0]) and b1[0] in (a1[0], a2[0]))
    print(f"INFO {name}: {la} picks {a1[0]} (gap {a1[1] - a2[1]:.3f} to {a2[0]}), {lb} picks {b1[0]} "
          f"(gap {b1[1] - b2[1]:.3f} to {b2[0]}); largest logit difference over {len(common)} shared top-16 candidates {dmax:.3f}", flush=True)
    return tie


def style_prompts(model):
    """short chats in different styles, rendered with the built-in template (no thinking). French and Chinese are
    MONITORED only (user 2026-12-06): reported every run to watch the divergence, never a pass condition"""
    sys.path.insert(0, HERE)
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(model))
    texts = {
        "code": "Review this function and fix the bug, then explain the fix.\n\n```python\ndef merge_intervals(xs):\n"
                "    xs.sort()\n    out = [xs[0]]\n    for a, b in xs[1:]:\n        if a < out[-1][1]:\n            out[-1][1] = b\n"
                "        else:\n            out.append([a, b])\n    return out\n```\n",
        "French": "Écris un court paragraphe sur l'histoire du canal du Midi, puis donne trois conseils pour le visiter à vélo.",
        "Chinese": "请用三段话介绍长城的历史，并说明为什么它被列为世界文化遗产。",
        "tool JSON": "You are a coding agent. Reply with one JSON object {\"action\": ..., \"path\": ..., \"content\": ...}. "
                     "Task: create stats.py with mean(xs) and median(xs) and a test file.",
        "prose": "Summarise the plot of a heist story set in a lighthouse in four sentences.",
    }
    return [(k, tok.encode(serve.render_fallback([{"role": "user", "content": v}], enable_thinking=False))) for k, v in texts.items()]


MONITOR = ("French", "Chinese")   # compared and reported separately; a real difference here does not fail the run


def long_prompts(model):
    """longer, varied prompts for the batched-prefill comparison: ~4K mixed code / French / Chinese, ~8K notes"""
    sys.path.insert(0, HERE)
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(model))
    mixed = []
    for i in range(40):
        mixed.append(f"def f{i}(x):\n    return [v * {i} for v in x if v % {i % 7 + 2}]\n")
        mixed.append(f"Note {i}: le train numéro {i} part à {8 + i % 12}h{i % 6}0 de la gare de Lyon.\n")
        mixed.append(f"第{i}条：今天的温度是{10 + i % 15}度，适合出门散步。\n")
    notes = [f"Entry {i}: the shipment of {(i * 37) % 500} crates arrived at dock {i % 9} on day {i % 28 + 1}; "
             f"inspector {['Ada', 'Ben', 'Chen', 'Dara'][i % 4]} signed it off." for i in range(400)]
    out = []
    for name, text, q, lim in (("4K mixed code/French/Chinese", "".join(mixed), "Summarise what the code and the notes above contain.", 4000),
                               ("8K notes", "\n".join(notes), "Which dock received the most shipments? Explain briefly.", 8000)):
        t = tok.encode(serve.render_fallback([{"role": "user", "content": text + "\n\n" + q}], enable_thinking=False))
        out.append((name + f" ({min(len(t), lim)} tok)", t[:lim]))
    return out


def same(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return n, (n == len(a) == len(b))


def align(a, e_new, P, g, check, offsets=(100, 203, 268, 270, 301, 333)):
    """reuse a prefix of k tokens (checkpoint or live cache) then process the rest in batched passes, vs cold"""
    e = e_new()
    L = ((P + g) * 4)[:366]
    res = [0, 0, 0]
    real = []
    for k in offsets:
        e.tx("RESET"); e.rd()
        e.seq(L)
        cold, _ = e.gen("G", 48)
        e.tx("RESET"); e.rd()
        e.seq(L[:k] + [L[k] ^ 1], ck=[k])   # a different token at k: the next request can reuse exactly k
        e.gen("G", 1)
        r, how = e.seq(L)
        warm, _ = e.gen("G", 48)
        n, eq = same(cold, warm)
        tag = f"reuse {r} ({how}) of {len(L)}"
        if eq:
            res[0] += 1
            print(f"INFO reuse offset {k}: {tag}, ids identical {n}/{len(cold)}", flush=True)
            continue
        pre = L + cold[:n]
        c_cold = probe(e, pre)
        e.tx("RESET"); e.rd()
        e.seq(L[:k] + [L[k] ^ 1], ck=[k]); e.gen("G", 1)
        e.seq(pre)
        e.__dict__.pop("_got_first", None)
        e.gen("S", 1)
        c_warm = e.first_cands
        tie = tie_report(f"reuse offset {k} ({tag}), identical for {n}/{len(cold)}", c_warm, c_cold, la="reused", lb="cold")
        res[1 if tie else 2] += 1
        if not tie:
            real.append(f"offset {k} ({tag}, identical for {n}/{len(cold)})")
    print(f"INFO REUSE ALIGNMENT SUMMARY: {res[0]} exact, {res[1]} near-tie splits, {res[2]} genuine disagreements over {len(offsets)} offsets", flush=True)
    check(f"prompt reuse at unaligned offsets = cold (or a near-tie), {len(offsets)} offsets", not real, "; ".join(real))
    e.tx("QUIT"); e.p.wait(timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--nd", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--toks", required=True)
    ap.add_argument("--extra", default="13048,3405,30,198")   # a few tokens appended in the reuse checks
    ap.add_argument("--ref-ids", default="")
    ap.add_argument("--ngen", type=int, default=64)
    ap.add_argument("--long", type=int, default=2048)   # prompt tokens of the batched-prefill A/B
    ap.add_argument("--only-align", action="store_true")   # quick run: section H only (~2-3 min of GPU)
    ap.add_argument("--splits-out", default="")   # JSON of every non-exact split, for the fp32 arbiter (split_arbiter.py)
    a = ap.parse_args()
    P = [int(x) for x in a.toks.split(",") if x]
    div_a = None
    Q = [int(x) for x in a.extra.split(",") if x]
    e = Eng(a)
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)

    if a.only_align:
        e.seq(P)
        g, _ = e.gen("G", a.ngen)
        e.tx("QUIT"); e.p.wait(timeout=60)
        align(a, e_new=lambda: Eng(a), P=P, g=g, check=check)
        print("ENGINE CHECKS (reuse alignment only):", "ALL PASS" if ok else "SOME FAILED", flush=True)
        sys.exit(0 if ok else 1)
    # A: greedy (GPU argmax + MTP drafts)
    r, how = e.seq(P)
    g, tg = e.gen("G", a.ngen)
    print(f"greedy: {len(P)} prompt tokens in {tg['prompt_ms']:.0f} ms ({len(P) / tg['prompt_ms'] * 1e3:.0f} tok/s incl. first pass), "
          f"{tg['n']} tokens in {tg['decode_ms']:.0f} ms after the first = {(tg['n'] - 1) / tg['decode_ms'] * 1e3:.1f} tok/s, "
          f"{tg['passes']} passes, drafts accepted {tg['accepted']}/{tg['drafted']}", flush=True)
    print("greedy ids:", ",".join(map(str, g)), flush=True)
    if a.ref_ids:
        ref = [int(x) for x in a.ref_ids.split(",") if x]
        n, _ = same(g, ref[:len(g)])
        if n == min(len(g), len(ref)):
            check("serve greedy ids = bonsai_pascal ids", True, f"{n} of {n} identical")
        else:   # decided after the near-tie probe below (user decision 2026-12-06: batched prefill on, near-ties accepted)
            div_a = (P + g[:n], f"first {n} of {min(len(g), len(ref))} identical")
    # repeat: reuse of all but the last prompt token (checkpoint at n-1); same ids, faster prompt
    r2, how2 = e.seq(P)
    g2, tg2 = e.gen("G", a.ngen)
    check("repeat request reuses the prompt", r2 == len(P) - 1 and how2 == "checkpoint", f"reused {r2} ({how2})")
    check("repeat request: same ids", g2 == g, f"first diff at {same(g, g2)[0]}")
    # B: host-sampled path with greedy picks must give the same ids
    e.tx("RESET"); e.rd()
    e.seq(P)
    s, ts = e.gen("S", a.ngen)
    n, eq = same(g, s)
    check("host-picked greedy (top-k candidates path) = GPU greedy", eq, f"identical for {n}/{len(g)}")
    print(f"host-picked: {(ts['n'] - 1) / ts['decode_ms'] * 1e3:.1f} tok/s, drafts accepted {ts['accepted']}/{ts['drafted']}", flush=True)
    # C: prompt + 40 generated + Q: reuse from a checkpoint (n-1 of P) vs cold
    C = P + g[:40] + Q
    rc, howc = e.seq(C)
    gc, tc = e.gen("G", 32)
    e.tx("RESET"); e.rd()
    rd_, howd = e.seq(C)
    gd, td = e.gen("G", 32)
    check("checkpoint reuse", howc == "checkpoint" and rc == len(P) - 1 and rd_ == 0, f"reused {rc} ({howc}); cold {rd_} ({howd})")
    n, eq = same(gc, gd)
    check("checkpoint-reuse ids = cold ids", eq, f"identical for {n}/{len(gd)}")
    print(f"prompt {len(C)} tokens: cold {td['prompt_ms']:.0f} ms vs reused {tc['prompt_ms']:.0f} ms", flush=True)
    # E: continue the live cache (multi-turn): C + gd + Q
    Cn = C + gd + Q
    re_, howe = e.seq(Cn, ck=[len(C) + len(gd)])
    ge, te = e.gen("G", 24)
    e.tx("RESET"); e.rd()
    e.seq(Cn)
    gf, tf = e.gen("G", 24)
    check("live-cache reuse", howe == "live", f"reused {re_} of {len(Cn)} ({howe})")
    n, eq = same(ge, gf)
    check("live-reuse ids = cold ids", eq, f"identical for {n}/{len(gf)}")
    print(f"prompt {len(Cn)} tokens: cold {tf['prompt_ms']:.0f} ms vs live reuse {te['prompt_ms']:.0f} ms", flush=True)
    # F: the server defaults (batched prefill, fp16 KV) vs 4-column prompt passes and vs fp32 KV, over a suite of
    # prompts: a ~2K-token prompt, prose / code / French / Chinese / tool-call JSON chats, and prompt lengths around
    # the 16-token prefill pass (the prefill -> 4-column -> decode hand-over). Ids must match exactly, or split only
    # at a near-tie (user decision 2026-12-06); exact matches and near-tie splits are counted separately.
    LP = ((P + g) * (a.long // max(1, len(P) + len(g)) + 1))[:a.long]
    suite = [("2K prompt", LP)] + [(nm, t) for nm, t in style_prompts(a.model)] + [(f"length {k}", P[:k]) for k in (15, 16, 17, 18, 32, 33, 49)] + \
            long_prompts(a.model)
    e.tx("QUIT"); e.p.wait(timeout=60)

    def alt(env):
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            return Eng(a)
        finally:
            for k, v in old.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v

    def run_suite(eng):
        res = {}
        for nm, t in suite:
            eng.tx("RESET"); eng.rd()
            eng.seq(t)
            res[nm] = eng.gen("G", 32)
        return res

    e = Eng(a)
    D = run_suite(e)
    e.tx("QUIT"); e.p.wait(timeout=60)
    alts = [("4-column passes", {"BONSAI_PREFILL": "0"}), ("fp32 KV", {"BONSAI_KV": "32"})]
    if div_a:   # bonsai_pascal: token-by-token prompt, fp32 KV; the closest server settings stand in for it
        alts.append(("4-col + fp32 KV (bonsai_pascal stand-in)", {"BONSAI_PREFILL": "0", "BONSAI_KV": "32"}))
    splits, times = [], {}
    for label, env in alts:
        ea = alt(env)
        R = run_suite(ea) if not label.startswith("4-col + fp32") else {}
        times[label] = R["2K prompt"][1]["prompt_ms"] if R else None
        pts = [("end of the 2K prompt", LP, None)] if R else [("vs bonsai_pascal", div_a[0], div_a[1])]
        exact = []
        for nm, t in suite:
            if not R:
                break
            n, eq = same(D[nm][0], R[nm][0])
            if eq:
                exact.append(nm)
            else:
                pts.append((nm, t + D[nm][0][:n], f"identical for {n}/{len(R[nm][0])} after {len(t)} prompt tokens"))
        cb = [probe(ea, t) for _, t, _ in pts]
        ea.tx("QUIT"); ea.p.wait(timeout=60)
        splits.append((label, exact, pts, cb))
    e = Eng(a)
    tot = [0, 0, 0]   # exact, near-tie, real over every comparison (reported separately, never as one pass rate)
    mon = [0, 0, 0]   # the same for the monitored prompts (French, Chinese): information only
    dump = []
    for label, exact, pts, cb in splits:
        ties, real, mties, mreal = [], [], [], []
        mexact = [nm for nm in exact if nm in MONITOR]
        exact = [nm for nm in exact if nm not in MONITOR]
        for (nm, t, info), c_alt in zip(pts, cb):
            c_def = probe(e, t)
            tie = tie_report(f"defaults vs {label}, {nm}", c_def, c_alt, la="server defaults", lb=label)
            if info is not None:
                if nm in MONITOR:
                    (mties if tie else mreal).append(f"{nm} ({info})")
                else:
                    (ties if tie else real).append(f"{nm} ({info})")
                dump.append({"comparison": label, "name": nm, "info": info, "verdict": "near-tie" if tie else "real", "prefix": t,
                             "cands_default": {str(k): v for k, v in c_def.items()}, "cands_alt": {str(k): v for k, v in c_alt.items()}})
        tot[0] += len(exact); tot[1] += len(ties); tot[2] += len(real)
        mon[0] += len(mexact); mon[1] += len(mties); mon[2] += len(mreal)
        if label.startswith("4-col + fp32"):
            check("serve greedy ids = bonsai_pascal ids (or a near-tie)", not real, div_a[1] + ("; split at a near-tie" if ties else "; NOT a near-tie"))
            continue
        ng = len(suite) - len([1 for nm, _ in suite if nm in MONITOR])
        print(f"INFO defaults vs {label}: {len(exact)} of {ng} prompts token-identical, {len(ties)} split at a near-tie"
              + (": " + "; ".join(ties) if ties else "") + f", {len(real)} real differences", flush=True)
        print(f"INFO MONITOR defaults vs {label} (French, Chinese; not a pass condition): {len(mexact)} token-identical, "
              f"{len(mties)} near-tie" + (": " + "; ".join(mties) if mties else "") + f", {len(mreal)} real"
              + (": " + "; ".join(mreal) if mreal else ""), flush=True)
        check(f"defaults vs {label}: no real differences over {ng} prompts", not real, "; ".join(real))
    if div_a is None and a.ref_ids:
        tot[0] += 1   # serve greedy = bonsai_pascal exactly (check A)
    print(f"INFO CORRECTNESS SUMMARY: {tot[0]} exact matches, {tot[1]} near-tie splits, {tot[2]} genuine disagreements "
          f"(server defaults vs 4-column passes, vs fp32 KV, vs bonsai_pascal)", flush=True)
    print(f"INFO MONITOR SUMMARY (French, Chinese; not a pass condition): {mon[0]} exact matches, {mon[1]} near-tie splits, "
          f"{mon[2]} genuine disagreements", flush=True)
    if a.splits_out:
        import json
        json.dump(dump, open(a.splits_out, "w"))
    e.tx("QUIT"); e.p.wait(timeout=60)
    print(f"prompt {len(LP)} tokens cold: defaults (batched prefill, fp16 KV) {D['2K prompt'][1]['prompt_ms']:.0f} ms ("
          f"{len(LP) / D['2K prompt'][1]['prompt_ms'] * 1e3:.0f} tok/s); "
          + "; ".join(f"{k} {v:.0f} ms ({len(LP) / v * 1e3:.0f} tok/s)" for k, v in times.items() if v), flush=True)
    # H: prompt reuse from offsets that are not multiples of the 16-token prefill pass (a reused prefix shifts the
    # pass boundaries of the rest of the prompt). Greedy ids after reuse vs a cold run; a mismatch is classified
    # with the same near-tie rule as F (probe both paths at the first differing token).
    align(a, e_new=lambda: Eng(a), P=P, g=g, check=check)
    # G: context limit (small-context engine): the largest prompt is accepted and generation stops cleanly at the
    # end of the context, one token more is refused
    a.ctx = 1024
    e = Eng(a)
    lim = e.ctx_max
    e.tx(f"SEQ {lim + 1} - {','.join(map(str, (P * (lim // len(P) + 2))[:lim + 1]))}")
    r = e.rd()
    check("context limit: one token over the maximum prompt is refused", r.startswith("ERR"), r)
    e.seq((P * (lim // len(P) + 2))[:lim])
    gl, tl = e.gen("G", 1000)
    check("context limit: generation from the longest prompt stops at the context end", tl["reason"] == "length" and tl["cached"] <= 1024,
          f"{tl['n']} tokens, reason {tl['reason']}, cache {tl['cached']} of 1024")
    e.seq((P * 40)[:600])
    gm, tm = e.gen("G", 1000)
    check("context limit: generation stops at the context end, then the engine still works", tm["reason"] == "length" and tm["cached"] <= 1024,
          f"{tm['n']} tokens, cache {tm['cached']} of 1024")
    e.tx("RESET"); e.rd()
    e.seq(P)
    gp, _ = e.gen("G", 16)
    check("context limit: a normal request afterwards gives the usual ids", gp == g[:16], f"first diff at {same(g[:16], gp)[0]}")
    e.tx("QUIT"); e.p.wait(timeout=60)
    print("ENGINE CHECKS:", "ALL PASS" if ok else "SOME FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
