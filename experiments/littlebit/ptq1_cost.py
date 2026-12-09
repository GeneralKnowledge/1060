#!/usr/bin/env python3
"""ptq1_cost.py - where the 9B PTQ1_0 decode gap comes from, end to end in bonsai_serve (no MTP, one agent).

Engine configurations (each one engine start, BONSAI_SV_PROFILE=1):
  q2       Q2_0 file, default kernels (k_q2c1_*)
  dyn      PTQ1_0 repack, default kernels (BONSAI_PTQ1_DYN=1, R=8: k_ptq1d_r8)
  dyn_r4   PTQ1_0, BONSAI_PTQ1_DYN=1 BONSAI_PTQ1_R=4 (k_ptq1d_r4)
  old_r4   PTQ1_0, BONSAI_PTQ1_DYN=0 BONSAI_PTQ1_R=4 (k_ptq1_r4, the kernel bonsai_pascal used in the family A/B)
  vec      PTQ1_0, BONSAI_PTQ1_VEC=1 (k_ptq1v_*)
Per configuration: ROUNDS x 3 prompts (rounds alternate the configuration order), GEN G NGEN tokens (GPU argmax) -> decode tok/s (median), then PROF after a
prompt (per-kernel GPU time of one decode pass, median of 3). Every PTQ1_0 configuration must give the q2 ids
exactly in GEN G only if the kernels sum in the same order; they do not (different kernels), so ids are compared
and any split is classified separately (section "split"), never folded into the speed numbers.

Split classification (q2 and dyn only): GEN S (host greedy, top-64 logits per pass) on the same prompts, so each
position has its top-1/top-2 gap in BOTH engines: exact / near-tie (gap < 0.1 nats in either engine at the first
difference) / genuine. JSON lines go to --json.

    ptq1_cost.py --q2 9B-Q2_0.gguf --ptq1 9B-PTQ1_0-repack.gguf --cubin bonsai_kernels.cubin [--configs ...]
"""
import argparse, json, os, re, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..", "llmasm", "bonsai")
sys.path.insert(0, ENG)
import serve  # noqa: E402
import serve27_check as sc  # noqa: E402

PROMPTS = ["The capital of France is", "def fibonacci(n):",
           "Q: A shop sells pens at 3 for 2 pounds. How much do 12 pens cost? A:"]
MTP9 = os.environ.get("MTP9", os.path.expanduser("~/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf"))
CONFIGS = {
    "q2": ("q2", {}),
    "dyn": ("ptq1", {"BONSAI_PTQ1_DYN": "1", "BONSAI_PTQ1_R": "8"}),
    "dyn_r4": ("ptq1", {"BONSAI_PTQ1_DYN": "1", "BONSAI_PTQ1_R": "4"}),
    "old_r4": ("ptq1", {"BONSAI_PTQ1_DYN": "0", "BONSAI_PTQ1_R": "4"}),
    "vec": ("ptq1", {"BONSAI_PTQ1_VEC": "1"}),
    # 2026-12-08 decode work (bit-identical, opt-in): telescoping decode, one row per warp below n rows
    "tel": ("ptq1", {"BONSAI_PTQ1_DEC": "t"}),
    "s2k": ("ptq1", {"BONSAI_PTQ1_SMALL": "2048"}),
    "tel_s2k": ("ptq1", {"BONSAI_PTQ1_DEC": "t", "BONSAI_PTQ1_SMALL": "2048"}),
    "tel_s8k": ("ptq1", {"BONSAI_PTQ1_DEC": "t", "BONSAI_PTQ1_SMALL": "8192"}),
    # default kernels from the cubin given by --cubin-old (e.g. before a kernel change): must give dyn's ids
    "dyn_old": ("ptq1", {}),
    # LOSSY prefill: per-64 activation scales + k_ptq1g16w4c (what Q2_0 9B uses by default since 2026-12-07)
    "c64": ("ptq1", {"BONSAI_PF_SCALE": "64"}),
    # half-block prefill GEMMs (float order differs from k_ptq1g16w4: near-ties possible in the ids)
    "h1": ("ptq1", {"BONSAI_PF_PTQ1G": "k_ptq1h16r1w4"}),
    "h2": ("ptq1", {"BONSAI_PF_PTQ1G": "k_ptq1h16r2w4"}),
    "h2c64": ("ptq1", {"BONSAI_PF_SCALE": "64", "BONSAI_PF_PTQ1G": "k_ptq1h16r2w4c"}),
    # MTP (2026-12-08, user order step 5): the 9B's Q8_0 MTP layer (MTP9 = its gguf) on each format; ring 1 = the
    # one-slot DeltaNet state with deferred rollback (PTQ1_0 default, one draft), ring 5 = the slot ring (Q2_0 default)
    # (BONSAI_ND only counts with BONSAI_ND_ADAPT=0; adaptive = 1 or 2 drafts per pass, the Q2_0 server default)
    "q2_mtp1": ("q2", {"BONSAI_MTP": MTP9, "BONSAI_ND": "1", "BONSAI_ND_ADAPT": "0"}),
    "q2_mtpa": ("q2", {"BONSAI_MTP": MTP9}),
    "mtp1": ("ptq1", {"BONSAI_MTP": MTP9, "BONSAI_ND": "1", "BONSAI_SV_RING": "1"}),
    "mtpa": ("ptq1", {"BONSAI_MTP": MTP9}),   # the 9B PTQ1_0 default with MTP since 2026-12-08: slot ring, adaptive, c2 verify
    "mtpa_c34": ("ptq1", {"BONSAI_MTP": MTP9, "BONSAI_PTQ1_C34": "1"}),   # + 3-column passes on k_ptq1c3
    "mtpa_c3s": ("ptq1", {"BONSAI_MTP": MTP9, "BONSAI_PTQ1_C34": "2"}),   # k_ptq1c3 for set only, g8w4 for add and the head
    "dyn_c34": ("ptq1", {"BONSAI_PTQ1_C34": "1"}),
    "mtpa_rs": ("ptq1", {"BONSAI_MTP": MTP9, "BONSAI_PTQ1_RS": "1"}),   # 3-column pass on the lab's k_ptq1ra3
    "mtp1_r5": ("ptq1", {"BONSAI_MTP": MTP9, "BONSAI_ND": "1", "BONSAI_ND_ADAPT": "0", "BONSAI_SV_RING": "5"}),
    "mtpa_r5": ("ptq1", {"BONSAI_MTP": MTP9, "BONSAI_SV_RING": "5"}),
    # 2-column verify kernel: k_ptq1c2_* (BONSAI_PTQ1_VEC2=0, decode-style staging) instead of k_ptq1vc2_*; slot ring without MTP
    "mtp1_c2": ("ptq1", {"BONSAI_MTP": MTP9, "BONSAI_ND": "1", "BONSAI_PTQ1_VEC2": "0", "BONSAI_SV_RING": "1"}),
    "mtp1_vc2": ("ptq1", {"BONSAI_MTP": MTP9, "BONSAI_ND": "1", "BONSAI_PTQ1_VEC2": "1", "BONSAI_SV_RING": "1"}),
    "mtpa_r5_c2": ("ptq1", {"BONSAI_MTP": MTP9, "BONSAI_SV_RING": "5", "BONSAI_PTQ1_VEC2": "0"}),
    "dyn_r5": ("ptq1", {"BONSAI_SV_RING": "5"}),
}
LOSSY = {"c64", "h1", "h2", "h2c64", "mtpa_r5", "mtpa_r5_c2", "mtp1_r5", "dyn_r5", "mtpa", "mtpa_c34", "mtpa_c3s", "mtpa_rs"}   # ring 5: 4-column prompt passes (T<=8 GEMM)   # not expected to give dyn's ids bit for bit
PROF_RE = re.compile(r"\[prof\]\s+(\S+)\s+x\s*(\d+)\s+(\d+) us\s+([\d.]+)%\s+([\d.]+) us/launch")
SEG_RE = re.compile(r"\[prof\] (.+?): (\d+) launches, (\d+) us on the GPU")


def start(exe, model, cubin, ctx, env, log):
    old = dict(os.environ)
    for k in ("BONSAI_MTP", "BONSAI_AGENTS"):
        os.environ.pop(k, None)
    os.environ.update(env)
    os.environ["BONSAI_SV_PROFILE"] = "1"
    try:
        return sc.Engine(exe, model, cubin, ctx, log)
    finally:
        os.environ.clear(); os.environ.update(old)


def prof(E):
    """PROF lines are '[' lines that Engine.line() skips after READY: read the raw pipe instead"""
    E.send("PROF")
    segs, cur = [], None
    while True:
        ln = E.p.stdout.readline()
        if not ln:
            raise SystemExit("engine exited during PROF")
        ln = ln.rstrip("\n"); E.log.write(ln + "\n")
        if ln.startswith("OK prof"):
            return segs
        if ln.startswith("ERR"):
            raise SystemExit(ln)
        m = SEG_RE.match(ln)
        if m:
            cur = dict(seg=m[1], launches=int(m[2]), us=int(m[3]), k={}); segs.append(cur); continue
        m = PROF_RE.match(ln)
        if m and cur:
            cur["k"][m[1]] = dict(n=int(m[2]), us=int(m[3]), pct=float(m[4]), per=float(m[5]))


def group(k):
    if k.startswith(("k_ptq1", "k_q2c", "k_q2_", "k_q2g")):
        return "weights"
    if k.startswith("k_prep"):
        return "prep"
    if k.startswith(("k_cdelta", "k_delta", "k_conv")):
        return "deltanet"
    if k.startswith(("k_qk_rope", "k_attn")):
        return "attention"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q2", required=True); ap.add_argument("--ptq1", required=True); ap.add_argument("--cubin", required=True)
    ap.add_argument("--exe", default=os.path.join(ENG, "bonsai_serve"))
    ap.add_argument("--configs", default="q2,dyn,dyn_r4,old_r4,vec")
    ap.add_argument("--ngen", type=int, default=128); ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--ctx", default="4096"); ap.add_argument("--out", default=".")
    ap.add_argument("--json")
    ap.add_argument("--cubin-old", help="cubin for the dyn_old configuration")
    ap.add_argument("--long", type=int, default=0, help="add a prompt of this many tokens (repository text): prefill time")
    ap.add_argument("--fake-tokens", action="store_true", help="test only: prompts as byte ids (models without a tokenizer)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.fake_tokens:
        ptoks = [list(p.encode()) for p in PROMPTS]
    else:
        tok = serve.Tokenizer(serve.gguf_meta(a.q2))
        ptoks = [tok.encode(p) for p in PROMPTS]
        if a.long:
            ptoks.append(tok.encode(sc.filler(tok, a.long))[:a.long])
    jf = open(a.json, "a") if a.json else None
    res, split = {}, {}

    def emit(d):
        print("JSON " + json.dumps(d), flush=True)
        if jf:
            jf.write(json.dumps(d) + "\n"); jf.flush()

    cfgs = a.configs.split(",")
    tps, ids, meta = {c: [] for c in cfgs}, {c: {} for c in cfgs}, {}
    pms = {c: [] for c in cfgs}   # prompt (prefill) ms per GEN
    pmp = {c: {} for c in cfgs}   # ... per prompt
    acc = {}   # MTP configs: [drafted, accepted] over all generations
    # rounds alternate the configuration order (forward, reversed, ...) so clock / temperature drift over the run
    # does not favour whichever configuration runs first; one engine start per (round, configuration); the
    # profile and the split classification run in round 0 only
    for r in range(a.rounds):
        order = cfgs if r % 2 == 0 else cfgs[::-1]
        print(f"round {r}: " + " ".join(order), flush=True)
        for cfg in order:
            which, env = CONFIGS[cfg]
            model = a.q2 if which == "q2" else a.ptq1
            E = start(a.exe, model, a.cubin_old if cfg == "dyn_old" else a.cubin, a.ctx, env, os.path.join(a.out, f"cost_{cfg}_r{r}.log"))
            for i, t in enumerate(ptoks):
                E.send("RESET"); E.line()
                E.seq(t)
                out, _, d = E.gen("G", a.ngen)
                tps[cfg].append(d["n"] / (d["decode_ms"] / 1e3) if d["decode_ms"] > 0 else 0)
                pms[cfg].append(d["prompt_ms"])
                if d.get("drafted"):
                    acc.setdefault(cfg, [0, 0]); acc[cfg][0] += d["drafted"]; acc[cfg][1] += d["accepted"]
                pmp[cfg].setdefault(i, []).append(d["prompt_ms"])
                ids[cfg].setdefault(i, out)
                if ids[cfg][i] != out:
                    print(f"  NOTE {cfg} round {r} prompt {i}: ids differ from round 0 (non-deterministic?)", flush=True)
            if r == 0:
                E.send("RESET"); E.line()
                E.seq(ptoks[2])
                E.gen("G", 8)
                meta[cfg] = dict(segs=prof(E), model=model, env=env, load_s=E.load_s)
                if cfg in ("q2", "dyn"):
                    for i, t in enumerate(ptoks):
                        E.send("RESET"); E.line()
                        E.seq(t)
                        out, gaps, _ = E.gen("S", a.ngen)
                        split.setdefault(cfg, {})[i] = (out, gaps)
            E.quit()
    for cfg in cfgs:
        segs, model, env = meta[cfg]["segs"], meta[cfg]["model"], meta[cfg]["env"]
        dsegs = [s for s in segs if s["seg"].startswith("decode") and "tail" not in s["seg"]]   # trunk + greedy head
        dec = None
        if dsegs:
            dec = dict(us=sum(s["us"] for s in dsegs), k={})
            for s in dsegs:
                for k, v in s["k"].items():
                    if k in dec["k"]:
                        w = dec["k"][k]; w["n"] += v["n"]; w["us"] += v["us"]; w["per"] = w["us"] / w["n"]
                    else:
                        dec["k"][k] = dict(v)
            for v in dec["k"].values():
                v["pct"] = 100.0 * v["us"] / dec["us"]
        groups = {}
        if dec:
            for k, v in dec["k"].items():
                groups[group(k)] = groups.get(group(k), 0) + v["us"]
        per_round = [round(statistics.median(tps[cfg][j:j + len(ptoks)]), 2) for j in range(0, len(tps[cfg]), len(ptoks))]
        res[cfg] = dict(cfg=cfg, model=os.path.basename(model), env=env, load_s=round(meta[cfg]["load_s"], 1),
                        tok_s=round(statistics.median(tps[cfg]), 2), tok_s_rounds=per_round, tok_s_all=[round(x, 2) for x in tps[cfg]],
                        prompt_ms=round(statistics.median(pms[cfg]), 1),
                        prompt_ms_by_prompt={i: [round(statistics.median(v), 1), len(ptoks[i])] for i, v in pmp[cfg].items()},
                        pass_us=dec["us"] if dec else None, groups=groups,
                        accept=round(100.0 * acc[cfg][1] / acc[cfg][0], 1) if cfg in acc else None,
                        kernels={k: v for k, v in (dec["k"].items() if dec else [])}, ids=ids[cfg])
        emit(dict(kind="config", **{k: v for k, v in res[cfg].items() if k != "ids"}))

    # ---- report ----
    print("\n== end-to-end decode (one agent, ctx %s, %d tokens x %d prompts x %d rounds) ==" % (a.ctx, a.ngen, len(PROMPTS), a.rounds))
    base = res.get("q2")
    for cfg, r in res.items():
        rel = f"  {r['tok_s'] / base['tok_s']:.3f}x q2" if base and cfg != "q2" else ""
        same = ""
        if base and cfg != "q2":
            ex = sum(r["ids"][i] == base["ids"][i] for i in r["ids"])
            same = f"  ids = q2 on {ex}/{len(r['ids'])} prompts"
        if "dyn" in res and cfg != "dyn" and CONFIGS[cfg][0] == "ptq1" and cfg not in LOSSY:   # bit-identical kernels: must equal dyn exactly
            exd = sum(r["ids"][i] == res["dyn"]["ids"][i] for i in r["ids"])
            same += f", = dyn on {exd}/{len(r['ids'])}" + ("" if exd == len(r["ids"]) else "  MISMATCH (expected bit-identical)")
            if not base:
                rel = f"  {r['tok_s'] / res['dyn']['tok_s']:.3f}x dyn"
        if r.get("accept") is not None: same += f"  MTP drafts accepted {r['accept']}%"
        print(f"  {cfg:8s} {r['tok_s']:7.2f} tok/s{rel}  per round {r['tok_s_rounds']}  prompt {r['prompt_ms']} ms  pass {r['pass_us']} us GPU{same}")
    print("\n== prompt (prefill + first token) ms per prompt, median over rounds [ms, prompt tokens] ==")
    for cfg, r in res.items():
        print(f"  {cfg:8s} " + "  ".join(f"p{i}: {v[0]} ms ({v[1]} tok)" for i, v in r["prompt_ms_by_prompt"].items()))
    print("\n== GPU time per decode pass by group (us) ==")
    gnames = ["weights", "prep", "deltanet", "attention", "other"]
    print("  %-8s " % "" + " ".join(f"{g:>10s}" for g in gnames))
    for cfg, r in res.items():
        print("  %-8s " % cfg + " ".join(f"{r['groups'].get(g, 0):10d}" for g in gnames))
    print("\n== weight kernels per decode pass ==")
    for cfg, r in res.items():
        for k, v in sorted(r["kernels"].items(), key=lambda kv: -kv[1]["us"]):
            if group(k) == "weights":
                print(f"  {cfg:8s} {k:22s} x{v['n']:4d} {v['us']:7d} us {v['pct']:5.1f}% {v['per']:8.1f} us/launch")

    if "q2" in split and "dyn" in split:
        print("\n== split classification, q2 vs dyn (GEN S, host greedy; near-tie = gap < %.1f nats in either engine) ==" % sc.TIE)
        counts = {}
        for i in split["q2"]:
            (ia, ga), (ib, gb) = split["q2"][i], split["dyn"][i]
            d = next((j for j, (x, y) in enumerate(zip(ia, ib)) if x != y), None)
            if d is None and len(ia) == len(ib):
                kind, msg = "exact", f"EXACT {len(ia)} tokens"
            elif d is None:
                kind, msg = "short", f"length {len(ia)} vs {len(ib)}"
            else:
                g1 = ga[d] if d < len(ga) else 99; g2 = gb[d] if d < len(gb) else 99
                kind = "near-tie" if min(g1, g2) < sc.TIE else "genuine"
                msg = f"{kind.upper()} at token {d}: q2 {ia[d]} (gap {g1:.3f}), ptq1 {ib[d]} (gap {g2:.3f})"
            counts[kind] = counts.get(kind, 0) + 1
            gg = [r["ids"][i] == split[c][i][0] for c, r in res.items() if c in split]
            print(f"  prompt {i}: {msg}   (GEN S = GEN G ids: {all(gg)})")
            emit(dict(kind="split", prompt=i, cls=kind, msg=msg))
        print("  totals: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
