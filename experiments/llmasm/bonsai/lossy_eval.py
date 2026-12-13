#!/usr/bin/env python3
"""Lossy-but-quality-preserving speedups, first bundle (thread "Find quality-preserving non-exact speedups",
2026-12-12; plan: /mnt/project-files/lossy-speedups/plan.md). Every lossy toggle runs ON TOP of the engine's exact
defaults (adaptive MTP, tiled attention, fused DeltaNet, per-64 prompt scales, ...), so each result is "full
lossless stack + this lossy change".

Subcommands
  fid      Tier 1 fidelity: kv8_eval.py run + report (teacher-forced KL / top-1 / PPL with block-bootstrap CI, greedy
           divergence) for every config against the default ("base"), then GATE.md: pass/fail per config with the
           thresholds below, and the up-row-mask threshold with most sparsity that passes (written to best_upskip.txt).
  tasks    Tier 2: GSM8K + code tasks on the engine's host-sampled passes (MTP on, 3 columns), greedy, thinking off,
           for every (config, delta). delta = 0 is exact greedy; delta > 0 is LENIENT speculative acceptance: a draft
           is taken when the target's logit for it is within delta of the target's best logit (otherwise the target's
           argmax, as now). Reports accuracy, flips vs the reference run, tokens per pass, lenient accepts.
  speed    Tier 3: decode tok/s (GEN G, adaptive MTP) and prompt time, configs interleaved per round, paired medians.
  summary  SUMMARY.md from the three.

Tier 1 thresholds (vs base; from accepted results: 8-bit KV @32K KL 0.0006 / top-1 99.8% / PPL +0.22%; the default's
own distance from the one-token yardstick ~1.3e-3): PPL change <= +0.5% or its CI includes 0, top-1 agreement where
base's top-2 gap >= 0.1 at least 99.0%, KL~ <= 0.002. The null config (pf32 = the previous prompt-scale default) is
reported next to them as an example of an already accepted difference.
"""
import argparse, json, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kv8_eval as K  # noqa: E402
import serve  # noqa: E402

IM_END = 248046
TH = {"ppl": 0.5, "agree_c": 99.0, "kl": 0.002}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cfg_env(spec):
    return K.parse_config(spec)


# ------------------------------------------------------------------ Tier 1
def tier1_rows(d, base):
    K.TOK = None
    R = K.load_dir(d)
    b = R.get(base)
    rows = {}
    for name, j in R.items():
        ms = {}
        for key, t in j["tasks"].items():
            if b and "skipped" not in t:
                ms[key] = K.task_metrics(t, b["tasks"].get(key, {}), key)
        rows[name] = {"metrics": ms, "uskip": j.get("uskip"), "error": j.get("error"), "env": j.get("env")}
    return rows


def gate(ms):
    """pass if every doc passes the three thresholds"""
    why = []
    for key, r in ms.items():
        if "nll" not in r:
            continue
        if r["ppl"] > TH["ppl"] and r["ppl_lo"] > 0:
            why.append(f"{key} PPL {r['ppl']:+.2f}% (CI {r['ppl_lo']:+.2f}..{r['ppl_hi']:+.2f})")
        if r["agree_c"] < TH["agree_c"]:
            why.append(f"{key} top-1 clear {r['agree_c']:.1f}%")
        if r["kl"] > TH["kl"]:
            why.append(f"{key} KL {r['kl']:.4f}")
    return not why and bool(ms), why


def cmd_fid(a):
    ev = [sys.executable, os.path.join(HERE, "kv8_eval.py"), "--model", a.model, "--serve", a.serve, "--cubin", a.cubin, "--ctx", a.ctx]
    if a.configs:
        subprocess.run(ev + ["--out", a.out, "run", "--plan", a.plan, "--window", str(a.window), "--configs", *a.configs], check=False)
    if a.stack:   # configs built from the singles' gate (e.g. the best passing up-row threshold): STACK:<spec with {T}>
        rows = tier1_rows(a.out, a.base)
        best = best_upskip(rows)
        specs = []
        for s in a.stack:
            if "{T}" in s:
                if best is None:
                    log(f"stack {s}: no passing up-row threshold, run without the mask")
                    s = re.sub(r",?UPSKIP=\{T\}", "", s).replace("{T}", "0")
                else:
                    s = s.replace("{T}", str(best))
            specs.append(s)
        subprocess.run(ev + ["--out", a.out, "run", "--plan", a.plan, "--window", str(a.window), "--configs", *specs], check=False)
    subprocess.run(ev + ["--dir", a.out, "--base", a.base, "report", "--plan", a.plan, "--window", str(a.window)], check=False,
                   stdout=subprocess.DEVNULL)
    rows = tier1_rows(a.out, a.base)
    out = [f"# Tier 1 gate vs {a.base} ({a.out})", "",
           f"Thresholds per doc: PPL <= +{TH['ppl']}% or CI includes 0; top-1 (gap >= 0.1) >= {TH['agree_c']}%; KL~ <= {TH['kl']}.", "",
           "| config | env | gate | h masked | worst KL | worst top-1 clear | worst PPL % | greedy diverge | why |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        if name == a.base:
            continue
        ok, why = gate(r["metrics"])
        ms = [m for m in r["metrics"].values() if "nll" in m]
        us = r["uskip"]
        mask = f"{us[0] / max(1, us[1]) * 100:.1f}%" if us else "-"
        dv = ", ".join(f"{k}: {m['div']} ({m['div_gap']:.3f})" if "div" in m else f"{k}: none/{m.get('greedy_n', '-')}" for k, m in r["metrics"].items() if "greedy_n" in m)
        out.append(f"| {name} | `{json.dumps(r['env'])}` | {'PASS' if ok else 'FAIL'} | {mask} | "
                   + (f"{max(m['kl'] for m in ms):.4f} | {min(m['agree_c'] for m in ms):.1f}% | {max(m['ppl'] for m in ms):+.2f} | " if ms else "- | - | - | ")
                   + f"{dv or '-'} | {'; '.join(why) or (r['error'] or '')} |")
    best = best_upskip(rows)
    out += ["", f"Best passing up-row threshold: {best}"]
    open(os.path.join(a.out, "GATE.md"), "w").write("\n".join(out) + "\n")
    open(os.path.join(a.out, "best_upskip.txt"), "w").write(f"{best if best is not None else ''}\n")
    print("\n".join(out))


def best_upskip(rows):
    """the passing BONSAI_UPSKIP_T config with the most masked entries"""
    best, bs = None, -1.0
    for name, r in rows.items():
        t = (r.get("env") or {}).get("BONSAI_UPSKIP_T")
        if not t or "BONSAI_SV_SCALE" in (r.get("env") or {}) or "BONSAI_KV" in (r.get("env") or {}):
            continue   # singles only
        ok, _ = gate(r["metrics"])
        us = r["uskip"]
        sp = us[0] / max(1, us[1]) if us else 0
        if ok and sp > bs:
            best, bs = t, sp
    return best


# ------------------------------------------------------------------ Tier 2 (tasks, lenient acceptance)
MATH_SUFFIX = ("\n\nSolve the problem. Think step by step briefly, then give the final answer on the "
               "last line in the form 'Answer: <number>'.")


def chat_ids(tok, text):
    return tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", special=True)


class Run:
    def __init__(self, a, env, logf):
        ns = argparse.Namespace(serve=a.serve, model=a.model, cubin=a.cubin, ctx=str(a.task_ctx))
        e = dict(env)
        if a.mtp:
            e["BONSAI_MTP"] = a.mtp
        self.e = K.Eng(ns, e, logf)

    def gen(self, ids, max_new, delta):
        """host-sampled generation with (lenient) acceptance; returns ids and pass stats"""
        e = self.e
        e.seq(ids)
        e.tx(f"GEN S {max_new} {IM_END}")
        out, passes, len_acc, drafts_seen, drafts_ok = [], 0, 0, 0, 0
        while True:
            ln = e.rd()
            if ln.startswith("S "):
                drafts = [int(x) for x in ln.split()[2:]]
                cand = []
                while True:
                    k = e.rd()
                    if k == "E":
                        break
                    if k.startswith("K "):
                        cand.append([(int(x), float(y)) for x, y in (p.split(":") for p in k.split()[2:])])
                picks = []
                for c in range(len(cand)):
                    top = cand[c]
                    g = top[0][0]
                    t = g
                    nxt = drafts[c] if c < len(drafts) else None
                    if nxt is not None:
                        drafts_seen += 1
                        if delta > 0 and nxt != g:
                            lg = dict(top).get(nxt)
                            if lg is not None and lg >= top[0][1] - delta:
                                t = nxt
                                len_acc += 1
                    picks.append(t)
                    if t == IM_END or nxt is None or t != nxt:
                        break
                    drafts_ok += 1
                passes += 1
                e.tx("P " + str(len(picks)) + " " + " ".join(map(str, picks)))
            elif ln.startswith("T"):
                out += [int(x) for x in ln.split()[1:]]
            elif ln.startswith("Y ") or ln.startswith("Z "):
                continue
            elif ln.startswith("DONE"):
                st = K.done_stats(ln)
                return out, {"passes": passes, "lenient": len_acc, "drafts": drafts_seen, "drafts_ok": drafts_ok, "decode_ms": st["decode_ms"]}
            else:
                raise RuntimeError("unexpected: " + ln[:80])

    def close(self):
        self.e.close()


def cmd_tasks(a):
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, a.lowbit)
    import eval_tasks as ET   # experiments/lowbit (branch wjkljw): math_answer, run_code (not a sandbox: trusted prompts only)
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    maths = [json.loads(l) for l in open(os.path.join(a.lowbit, "gsm8k-test-first50.jsonl")) if l.strip()][:a.math_limit]
    codes = [json.loads(l) for l in open(os.path.join(a.lowbit, "code-tasks-v0.jsonl")) if l.strip()][:a.code_limit]
    items = [("math", q["id"], q["question"] + MATH_SUFFIX, q) for q in maths] + [("code", c["id"], c["prompt"], c) for c in codes]
    logf = open(os.path.join(a.out, "engine.log"), "a")
    for spec in a.configs:
        name, env = cfg_env(spec)
        deltas = [float(x) for x in (a.deltas.split(","))]
        r = Run(a, env, logf)
        try:
            for dl in deltas:
                tag = f"{name}_d{dl:g}"
                path = os.path.join(a.out, f"tasks_{tag}.jsonl")
                if os.path.exists(path) and not a.force:
                    continue
                t0 = time.time()
                with open(path, "w") as fo:
                    for kind, iid, prompt, q in items:
                        ids, st = r.gen(chat_ids(tok, prompt), a.max_tokens, dl)
                        if IM_END in ids:
                            ids = ids[:ids.index(IM_END)]
                        text = K.tok_decode(tok, ids)
                        if kind == "math":
                            got = ET.math_answer(text)
                            ok = got is not None and abs(got - float(q["answer"])) < 1e-6
                        else:
                            ok, _ = ET.run_code(text, q["tests"])
                        fo.write(json.dumps({"id": iid, "kind": kind, "ok": bool(ok), "n": len(ids), "ids": ids, "text": text, **st}) + "\n")
                log(f"tasks {tag}: {time.time() - t0:.0f} s")
        finally:
            r.close()


def load_tasks(d):
    R = {}
    for f in sorted(os.listdir(d)):
        if f.startswith("tasks_") and f.endswith(".jsonl"):
            R[f[6:-6]] = [json.loads(l) for l in open(os.path.join(d, f))]
    return R


def tasks_table(d, ref):
    R = load_tasks(d)
    if not R:
        return ["(no task runs)"]
    rb = {x["id"]: x for x in R.get(ref, [])}
    out = [f"Reference = {ref}. Flips: right->wrong / wrong->right vs the reference on the same items. tok/pass from the host-sampled",
           "3-column passes (lenient accepts = drafts taken although the target's argmax differed).", "",
           "Modelled x = tok/pass relative to the reference (same 3-column pass cost; lenient acceptance adds no GPU work).", "",
           "| run | maths | code | same text as ref | right->wrong | wrong->right | tokens | passes | tok/pass | modelled x | draft accept | lenient accepts |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rtp = sum(x["n"] for x in R.get(ref, [])) / max(1, sum(x["passes"] for x in R.get(ref, [])))
    for tag, rr in R.items():
        m = [x for x in rr if x["kind"] == "math"]; c = [x for x in rr if x["kind"] == "code"]
        same = sum(1 for x in rr if x["id"] in rb and rb[x["id"]]["ids"] == x["ids"])
        rw = [x["id"] for x in rr if x["id"] in rb and rb[x["id"]]["ok"] and not x["ok"]]
        wr = [x["id"] for x in rr if x["id"] in rb and not rb[x["id"]]["ok"] and x["ok"]]
        n = sum(x["n"] for x in rr); p = sum(x["passes"] for x in rr)
        ds = sum(x["drafts"] for x in rr); dk = sum(x["drafts_ok"] for x in rr)
        out.append(f"| {tag} | {sum(x['ok'] for x in m)}/{len(m)} | {sum(x['ok'] for x in c)}/{len(c)} | {same}/{len(rr)} | {len(rw)} {' '.join(rw)} | "
                   f"{len(wr)} {' '.join(wr)} | {n} | {p} | {n / max(1, p):.3f} | {(n / max(1, p)) / max(1e-9, rtp):.3f} | {dk / max(1, ds) * 100:.1f}% | {sum(x['lenient'] for x in rr)} |")
    return out


# ------------------------------------------------------------------ Tier 3 (speed)
def cmd_speed(a):
    os.makedirs(a.out, exist_ok=True)
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    short = [chat_ids(tok, p) for p in (
        "Explain in a few paragraphs how a refrigerator keeps food cold.",
        "Write a Python function that merges two sorted lists, with a short docstring and two examples.",
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did "
        "Natalia sell altogether in April and May? Think step by step.")]
    long_doc = K.Doc(tok, "prose", a.long, 4).ids[:a.long] + tok.encode("\n\nSummarise the excerpt above in a few sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", special=True)
    res = {}
    logf = open(os.path.join(a.out, "engine.log"), "a")
    for rnd in range(a.rounds):
        order = a.configs if rnd % 2 == 0 else list(reversed(a.configs))
        for spec in order:
            name, env = cfg_env(spec)
            if a.mtp:
                env["BONSAI_MTP"] = a.mtp
            ns = argparse.Namespace(serve=a.serve, model=a.model, cubin=a.cubin, ctx=str(a.speed_ctx))
            e = K.Eng(ns, env, logf)
            try:
                rr = res.setdefault(name, {"short": [], "long": [], "long_prompt_s": [], "env": env})
                for ids in short:
                    e.cmd("RESET")
                    e.seq(ids)
                    _, st = e.gen_g(a.tokens, stops=[])
                    rr["short"].append((st["n"] - 1) / (st["decode_ms"] / 1e3))
                e.cmd("RESET")
                e.seq(long_doc)
                _, st = e.gen_g(a.tokens, stops=[])
                rr["long"].append((st["n"] - 1) / (st["decode_ms"] / 1e3))
                rr["long_prompt_s"].append(st["prompt_ms"] / 1e3)
                log(f"speed {name} round {rnd}: short {statistics.median(rr['short'][-3:]):.1f} tok/s, {a.long} -> {rr['long'][-1]:.1f} tok/s, prompt {rr['long_prompt_s'][-1]:.1f} s")
            except Exception as x:
                log(f"speed {name}: ERROR {x}")
                res.setdefault(name, {})["error"] = str(x)
            finally:
                e.close()
    json.dump(res, open(os.path.join(a.out, "speed.json"), "w"))
    print("\n".join(speed_table(a.out)))


def speed_table(d):
    p = os.path.join(d, "speed.json")
    if not os.path.exists(p):
        return ["(no speed run)"]
    R = json.load(open(p))
    names = list(R)
    if not names:
        return ["(empty)"]
    b = R[names[0]]
    med = lambda v: statistics.median(v) if v else float("nan")
    out = [f"Decode tok/s (GEN G, MTP adaptive), median over rounds and prompts; ratio vs {names[0]}.", "",
           "| config | short tok/s | x | long tok/s | x | long prompt s | x |", "|---|---|---|---|---|---|---|"]
    for n, r in R.items():
        if "error" in r and not r.get("short"):
            out.append(f"| {n} | ERROR {r['error'][:60]} | | | | | |"); continue
        out.append(f"| {n} | {med(r['short']):.1f} | {med(r['short']) / med(b['short']):.3f} | {med(r['long']):.1f} | {med(r['long']) / med(b['long']):.3f} | "
                   f"{med(r['long_prompt_s']):.1f} | {med(r['long_prompt_s']) / med(b['long_prompt_s']):.3f} |")
    return out


# ------------------------------------------------------------------ agent mode (bundle 2)
def long_prompts(tok, n, ntok):
    """n different ~ntok-token excerpts of the PG19 prose corpus with a summary request (no shared prefix beyond the template)"""
    text = K.corpus("prose")
    ids = tok.encode(text, special=False)
    out = []
    for i in range(n):
        o = 2000 + i * (ntok + 500)
        out.append(chat_ids(tok, "Summarise this excerpt in five sentences.\n\n" + K.tok_decode(tok, ids[o:o + ntok])))
    return out


def cmd_agents(a):
    """agent mode: 4 agents decoding (mat-vec or GEMM trunk), 8 decoding (GEMM), 8 cold long prompts at once (prefill);
    every config interleaved per round; ids compared with the first config per scenario (exact / first split)"""
    import multi_bench as mb
    import scale_bench as sb
    os.makedirs(a.out, exist_ok=True)
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    short = [tok.encode(serve.render_fallback([{"role": "user", "content": mb.PROMPTS[i % len(mb.PROMPTS)] + f" (request {i})"}], enable_thinking=False))
             for i in range(8)]
    longp = long_prompts(tok, 8, a.agent_long)
    mb.TOKS = short + longp
    scen = {"decode4": ([(i, i, None) for i in range(4)], a.tokens),
            "decode8": ([(i, i, None) for i in range(8)], a.tokens),
            "cold8": ([(i, 8 + i, None) for i in range(8)], 32)}
    res = {}
    for rnd in range(a.rounds):
        order = a.configs if rnd % 2 == 0 else list(reversed(a.configs))
        for spec in order:
            name, env = cfg_env(spec)
            ns = argparse.Namespace(slots=8, ctx=a.agent_ctx, env=env,
                                    engine_cmd=[a.serve, a.model, a.cubin])
            try:
                E = sb.Eng(ns)
            except SystemExit as x:
                log(f"agents {name}: engine failed: {x}"); res.setdefault(name, {})["error"] = str(x); continue
            try:
                r = res.setdefault(name, {"env": env})
                for sc, (jobs, G) in scen.items():
                    s0 = E.stat()
                    ids, rec = E.go(jobs, f"{name} r{rnd} {sc}", G)
                    s1 = E.stat()
                    L = E.last
                    w = len(jobs)
                    dp, dm = s1[0][w - 1] - s0[0][w - 1], s1[1][w - 1] - s0[1][w - 1]
                    firsts = [L["times"][ag][0] - L["started"][ag] for ag, _, _ in jobs if L["times"][ag]]
                    m = {"lock_tok_s": w * dp / (dm / 1e3) if dp and dm else None, "ms_pass": dm / dp if dp else None,
                         "agent_tok_s": statistics.median(x["tps"] for x in rec.values()), "ttft_max": max(firsts) if firsts else None,
                         "ttft_p50": statistics.median(firsts) if firsts else None, "wall": L["wall"]}
                    r.setdefault(sc, []).append(m)
                    r.setdefault("ids_" + sc, {str(k): v for k, v in ids.items()})
            except SystemExit as x:
                log(f"agents {name}: ERROR {x}"); res[name]["error"] = str(x)
            finally:
                try:
                    E.e.quit()
                except Exception:
                    pass
    json.dump(res, open(os.path.join(a.out, "agents.json"), "w"))
    print("\n".join(agents_table(a.out)))


def agents_table(d):
    p = os.path.join(d, "agents.json")
    if not os.path.exists(p):
        return ["(no agent run)"]
    R = json.load(open(p))
    names = list(R)
    b = R[names[0]]
    med = lambda v: statistics.median(v) if v else float("nan")
    out = [f"Agent mode (8 slots), median over rounds; x vs {names[0]}. decode4/decode8: lockstep tok/s at that width (ms per pass);",
           "cold8: 8 long prompts at once, first-token time p50 / max. ids: exact prompts vs the first config (first split token).", "",
           "| config | decode4 tok/s | x | decode8 tok/s | x | cold8 TTFT p50 / max s | x (max) | ids decode4 / decode8 / cold8 |", "|---|---|---|---|---|---|---|---|"]
    def g(r, sc, k):
        return med([m[k] for m in r.get(sc, []) if m.get(k)])
    for n, r in R.items():
        if r.get("error") and "decode4" not in r:
            out.append(f"| {n} | ERROR {r['error'][:70]} | | | | | | |"); continue
        idc = []
        for sc in ("decode4", "decode8", "cold8"):
            x, y = r.get("ids_" + sc, {}), b.get("ids_" + sc, {})
            sp = [K_first_split(x[k], y[k]) for k in x if k in y]
            ex = sum(v is None for v in sp)
            idc.append(f"{ex}/{len(sp)}" + (f" (@{min(v for v in sp if v is not None)})" if ex < len(sp) else ""))
        out.append(f"| {n} | {g(r, 'decode4', 'lock_tok_s'):.1f} ({g(r, 'decode4', 'ms_pass'):.1f} ms) | {g(r, 'decode4', 'lock_tok_s') / g(b, 'decode4', 'lock_tok_s'):.3f} | "
                   f"{g(r, 'decode8', 'lock_tok_s'):.1f} ({g(r, 'decode8', 'ms_pass'):.1f} ms) | {g(r, 'decode8', 'lock_tok_s') / g(b, 'decode8', 'lock_tok_s'):.3f} | "
                   f"{g(r, 'cold8', 'ttft_p50'):.1f} / {g(r, 'cold8', 'ttft_max'):.1f} | {g(r, 'cold8', 'ttft_max') / g(b, 'cold8', 'ttft_max'):.3f} | {' / '.join(idc)} |")
    return out


def K_first_split(x, y):
    for i, (p, q) in enumerate(zip(x, y)):
        if p != q:
            return i
    return None if len(x) == len(y) else min(len(x), len(y))


def cmd_agenttasks(a):
    """quality on the agent path: GSM8K + code answered 4 at a time by lockstep agents (greedy, thinking off), per config"""
    import scale_bench as sb
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, a.lowbit)
    import eval_tasks as ET
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    maths = [json.loads(l) for l in open(os.path.join(a.lowbit, "gsm8k-test-first50.jsonl")) if l.strip()][:a.math_limit]
    codes = [json.loads(l) for l in open(os.path.join(a.lowbit, "code-tasks-v0.jsonl")) if l.strip()][:a.code_limit]
    items = [("math", q["id"], q["question"] + MATH_SUFFIX, q) for q in maths] + [("code", c["id"], c["prompt"], c) for c in codes]
    P = [tok.encode(serve.render_fallback([{"role": "user", "content": pr}], enable_thinking=False)) for _, _, pr, _ in items]
    for spec in a.configs:
        name, env = cfg_env(spec)
        path = os.path.join(a.out, f"tasks_{name}_d0.jsonl")
        if os.path.exists(path) and not a.force:
            continue
        E = sb.Eng(argparse.Namespace(slots=4, ctx=a.agent_ctx, env=env, engine_cmd=[a.serve, a.model, a.cubin]))
        t0 = time.time(); res = {}
        try:
            for b0 in range(0, len(items), 4):
                grp = list(range(b0, min(b0 + 4, len(items))))
                for ag, i in enumerate(grp):
                    E.e.send(f"ASEQ {ag} {len(P[i])} {','.join(map(str, P[i]))}")
                    while True:
                        ln = E.e.rd()
                        if ln.startswith("OK"):
                            break
                        if not ln.startswith("["):
                            raise SystemExit(f"ASEQ -> {ln}")
                E.e.send("\n".join(f"AGEN {ag} {a.max_tokens} {IM_END}" for ag in range(len(grp))))
                ids, done = {ag: [] for ag in range(len(grp))}, set()
                while len(done) < len(grp):
                    ln = E.e.rd()
                    if not ln.startswith("A "):
                        if ln.startswith("ERR"):
                            raise SystemExit(ln)
                        continue
                    f = ln.split(); ag = int(f[1])
                    if f[2] == "T":
                        ids[ag].append(int(f[3]))
                    elif f[2] == "DONE":
                        done.add(ag)
                    elif f[2] == "ERR":
                        raise SystemExit(ln)
                for ag, i in enumerate(grp):
                    x = ids[ag][:ids[ag].index(IM_END)] if IM_END in ids[ag] else ids[ag]
                    res[i] = x
        finally:
            E.e.quit()
        with open(path, "w") as fo:
            for i, (kind, iid, _, q) in enumerate(items):
                x = res.get(i, [])
                text = K.tok_decode(tok, x)
                if kind == "math":
                    got = ET.math_answer(text)
                    ok = got is not None and abs(got - float(q["answer"])) < 1e-6
                else:
                    ok, _ = ET.run_code(text, q["tests"])
                fo.write(json.dumps({"id": iid, "kind": kind, "ok": bool(ok), "n": len(x), "ids": x, "text": text,
                                     "passes": 1, "lenient": 0, "drafts": 0, "drafts_ok": 0}) + "\n")
        log(f"agenttasks {name}: {time.time() - t0:.0f} s")


def cmd_summary(a):
    out = [f"# Lossy speedups ({a.out})", "",
           "All configs = the engine's exact defaults + the named lossy toggle(s). Nothing here changes a default.", "", "## Tier 1: fidelity gate", ""]
    g = os.path.join(a.out, "fid", "GATE.md")
    out += open(g).read().splitlines()[2:] if os.path.exists(g) else ["(missing)"]
    if os.path.isdir(os.path.join(a.out, "agenttasks")):
        out += ["", "## Agent-path quality (4 agents in lockstep; ignore the tok/pass columns)", ""] + tasks_table(os.path.join(a.out, "agenttasks"), a.ref)
    out += ["", f"Full metrics: fid/SUMMARY.md", "", "## Tier 2: tasks and lenient acceptance", ""]
    out += tasks_table(os.path.join(a.out, "tasks"), a.ref) if os.path.isdir(os.path.join(a.out, "tasks")) else ["(missing)"]
    out += ["", "## Tier 3: speed", ""] + speed_table(os.path.join(a.out, "speed"))
    if os.path.isdir(os.path.join(a.out, "agents")):
        out += ["", "## Agent mode", ""] + agents_table(os.path.join(a.out, "agents"))
    for extra in a.extra:
        if os.path.exists(extra):
            out += ["", f"## {os.path.basename(os.path.dirname(extra))}", ""] + open(extra).read().splitlines()
    open(os.path.join(a.out, "SUMMARY.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fid", "tasks", "speed", "agents", "agenttasks", "summary"])
    ap.add_argument("--model", default=os.path.expanduser("~/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf"))
    ap.add_argument("--mtp", default=os.path.expanduser("~/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf"))
    ap.add_argument("--cubin", default=os.path.join(HERE, "bonsai_kernels.cubin"))
    ap.add_argument("--serve", default=os.path.join(HERE, "bonsai_serve"))
    ap.add_argument("--ctx", default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--stack", nargs="*", default=[])
    ap.add_argument("--base", default="base")
    ap.add_argument("--plan", default="prose@8192:tf+greedy;code@4096:tf")
    ap.add_argument("--window", type=int, default=768)
    ap.add_argument("--lowbit", default=os.path.join(HERE, "lowbit"))
    ap.add_argument("--math-limit", type=int, default=40)
    ap.add_argument("--code-limit", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--deltas", default="0")
    ap.add_argument("--task-ctx", type=int, default=4096)
    ap.add_argument("--speed-ctx", type=int, default=16384)
    ap.add_argument("--long", type=int, default=8000)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--ref", default="base_d0")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--agent-ctx", type=int, default=3072)
    ap.add_argument("--agent-long", type=int, default=2000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"fid": cmd_fid, "tasks": cmd_tasks, "speed": cmd_speed, "agents": cmd_agents, "agenttasks": cmd_agenttasks, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
