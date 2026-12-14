#!/usr/bin/env python3
"""UIO priority 1: shared prefill across agents (BONSAI_AGENT_SPF / ASPF, multi_agent.h; experiments/uio/SHARED_PREFILL.md).

    python3 spf_bench.py --model 9B-Q2_0.gguf [--agents 16 --ctx 4096 --gen 64 --doc 1500 --shatt]

Paged K/V, uniform kernels (AGEMM 1 16, so ids do not depend on who else runs). Workloads:
  W1 flat    system prompt + one shared document + a private question per agent
  W2 nested  4 groups: system prompt + the group's document + a private question
  W3 late    W1's prompts, half the agents arrive after agent 0 produced its first token (prefix cache, late counter)
  W4 none    private prompts only (overhead check: D must cost no more than C)
  W7 private private long documents (no shared prefix): more context than the pool holds -> block / slot recycling
  W5 stagger W1's prompts, agent j > 0 arrives once agent 0 has produced j * step tokens (step = (gen - 4) // agents):
             arrivals spread over the whole run, each after earlier agents have passed the fork point (saved entries,
             their lifetime across many later arrivals)
  W6 stagger W2's prompts (4 groups) with W5's arrivals, groups interleaved: saved entries of several documents
             compete for the prefix slots (eviction + reuse)
--refs FILE keeps solo reference ids across runs (keyed by the prompt's token ids), so an agent-count ladder
computes each solo reference once.
Arms (one engine run, interleaved per workload):
  A solo         each prompt alone, prefix cache cleared: the reference ids
  B independent  all at once, AFOLLOW 0, ASPF 0, no hints
  C follow       all at once, AFOLLOW 1, the server's hint (K = end of the system prompt): today's default
  D spf          C + ASPF 1
--shatt runs C and D again in a second engine with BONSAI_AGENT_SHATT=1 (decode reads shared blocks once).
Per arm: ids vs solo as exact / near-tie / genuine (a split's top-2 gap in the solo run < 0.1 = near-tie), prompt tokens
prefilled (ASCHED pf_tok), prefill GPU ms, TTFT min / median / p95 / max, wall, ASPF counters.
RESULT: PASS = every agent of every arm exact, else FAIL with the classification.
"""
import argparse
import glob
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_bench as mb   # noqa: E402
import scale_bench as sb   # noqa: E402

QUESTIONS = ["Summarise the main design decision in two sentences.", "List three risks this text mentions.",
             "Which measurement would you repeat first, and why?", "Explain one term from the text to a newcomer.",
             "What is the default setting described, and what reverts it?", "Write a one-line commit message for this change.",
             "Which numbers in the text are projections rather than measurements?", "Name one open question the text leaves.",
             "Give a short test plan for the feature described.", "What would break if the feature were turned off?",
             "Which part would you simplify?", "What does the text say about memory use?",
             "Rewrite the first paragraph for a non-specialist.", "What hardware limits are mentioned?",
             "Which result surprised the authors, if any?", "Propose a follow-up experiment in one sentence."]
DOCS = ["SHARED_CONTEXT.md", "RESULTS.md", "AUTOTUNE.md", "TUNE_RESULTS.md"]


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def doc_text(tok, name, ntok):
    t = open(os.path.join(HERE, name), encoding="utf-8", errors="replace").read()
    ids = tok.encode(t)
    while len(ids) < ntok:   # short file: repeat (still a fixed, shared text)
        t += "\n\n" + t; ids = tok.encode(t)
    lo, hi = 0, len(t)   # cut by characters to about ntok tokens (re-encoding keeps the token boundaries natural)
    while hi - lo > 64:
        m = (lo + hi) // 2
        if len(tok.encode(t[:m])) < ntok: lo = m
        else: hi = m
    return t[:lo]


def render(serve, tok, system, user):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.encode(serve.render_fallback(msgs, enable_thinking=False))


def hint(tok, t):   # the server's K point: the second <|im_start|> (end of the system prompt), as serve.py sends it
    ims = tok.special.get("<|im_start|>")
    s = [i for i, x in enumerate(t) if x == ims] if ims is not None else []
    return s[1] if len(s) > 1 else 0


def classify(E, prompt, ref, k):
    """top-2 gap of the solo run at generated position k (prompt + ref[:k], one host-picked token): near-tie if < 0.1"""
    t = prompt + ref[:k]
    E.cmd("PCLEAR")
    E.e.send(f"ASEQ 0 {len(t)} {','.join(map(str, t))}")
    while not E.e.rd().startswith("OK"):
        pass
    E.e.send("AGEN 0 1 - S")
    gap = None
    while True:
        ln = E.e.rd()
        if ln.startswith("A 0 C"):
            c = [float(x.split(":")[1]) for x in ln.split()[3:5]]
            gap = c[0] - c[1] if len(c) == 2 else None
            E.e.send(f"APICK 0 {ln.split()[3].split(':')[0]}")
        elif ln.startswith("A 0 DONE") or ln.startswith("A 0 ERR"):
            break
    return gap


def run_workload(E, name, P, hints, G, arms, joins=None, ref=None, tag="", store=None):
    N = len(P)
    rows, bad = [], {"exact": 0, "near-tie": 0, "genuine": 0}
    if ref is None:
        ref = {}
        store = store if store is not None else {}
        print(f"== {name}{tag} A solo", flush=True)
        E.cmd("AFOLLOW 0"); E.cmd("ASPF 0")
        for i in range(N):
            key = f"{G}:" + ",".join(map(str, P[i]))
            if key in store:
                ref[i] = store[key]
                continue
            E.cmd("PCLEAR")
            g, _ = E.go([(0, i, None)], f"solo {i}", G)
            ref[i] = g[i]; store[key] = g[i]
    for arm, follow, spf, use_hint in arms:
        print(f"== {name}{tag} {arm}", flush=True)
        E.cmd(f"AFOLLOW {follow}"); E.cmd(f"ASPF {spf}"); E.cmd("PCLEAR"); E.cmd("ASCHED R")
        c0 = E.cmd("ASPF").split()
        extra = {i: f"K {hints[i]}" for i in range(N) if use_hint and hints[i]}
        jobs = [(j, j, joins[j] if joins else None) for j in range(N)]
        g, rec = E.go(jobs, f"{name} {arm}", G, extra=extra)
        s = dict(zip(*[iter(E.cmd("ASCHED").split()[2:])] * 2))
        c1 = E.cmd("ASPF").split()
        cnt = {c1[i]: int(c1[i + 1]) - int(c0[i + 1]) for i in range(5, len(c1) - 1, 2)}
        ex = ne = ge = 0
        for pi in range(N):
            k = mb.first_split(g[pi], ref[pi])
            if k is None:
                ex += 1
                continue
            gap = classify(E, mb.TOKS[pi], ref[pi], k)
            kind = "near-tie" if gap is not None and gap < 0.1 else "genuine" if gap is not None else "genuine (unclassified: no logits)"
            print(f"  CHECK {name} {arm}: prompt {pi} split at token {k}, solo top-2 gap {gap}: {kind}", flush=True)
            if kind == "near-tie": ne += 1
            else: ge += 1
        bad["exact"] += ex; bad["near-tie"] += ne; bad["genuine"] += ge
        t = [r["ttft"] / 1e3 for r in rec.values()]
        hows = [E.how.get(i) for i in range(N)]
        row = dict(arm=f"{name}{tag} {arm}", exact=ex, near=ne, gen=ge, n=N, wall=E.last["wall"], ttft=(min(t), statistics.median(t), pct(t, 95), max(t)),
                   pf_tok=float(s.get("pf_tok", 0)), pf_ms=float(s.get("pf_ms", 0)), cnt=cnt, prefix=hows.count("prefix"),
                   gen_tps=sum(r["n"] for r in rec.values()) / E.last["wall"], dec_med=statistics.median(r["tps"] for r in rec.values()))
        print(f"  {row['arm']}: {ex}/{N} exact, {ne} near-tie, {ge} genuine; prefilled {row['pf_tok']:.0f} tokens in {row['pf_ms']:.0f} ms; "
              f"TTFT {row['ttft'][1]:.1f} s median; spf {cnt}", flush=True)
        rows.append(row)
    return rows, bad, ref


def englog(E, path):
    """keep the engine's [agents] lines (the harness otherwise drops every '[' line) in path"""
    if not path:
        return E
    f, rd = open(path, "a"), E.e.rd

    def tee():
        ln = rd()
        if ln.startswith("[agents]") or ln.startswith("A ") and " DONE " in ln:
            f.write(f"{time.time():.3f} {ln}\n"); f.flush()
        return ln
    E.e.rd = tee
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--doc", type=int, default=1500, help="tokens of each shared document")
    ap.add_argument("--parts", default="W1 W2 W3 W4")
    ap.add_argument("--shatt", action="store_true")
    ap.add_argument("--engine", default="")
    ap.add_argument("--arms", default="B C D", help="subset of B C D (A solo always runs for references)")
    ap.add_argument("--refs", default="", help="JSON file of solo reference ids, reused and extended")
    ap.add_argument("--englog", default="", help="append every engine [agents] line (admission, follows, waits) here")
    a = ap.parse_args()
    N, G = a.agents, a.gen
    a.slots = N
    a.engine_cmd = a.engine.split() if a.engine else [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin")]
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    docs = [doc_text(tok, d, a.doc) for d in DOCS]
    W = {}
    W["W1"] = [render(serve, tok, mb.SYSTEM, "Document:\n" + docs[0] + "\n\nQuestion: " + QUESTIONS[i % 16]) for i in range(N)]
    W["W2"] = [render(serve, tok, mb.SYSTEM, "Document:\n" + docs[(i * 4 // N) % 4] + "\n\nQuestion: " + QUESTIONS[i % 16]) for i in range(N)]
    W["W3"] = W["W1"]
    W["W5"] = W["W1"]
    W["W6"] = [W["W2"][(i % 4) * (N // 4) + i // 4] if N >= 4 else W["W2"][i] for i in range(N)]   # groups interleaved
    W["W4"] = [render(serve, tok, None, f"(task {i}) " + mb.TASKS[i % len(mb.TASKS)] + " " + QUESTIONS[i % 16]) for i in range(N)]
    # W7 private long documents: a distinct tag before each agent's document, so nothing past the chat prefix is shared;
    # with 16 x ~6K tokens the K/V pool cannot hold every agent at once -> later agents run in recycled blocks / slots
    W["W7"] = [render(serve, tok, None, f"(agent {i}, private copy)\nDocument:\n" + docs[i % len(docs)] + "\n\nQuestion: " + QUESTIONS[i % 16]) for i in range(N)]
    for k, P in W.items():
        lcp = 0
        while all(len(t) > lcp for t in P) and len({t[lcp] for t in P}) == 1:
            lcp += 1
        print(f"  {k}: prompts {min(map(len, P))}-{max(map(len, P))} tokens, common to all {lcp}, server hint {hint(tok, P[0])}", flush=True)
    if max(len(t) for P in W.values() for t in P) + G + 8 > a.ctx:
        raise SystemExit("--ctx too small for the prompts")
    arms = [x for x in [("B independent", 0, 0, False), ("C follow", 1, 0, True), ("D spf", 1, 1, True)] if x[0][0] in a.arms.split()]
    a.env = {"BONSAI_AGENT_PAGED": "1", "BONSAI_AGENT_CKPT": "0", "BONSAI_PREFIX_SLOTS": "4", "BONSAI_AGENT_SHATT": "0"}
    print(f"== spf_bench: {N} agents x {a.ctx}, {G} tokens each, documents {a.doc} tokens; GPU memory before: {mb.gpu_mem()}", flush=True)
    E = englog(sb.Eng(a), a.englog)
    E.cmd("AGEMM 1 16")
    if not E.cmd("ASPF").startswith("OK spf"):
        raise SystemExit("engine has no ASPF (old build?)")
    rows, tot, refs = [], {"exact": 0, "near-tie": 0, "genuine": 0}, {}
    import json
    store = {}
    if a.refs and os.path.exists(a.refs):
        store = json.load(open(a.refs))
    step = max(1, (G - 4) // max(N, 1))
    JOINS = {"W3": [(0, 1) if j >= N // 2 else None for j in range(N)],
             "W5": [None] + [(0, j * step) for j in range(1, N)], "W6": [None] + [(0, j * step) for j in range(1, N)]}
    for k in a.parts.split():
        mb.TOKS = W[k]
        hints = [hint(tok, t) for t in W[k]]
        r, b, refs[k] = run_workload(E, k, W[k], hints, G, arms, joins=JOINS.get(k), ref=None, store=store)
        rows += r
        for x in tot: tot[x] += b[x]
    E.cmd("ASPF 0"); E.e.quit()
    if a.refs:
        json.dump(store, open(a.refs, "w"))
    if a.shatt:
        a.env = dict(a.env, BONSAI_AGENT_SHATT="1")
        E = englog(sb.Eng(a), a.englog)
        E.cmd("AGEMM 1 16")
        for k in [p for p in a.parts.split() if p in ("W1", "W2")]:
            mb.TOKS = W[k]
            hints = [hint(tok, t) for t in W[k]]
            r, b, _ = run_workload(E, k, W[k], hints, G, [x for x in arms if x[0][0] != "B"], ref=refs[k], tag="+STA")
            rows += r
            for x in tot: tot[x] += b[x]
        E.cmd("ASPF 0"); E.e.quit()
    print("== summary (one engine session per STA setting; ids vs solo)")
    print(f"  {'run':24} {'exact':>7} {'near':>5} {'genuine':>7} {'prefilled':>9} {'pf GPU s':>8} {'TTFT min/med/p95/max s':>24} {'wall s':>7} {'took':>5} {'saved':>7} {'late':>5} {'gen tok/s':>9} {'dec med':>7}")
    for r in rows:
        c = r["cnt"]
        print(f"  {r['arm']:24} {r['exact']:3d}/{r['n']:<3d} {r['near']:5d} {r['gen']:7d} {r['pf_tok']:9.0f} {r['pf_ms'] / 1e3:8.1f} "
              f"{r['ttft'][0]:6.1f}/{r['ttft'][1]:5.1f}/{r['ttft'][2]:5.1f}/{r['ttft'][3]:5.1f} {r['wall']:7.1f} "
              f"{c.get('took', 0):5d} {c.get('saved_tok', 0):7d} {c.get('late', 0):5d} {r['gen_tps']:9.1f} {r['dec_med']:7.1f}", flush=True)
    for r in rows:   # zero-overhead guard: with no shared prefix, shared prefill must not cost time
        if r["arm"].startswith("W4") and r["arm"].endswith("D spf"):
            c = [x for x in rows if x["arm"] == r["arm"].replace("D spf", "C follow")]
            if c:
                print(f"  W4 guard ({N} agents): D/C wall {r['wall'] / c[0]['wall']:.3f}, TTFT p95 {r['ttft'][2] / max(c[0]['ttft'][2], 1e-9):.3f} "
                      f"(> 1.05 = overhead to look at)", flush=True)
    ok = tot["near-tie"] == 0 and tot["genuine"] == 0
    print(f"RESULT: {'PASS' if ok else 'FAIL'} (exact {tot['exact']}, near-tie {tot['near-tie']}, genuine {tot['genuine']})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
