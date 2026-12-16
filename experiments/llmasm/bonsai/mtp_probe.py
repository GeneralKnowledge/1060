#!/usr/bin/env python3
"""MTP probe (thread "Compare fork MTP techniques with our engine"): sizes two ideas taken from the PrismML fork
before any engine code is written.

    python3 mtp_probe.py fork  --url URL --out runs.jsonl                 # fork llama-server with LLAMA_MTP_DRAFT_LOG set
    python3 mtp_probe.py ours  --url URL --label ours-nd1 --model 9B.gguf --out runs.jsonl
    python3 mtp_probe.py report runs.jsonl --draft-log draft.jsonl         # markdown summary

fork: the 4 table prompts (table_bench.PROMPTS), greedy, thinking off, 256 tokens, through /apply-template +
/completion with return_tokens, so the generated token ids line up with the fork's draft log (one JSON line per
draft step: predicted position, depth, top-3 candidates with probabilities; a "begin" line per request).
ours: the same 4 prompts (short context), then decode after ~16K and ~30K token prompts (same nonce, so the 30K
request reuses the 16K prefix), 128 tokens each; server timings give passes / drafted / accepted / decode ms.
report:
  1. depth: decode tok/s and acceptance of plain / ND1 / ND2 at short, 16K, 30K (is there a depth cutoff?).
  2. gating: from the fork's draft log (n-max 3) and its own output tokens, how often each draft depth is right as a
     function of the draft's top-1 probability, and simulated tok/s of fixed ND 1/2/3 vs confidence-gated drafts,
     using our measured pass times per column count (T=1 plain, T=2 ND1, T=3 ND2; T=4 extrapolated linearly).
     Caveats: the fork's probabilities are softmaxed over its top-10 candidates only (its draft sampler is top-k 10),
     its MTP layer is Q8_0 on the full vocab (ours Q4_0 on 32K ids); each logged draft chain is treated as one pass.
"""
import argparse
import json
import os
import statistics
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from table_bench import PROMPTS, body, post, filler_text   # noqa: E402

GEN_SHORT = 256
GEN_LONG = 128


def jpost(url, path, b, timeout=1800):
    req = urllib.request.Request(url + path, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def cmd_fork(a):
    out = []
    for i, p in enumerate(PROMPTS):
        msgs = {"messages": [{"role": "user", "content": p}], "chat_template_kwargs": {"enable_thinking": False}}
        prompt = jpost(a.url, "/apply-template", msgs)["prompt"]
        t0 = time.time()
        j = jpost(a.url, "/completion", {"prompt": prompt, "n_predict": GEN_SHORT, "temperature": 0, "top_k": 1,
                                         "return_tokens": True, "cache_prompt": False})
        tm = j.get("timings") or {}
        r = {"kind": "fork", "prompt": i, "tokens": j.get("tokens") or [], "n_prompt": tm.get("prompt_n"),
             "timings": tm, "wall": time.time() - t0}
        out.append(r)
        print(f"fork prompt {i}: {len(r['tokens'])} tokens, {tm.get('predicted_per_second', 0):.1f} tok/s, "
              f"drafts {tm.get('draft_n')} accepted {tm.get('draft_n_accepted')}")
    with open(a.out, "a") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    return 0 if all(r["tokens"] for r in out) else 1


def one(url, content, gen, timeout):
    t0 = time.time()
    with post(url, body(content, gen, False), timeout) as resp:
        j = json.loads(resp.read())
    tm = j.get("timings") or {}
    return {"wall": time.time() - t0, "timings": tm, "usage": j.get("usage"),
            "text": ((j.get("choices") or [{}])[0].get("message") or {}).get("content", "")}


def cmd_ours(a):
    import serve
    out = []
    for i, p in enumerate(PROMPTS):
        r = one(a.url, p, GEN_SHORT, 600); r.update(depth="short", prompt=i); out.append(r)
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    # fixed per round (not per config): every configuration gets the same long prompt, so texts can be compared
    nonce = f"mtpprobe-r{a.round}"
    for target in (() if a.short_only else [int(x) for x in a.long.split(",") if x]):
        notes = filler_text(tok, target, nonce)   # same nonce: the 30K text starts with the 16K text
        content = notes + "\n\nNow go through the notes in order and restate each one in a full sentence of your own."
        r = one(a.url, content, GEN_LONG, 1800); r.update(depth=target); out.append(r)
    with open(a.out, "a") as f:
        for r in out:
            r.update(kind="ours", label=a.label, round=a.round)
            f.write(json.dumps(r) + "\n")
    for r in out:
        tm = r["timings"]
        print(f"{a.label} {r['depth']}: prompt {tm.get('prompt_n')} new + {tm.get('cache_n')} cached, "
              f"{tm.get('predicted_n')} tokens, {tm.get('predicted_per_second', 0):.1f} tok/s, passes {tm.get('passes')}, "
              f"drafted {tm.get('draft_n')} accepted {tm.get('draft_n_accepted')}")
    return 0


def report(a):
    rows = [json.loads(l) for l in open(a.jsonl) if l.strip()]
    ours = [r for r in rows if r.get("kind") == "ours"]
    print("# MTP probe\n\n## 1. Our engine at depth (decode tok/s, drafts accepted)\n")
    print("| depth | plain | ND1 | ND2 |\n|---|---|---|---|")
    pass_ms = {}
    for depth in ("short", 16000, 30000):
        cells = []
        for lab in ("ours-plain", "ours-nd1", "ours-nd2"):
            rs = [r for r in ours if r["label"] == lab and r["depth"] == depth]
            if not rs:
                cells.append("-"); continue
            # decode ms runs from the first token on: tokens after the first, passes after the first
            n = sum(max((r["timings"].get("predicted_n") or 0) - 1, 0) for r in rs)
            ms = sum(r["timings"].get("predicted_ms") or 0 for r in rs)
            ps = sum(max((r["timings"].get("passes") or 0) - 1, 0) for r in rs)
            dr = sum(r["timings"].get("draft_n") or 0 for r in rs)
            ac = sum(r["timings"].get("draft_n_accepted") or 0 for r in rs)
            tps = n / ms * 1e3 if ms else 0
            if depth == "short" and ps:
                pass_ms[{"ours-plain": 1, "ours-nd1": 2, "ours-nd2": 3}[lab]] = ms / ps
            cells.append(f"{tps:.1f}" + (f" ({ac}/{dr})" if dr else ""))
        print(f"| {depth} | " + " | ".join(cells) + " |")
    if 2 in pass_ms and 3 in pass_ms:
        pass_ms[4] = pass_ms[3] + (pass_ms[3] - pass_ms[2])
    print("\nPass time per column count (short prompts, ms): " +
          ", ".join(f"T={t}: {v:.2f}" + (" (extrapolated)" if t == 4 else "") for t, v in sorted(pass_ms.items())))
    if not a.draft_log or not os.path.exists(a.draft_log):
        print("\n(no fork draft log)"); return 0
    fork = [r for r in rows if r.get("kind") == "fork"]
    # split the draft log by request ("begin" lines, in request order)
    reqs, cur = [], None
    for l in open(a.draft_log):
        l = l.strip()
        if not l:
            continue
        j = json.loads(l)
        if "begin" in j:
            cur = {"n": j["begin"], "steps": []}; reqs.append(cur)
        elif cur is not None:
            cur["steps"].append(j)
    reqs = [q for q in reqs if q["steps"]]
    if len(reqs) != len(fork):
        print(f"\nWARNING: {len(reqs)} drafted requests in the log vs {len(fork)} fork requests; pairing the last ones")
        reqs = reqs[-len(fork):]
    # chains: a step with d == 0 starts a new chain
    best_off, chains = None, None
    for off in (-1, 0, 1):   # position -> generated index mapping, chosen by depth-0 agreement
        ch_all, agree = [], 0
        for q, fr in zip(reqs, fork):
            toks = fr["tokens"]; ch = None
            for s in q["steps"]:
                if s["d"] == 0:
                    ch = []; ch_all.append(ch)
                g = s["pos"] - q["n"] + off
                truth = toks[g] if 0 <= g < len(toks) else None
                top, p = (s["c"][0][0], s["c"][0][1]) if s["c"] else (None, 0.0)
                if ch is not None:
                    ch.append((top, p, truth))
                    if s["d"] == 0 and truth is not None and top == truth:
                        agree += 1
        if best_off is None or agree > best_off[1]:
            best_off, chains = (off, agree), ch_all
    chains = [[x for x in c if x[2] is not None] for c in chains]
    chains = [c for c in chains if c]
    print(f"\n## 2. Draft confidence vs correctness (fork log, {len(chains)} draft chains, position offset {best_off[0]})\n")
    bins = [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]
    print("| depth | " + " | ".join(f"p {bins[i]:.2f}-{min(bins[i+1],1):.2f}" for i in range(len(bins) - 1)) + " |")
    print("|---|" + "---|" * (len(bins) - 1))
    for d in range(3):
        cells = []
        for i in range(len(bins) - 1):
            xs = [c[d] for c in chains if len(c) > d and all(c[k][0] == c[k][2] for k in range(d))
                  and bins[i] <= c[d][1] < bins[i + 1]]
            cells.append(f"{sum(x[0] == x[2] for x in xs)}/{len(xs)}" if xs else "-")
        print(f"| {d + 1} (given earlier right) | " + " | ".join(cells) + " |")
    if not pass_ms or 1 not in pass_ms:
        print("\n(no pass times: gating simulation skipped)"); return 0

    def sim(policy):
        tok = tim = 0.0
        for c in chains:
            inc = policy(c)
            m = 0
            while m < inc and c[m][0] == c[m][2]:
                m += 1
            tok += 1 + m
            tim += pass_ms.get(1 + inc, pass_ms[max(pass_ms)])
        return tok / tim * 1e3, tok / len(chains)

    def fixed(n):
        return lambda c: min(n, len(c))

    def gated(th2, th3, th1=None):
        def f(c):
            if th1 is not None and c[0][1] < th1:
                return 0   # plain one-column pass
            n = 1
            if len(c) > 1 and c[1][1] >= th2:
                n = 2
                if th3 is not None and len(c) > 2 and c[2][1] >= th3 and 4 in pass_ms:
                    n = 3
            return n
        return f
    print("\n## 3. Simulated decode (our pass times, fork's drafts)\n\n| policy | tok/s | tokens per pass |\n|---|---|---|")
    res = []
    for n in (1, 2, 3):
        if 1 + n in pass_ms:
            v = sim(fixed(n)); res.append((f"fixed ND {n}", v)); print(f"| fixed ND {n} | {v[0]:.1f} | {v[1]:.2f} |")
    for th2 in (0.5, 0.7, 0.8, 0.9, 0.95):
        for th3 in (None, 0.9, 0.95):
            v = sim(gated(th2, th3)); name = f"gate draft2 p>={th2}" + (f", draft3 p>={th3}" if th3 else "")
            res.append((name, v)); print(f"| {name} | {v[0]:.1f} | {v[1]:.2f} |")
    for th1 in (0.2, 0.4):
        for th2 in (0.8, 0.9):
            v = sim(gated(th2, None, th1)); name = f"gate draft1 p>={th1}, draft2 p>={th2}"
            res.append((name, v)); print(f"| {name} | {v[0]:.1f} | {v[1]:.2f} |")
    fx = max((v for k, v in res if k.startswith("fixed")), key=lambda v: v[0])
    bg = max(res, key=lambda kv: kv[1][0])
    print("\nDraft-1 gating uses the plain pass time for T=1; a real one-column MTP pass still runs the draft tail, so those rows are optimistic.")
    print(f"\nBest fixed: {fx[0]:.1f} tok/s. Best overall: {bg[0]} at {bg[1][0]:.1f} tok/s = {bg[1][0] / fx[0]:.3f}x.")
    return 0


def abreport(a):
    """A/B of adaptive drafts (BONSAI_ND_ADAPT) vs fixed ND 1 / 2: decode tok/s per prompt group (median over rounds of
    the group's pooled rate), acceptance, and exact-text check against --ref."""
    rows = [json.loads(l) for l in open(a.jsonl) if l.strip() and json.loads(l).get("kind") == "ours"]
    labels = sorted({r["label"] for r in rows}, key=lambda x: (x != a.ref, x))
    groups = []
    for r in rows:
        g = "short" if r["depth"] == "short" else str(r["depth"])
        if g not in groups:
            groups.append(g)
    print("# Adaptive drafts A/B\n\n| prompts | " + " | ".join(labels) + " |\n|---|" + "---|" * len(labels))
    med = {}
    for g in groups:
        cells = []
        for lab in labels:
            per_round = []
            acc = dr = 0
            for rd in sorted({r.get("round", 1) for r in rows}):
                rs = [r for r in rows if r["label"] == lab and r.get("round", 1) == rd and ("short" if r["depth"] == "short" else str(r["depth"])) == g]
                n = sum(max((r["timings"].get("predicted_n") or 0) - 1, 0) for r in rs)
                ms = sum(r["timings"].get("predicted_ms") or 0 for r in rs)
                acc += sum(r["timings"].get("draft_n_accepted") or 0 for r in rs); dr += sum(r["timings"].get("draft_n") or 0 for r in rs)
                if ms:
                    per_round.append(n / ms * 1e3)
            m = statistics.median(per_round) if per_round else 0
            med[(g, lab)] = m
            cells.append(f"{m:.1f} ({acc}/{dr})" + (f" {m / med[(g, a.ref)]:.3f}x" if lab != a.ref and med.get((g, a.ref)) else ""))
        print(f"| {g} | " + " | ".join(cells) + " |")
    # exact texts vs ref (same round, prompt, depth)
    key = lambda r: (r.get("round", 1), r["depth"], r.get("prompt"))
    ref = {key(r): r.get("text") for r in rows if r["label"] == a.ref}
    print()
    bad = 0
    for lab in labels:
        if lab == a.ref:
            continue
        rs = [r for r in rows if r["label"] == lab and key(r) in ref]
        same = sum(r.get("text") == ref[key(r)] for r in rs)
        bad += len(rs) - same
        print(f"{lab} vs {a.ref}: {same}/{len(rs)} texts identical")
    print("\nRESULT: " + ("EXACT" if not bad else f"{bad} texts differ"))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fork"); f.add_argument("--url", required=True); f.add_argument("--out", required=True)
    o = sp.add_parser("ours"); o.add_argument("--url", required=True); o.add_argument("--label", required=True)
    o.add_argument("--model", required=True); o.add_argument("--out", required=True)
    o.add_argument("--short-only", action="store_true")
    o.add_argument("--long", default="16000,30000", help="long prompt sizes (comma list)")
    o.add_argument("--round", type=int, default=1)
    b = sp.add_parser("abreport"); b.add_argument("jsonl"); b.add_argument("--ref", default="ours-nd1")
    r = sp.add_parser("report"); r.add_argument("jsonl"); r.add_argument("--draft-log", default="")
    a = ap.parse_args()
    return {"fork": cmd_fork, "ours": cmd_ours, "report": report, "abreport": abreport}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
