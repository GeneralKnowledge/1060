#!/usr/bin/env python3
"""The 9B comparison table: the same requests against any OpenAI-style server (the PrismML fork's llama-server,
or our serve.py), measured from the client side the same way for every server.

    python3 table_bench.py decode --url http://127.0.0.1:8099 --label ours-nd1 --round 1 --conc 1 --out runs.jsonl
    python3 table_bench.py ttft   --url ... --label ... --round 1 --tokens 256 --model 9B.gguf --out runs.jsonl
    python3 table_bench.py report runs.jsonl            # the table (markdown) + exact-ids summary

decode: the 4 chat prompts of multi_bench.py (story, code, maths, planning), greedy, thinking off, --gen tokens,
streamed. One stream's decode rate = (tokens - 1) / (last token time - first token time). With --conc N, N streams
start together (prompt i % 4): "total" = all their tokens after the first / (last token of any - first token of
any), "per conversation" = the median of the streams' own rates. TTFT of each stream is recorded too.
ttft: a prompt of about --tokens tokens (sized with serve.py's tokenizer from the GGUF), a fresh nonce at the start
of every request so no prompt cache can reuse it, max_tokens 1, not streamed: TTFT = request wall time.
Every request appends one JSON line to --out. Texts are kept, so report can count exact / differing outputs
between configurations of the same server family (ours: plain = MTP = agents should be identical; fork: plain vs MTP).
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PROMPTS = [   # = multi_bench.py PROMPTS
    "Here is a short story opening. Continue it for a few paragraphs, keeping the tone.\n\nThe lighthouse keeper had not "
    "spoken to anyone in eleven days when the boat appeared.",
    "Write a Python function that parses a CSV file of transactions (date, amount, category) and returns the total "
    "spent per category per month. Include type hints and a short docstring.",
    "Explain step by step how to solve: a train leaves at 9:40 and travels 210 km at 84 km/h, then waits 25 minutes, "
    "then travels 96 km at 72 km/h. When does it arrive?",
    "You are a planning agent. Break the task 'build a command-line budget tracker with tests' into 5 small subtasks "
    "that independent helper agents could do in parallel. For each, give the files it touches and how to test it.",
]


def body(content, max_tokens, stream):
    b = {"model": "x", "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_tokens,
         "stream": stream, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
    if stream:
        b["stream_options"] = {"include_usage": True}
    return b


def post(url, b, timeout):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def stream_one(url, content, gen, res, barrier=None, prompt=None):
    r = {"ok": False}
    try:
        if barrier:
            barrier.wait()
        t0 = time.time(); first = last = None; text = []; usage = None; timings = None; chunks = 0
        with post(url, body(content, gen, True), 1800) as resp:
            for raw in resp:
                ln = raw.decode("utf-8", "replace").strip()
                if not ln.startswith("data:"):
                    continue
                d = ln[5:].strip()
                if d == "[DONE]":
                    break
                j = json.loads(d)
                usage = j.get("usage") or usage
                timings = j.get("timings") or timings
                for ch in j.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        now = time.time(); first = first or now; last = now; text.append(piece); chunks += 1
        n = (usage or {}).get("completion_tokens")
        if n is None and timings:
            n = timings.get("predicted_n")
        r = {"ok": first is not None, "t0": t0, "first": first, "last": last, "ttft": (first - t0) if first else None,
             "n": n, "chunks": chunks, "text": "".join(text), "server_timings": timings}
        if first and last and n and n > 1 and last > first:
            r["rate"] = (n - 1) / (last - first)
    except Exception as e:
        r = {"ok": False, "error": repr(e)}
    r["prompt"] = prompt
    res.append(r)


def cmd_decode(a):
    out = []
    reps = a.reps
    for rep in range(reps):
        if a.conc == 1:
            for i, p in enumerate(PROMPTS):
                res = []; stream_one(a.url, p, a.gen, res, prompt=i); out.append(res[0])
        else:
            res = []; bar = threading.Barrier(a.conc); th = []
            for i in range(a.conc):
                t = threading.Thread(target=stream_one, args=(a.url, PROMPTS[i % 4], a.gen, res, bar, i % 4))
                th.append(t); t.start()
            for t in th:
                t.join()
            ok = [r for r in res if r.get("ok") and r.get("n")]
            if ok:
                f = min(r["first"] for r in ok); l = max(r["last"] for r in ok)
                tot = sum(r["n"] - 1 for r in ok) / (l - f) if l > f else None
                print(f"{a.label} conc {a.conc}: total {tot:.1f} tok/s, per conversation median "
                      f"{statistics.median([r['rate'] for r in ok if 'rate' in r]):.1f}, tokens {[r['n'] for r in ok]}")
                for r in res:
                    r["group_total"] = tot
            out.extend(res)
    with open(a.out, "a") as f:
        for r in out:
            r.update(kind="decode", label=a.label, round=a.round, conc=a.conc, gen=a.gen)
            f.write(json.dumps(r) + "\n")
    rates = [r["rate"] for r in out if "rate" in r]
    bad = [r.get("error") for r in out if not r.get("ok")]
    print(f"{a.label} round {a.round} conc {a.conc}: {len(rates)} streams, median {statistics.median(rates) if rates else 0:.1f} tok/s"
          + (f"; {len(bad)} FAILED: {bad[:2]}" if bad else ""))
    return 0 if not bad else 1


def filler_text(tok, target, nonce):
    adj = ["grey", "quiet", "busy", "old", "bright", "narrow", "windy", "distant"]
    noun = ["harbour", "market", "library", "station", "garden", "bridge", "tower", "square"]
    verb = ["crowded", "empty", "closed", "repainted", "flooded", "rebuilt", "lit", "visited"]
    head = f"Session {nonce}. Read the notes below, then say which note mentions the oldest tower.\n\n"

    def build(n):
        return head + "\n".join(f"Note {i}: the {adj[i % 8]} {noun[(i // 8) % 8]} was {verb[(i // 64) % 8]} at {i % 24}:00 on day {i // 24 + 1}."
                                for i in range(n))
    per = len(tok.encode(build(400), special=False)) / 400
    n = max(1, int((target - 20) / per))
    while n > 1 and len(tok.encode(build(n), special=False)) > target - 20:   # chat template adds ~20 tokens
        n = int(n * 0.97)
    step = max(1, n // 50)
    while step >= 1:   # grow back to the largest n that fits
        while len(tok.encode(build(n + step), special=False)) <= target - 20:
            n += step
        step //= 2
    return build(n)


def cmd_ttft(a):
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    out = []
    for rep in range(a.reps):
        nonce = f"{a.label}-{a.round}-{rep}-{time.time_ns() % 1000003}"
        content = filler_text(tok, a.tokens, nonce)
        t0 = time.time(); r = {"ok": False}
        try:
            with post(a.url, body(content, 1, False), a.timeout) as resp:
                j = json.loads(resp.read())
            r = {"ok": True, "ttft": time.time() - t0, "prompt_tokens": (j.get("usage") or {}).get("prompt_tokens"),
                 "server_timings": j.get("timings")}
        except Exception as e:
            r = {"ok": False, "error": repr(e), "ttft": time.time() - t0}
        r.update(kind="ttft", label=a.label, round=a.round, target=a.tokens)
        out.append(r)
        print(f"{a.label} round {a.round} ttft {a.tokens}: {r.get('ttft'):.2f} s, prompt {r.get('prompt_tokens')} tokens"
              + ("" if r["ok"] else f" FAILED {r.get('error')}"))
    with open(a.out, "a") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    return 0 if all(r["ok"] for r in out) else 1


def cmd_report(a):
    rows = [json.loads(l) for l in open(a.jsonl) if l.strip()]
    med = lambda v: statistics.median(v) if v else None
    fmt = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"
    print("## Decode (greedy, 4 prompts, client-side tok/s; median over rounds of each round's median)\n")
    print("| config | conc | total tok/s | per-conversation tok/s | rounds | range of round medians |")
    print("|---|---|---|---|---|---|")
    keys = []
    for r in rows:
        if r["kind"] == "decode" and (r["label"], r["conc"]) not in keys:
            keys.append((r["label"], r["conc"]))
    for lab, conc in keys:
        rs = [r for r in rows if r["kind"] == "decode" and r["label"] == lab and r["conc"] == conc]
        by_round = {}
        for r in rs:
            by_round.setdefault(r["round"], []).append(r)
        per = [med([x["rate"] for x in v if "rate" in x]) for v in by_round.values()]
        per = [p for p in per if p]
        if conc == 1:
            tot = per
        else:
            tot = [med([x["group_total"] for x in v if x.get("group_total")]) for v in by_round.values()]
            tot = [t for t in tot if t]
        fails = sum(1 for r in rs if not r.get("ok"))
        print(f"| {lab} | {conc} | {fmt(med(tot))} | {fmt(med(per))} | {len(by_round)} | "
              f"{fmt(min(per)) if per else '-'}-{fmt(max(per)) if per else '-'}{' (' + str(fails) + ' failed)' if fails else ''} |")
    print("\n## TTFT (fresh prompt every request, max_tokens 1; median s)\n")
    print("| config | target tokens | prompt tokens | TTFT s | n |")
    print("|---|---|---|---|---|")
    tk = []
    for r in rows:
        if r["kind"] == "ttft" and (r["label"], r["target"]) not in tk:
            tk.append((r["label"], r["target"]))
    for lab, tgt in tk:
        rs = [r for r in rows if r["kind"] == "ttft" and r["label"] == lab and r["target"] == tgt and r.get("ok")]
        print(f"| {lab} | {tgt} | {med([r['prompt_tokens'] for r in rs if r.get('prompt_tokens')]) or '-'} | "
              f"{fmt(med([r['ttft'] for r in rs]), 2)} | {len(rs)} |")
    print("\n## Same outputs? (decode texts per prompt vs the reference config of the family)\n")
    for ref, fam in ((a.ours_ref, "ours"), (a.fork_ref, "fork")):
        reft = {}
        for r in rows:
            if r["kind"] == "decode" and r["label"] == ref and r.get("ok"):
                reft.setdefault(r["prompt"], r["text"])
        if not reft:
            continue
        for lab, conc in keys:
            if not lab.startswith(fam) or lab == ref:
                continue
            rs = [r for r in rows if r["kind"] == "decode" and r["label"] == lab and r["conc"] == conc and r.get("ok")]
            ex = sum(1 for r in rs if reft.get(r["prompt"]) == r["text"])
            sp = []
            for r in rs:
                t0, t1 = reft.get(r["prompt"], ""), r["text"]
                if t0 != t1:
                    k = 0
                    while k < min(len(t0), len(t1)) and t0[k] == t1[k]:
                        k += 1
                    sp.append(k)
            print(f"- {lab} (conc {conc}) vs {ref}: {ex}/{len(rs)} identical texts"
                  + (f"; differing ones split at character {sorted(sp)}" if sp else ""))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode"); t = sub.add_parser("ttft"); r = sub.add_parser("report")
    for p in (d, t):
        p.add_argument("--url", required=True); p.add_argument("--label", required=True)
        p.add_argument("--round", type=int, default=1); p.add_argument("--out", required=True)
    d.add_argument("--conc", type=int, default=1); d.add_argument("--gen", type=int, default=256); d.add_argument("--reps", type=int, default=1)
    t.add_argument("--tokens", type=int, default=256); t.add_argument("--model", required=True)
    t.add_argument("--reps", type=int, default=3); t.add_argument("--timeout", type=float, default=1800)
    r.add_argument("jsonl"); r.add_argument("--ours-ref", default="ours-plain"); r.add_argument("--fork-ref", default="fork-plain")
    a = ap.parse_args()
    return {"decode": cmd_decode, "ttft": cmd_ttft, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
