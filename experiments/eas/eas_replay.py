#!/usr/bin/env python3
"""Replay an EAS request trace (run_sim.py --trace) against a running serve.py, in real time, and measure what the
entity's people would feel and what its own work achieved.

    # on the laptop, engine already running in agent mode (e.g. serve.py --agents 8 ... --port 8099):
    python3 eas_replay.py --trace traces/hungry-4x-seed1.jsonl --window busiest --minutes 10 --out fifo.json
    python3 eas_replay.py --compare fifo.json bgprio.json

Each trace line is one scheduler request: t, conversation, cls, rank, priority, deadline_ms, pausable, ctx, new,
max_tokens. The client keeps one message history per conversation, so the engine's slot reuse (longest common
prefix) sees the same continuations the simulation modelled: the first request of a conversation carries `ctx`
tokens of history (a rebuild), later ones add `new` tokens. Prompts are filler text that asks for a long numbered
list, so generations run close to max_tokens (serve.py has no ignore_eos); the real completion length is recorded.

The EAS fields (activity/1.0 request metadata: request_id, activity_id, priority, class, rank, deadline_ms, pausable,
conversation; plus serve.py's keep) are sent in every request.
serve.py honours them with --agent-policy (scheduler step 3, branch qzjcry 0532f1b) and ignores them without it. So:
baseline = serve.py with the engine configuration unchanged and no --agent-policy; EAS = the same configuration plus
--agent-policy. Arrivals are identical in both runs (same trace, same window). run_eas_replay.sh does both.
Requests of one conversation are served in arrival order (one at a time), so histories never interleave; TTFT is
measured from arrival. Requests still running `--drain` seconds after the window are reported as unfinished.
"""
import argparse
import json
import re
import statistics as st
import sys
import threading
import time
import urllib.error
import urllib.request

WORDS = ("river stone lantern copper meadow signal harbor ember quiet orbit maple violet thunder cedar pixel "
         "glacier canyon falcon velvet compass").split()


TOK_PER_WORD = [1.0]     # calibrated against the server's /tokenize at start
MAX_PROMPT = [7000]      # tokens of history + reply a request may use (below --agent-ctx)


def filler(n, seed):
    """About n tokens of filler (word count scaled by the calibrated tokens-per-word of the engine's tokenizer)."""
    words = max(1, int(round(n / TOK_PER_WORD[0])))
    return " ".join(WORDS[(seed * 7 + i * 3) % len(WORDS)] for i in range(words))


def calibrate(url):
    base = url.split("/v1/")[0]
    text = " ".join(WORDS[(i * 3) % len(WORDS)] for i in range(400))
    try:
        req = urllib.request.Request(base + "/tokenize", data=json.dumps({"content": text}).encode(),
                                     headers={"Content-Type": "application/json"})
        n = len(json.load(urllib.request.urlopen(req, timeout=30))["tokens"])
        TOK_PER_WORD[0] = n / 400
    except Exception as e:      # noqa: BLE001
        print(f"tokenize calibration failed ({e}); assuming 1 token per word", file=sys.stderr)
    print(f"{TOK_PER_WORD[0]:.2f} tokens per filler word", file=sys.stderr)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


class Conv:
    def __init__(self, key):
        self.key = key
        self.msgs = [{"role": "system", "content": f"You are a community member's notebook for #{key}."}]
        self.cv = threading.Condition()
        self.issued = 0
        self.serving = 0
        self.n = 0
        self.trimmed = 0


def one(url, conv, rq, t0, results, model, timeout):
    """One request. Requests of the same conversation run one after another, in arrival order (a ticket per
    conversation), so every prompt extends the previous reply exactly as the entity's would and histories are never
    committed out of order. Waiting for the earlier request counts in TTFT, as a person would feel it."""
    arrive = t0 + rq["t_rel"]
    r = dict(cls=rq["cls"], priority=rq["priority"], conversation=rq["conversation"], t=rq["t"])
    with conv.cv:
        ticket = conv.issued
        conv.issued += 1
        while conv.serving != ticket:
            conv.cv.wait()
    try:
        conv.n += 1
        first = conv.n == 1
        # one message can't be trimmed by the window below: cap it (10% margin on the calibrated estimate)
        want = (rq["ctx"] if first else 0) + rq["new"]
        cap = int(0.9 * (MAX_PROMPT[0] - rq["max_tokens"])) - 64
        if want > cap:
            r["capped"] = want - cap
            want = cap
        if rq.get("fresh"):
            # a fresh prompt each call (the shared-chat resident): the same persona prefix per conversation (the
            # engine reuses it by common prefix), then this call's room state and task; nothing accumulates
            persona = filler(min(rq["ctx"], cap // 2), 1000 + sum(map(ord, rq["conversation"])))
            new = filler(max(1, min(rq["new"], cap - rq["ctx"])), conv.n)
            msgs = [{"role": "system", "content": persona},
                    {"role": "user", "content": new + "\nWrite a long numbered list of short notes."}]
        else:
            text = filler(want, conv.n)
            conv.msgs.append({"role": "user", "content": text + "\nWrite a long numbered list of short notes."})
            # sliding window (the simulation's CTX_CAP): drop the oldest turns once the history would not fit; this
            # breaks the common prefix, so the engine rebuilds, as it would in the real entity
            est = lambda m: len(m["content"].split()) * TOK_PER_WORD[0] + 8
            while len(conv.msgs) > 2 and sum(est(m) for m in conv.msgs) + rq["max_tokens"] > MAX_PROMPT[0]:
                del conv.msgs[1]
                conv.trimmed += 1
            msgs = list(conv.msgs)
        # activity/1.0 ids: req_ / act_ followed by 4-80 of [A-Za-z0-9_-]
        tag = re.sub(r"[^A-Za-z0-9_-]", "-", f"{rq['conversation']}-{conv.n}-{int(rq['t'] * 1000)}")[:70]
        rid, aid = f"req_eas_{tag}", f"act_eas_{tag}"
        body = {"model": model, "messages": msgs, "max_tokens": rq.get("out") or rq["max_tokens"], "stream": True,
                "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
                # EAS request fields (activity.py to_request); honoured by serve.py --agent-policy, ignored without
                "priority": rq["priority"], "class": rq["cls"], "rank": int(max(0, min(9, round(rq["rank"])))), "deadline_ms": rq["deadline_ms"],
                "pausable": rq["pausable"], "conversation": rq["conversation"], "request_id": rid, "activity_id": aid,
                # one-shot states (research, consolidation) are not worth keeping once finished
                "keep": rq["cls"] not in ("research", "consolidate")}
        sent = time.time()
        r.update(first=first, request_id=rid, queue_wait=sent - arrive)
        out = []
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as f:
                for ln in f:
                    ln = ln.decode().strip()
                    if not ln.startswith("data:") or ln == "data: [DONE]":
                        continue
                    d = json.loads(ln[5:])
                    ch = (d.get("choices") or [{}])[0]
                    if ch.get("finish_reason"):
                        r["finish"] = ch["finish_reason"]
                        if d.get("error"):
                            r["error"] = str(d["error"].get("message") or d["error"])[:200]
                    dl = ch.get("delta") or {}
                    piece = dl.get("content") or dl.get("reasoning_content")
                    if piece:
                        if "ttft" not in r:
                            r["ttft"] = time.time() - arrive          # from arrival (includes waiting)
                            r["ttft_send"] = time.time() - sent       # from the HTTP request
                        out.append(piece)
                    if d.get("usage"):
                        r["prompt_tokens"] = d["usage"].get("prompt_tokens")
                        r["completion_tokens"] = d["usage"].get("completion_tokens")
            r["total"] = time.time() - arrive
            # serve.py ends a stream that fails after its 200 header with finish_reason "error"; no finish = cut off
            r["ok"] = r.get("finish") not in (None, "error")
            if not r["ok"] and "error" not in r:
                r["error"] = "stream ended without finish_reason"
        except urllib.error.HTTPError as e:
            r["ok"] = False
            r["error"] = f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}"
        except Exception as e:      # noqa: BLE001  (record and go on: one failed request must not stop the replay)
            r["ok"] = False
            r["error"] = str(e)[:200]
        if not rq.get("fresh"):
            conv.msgs.append({"role": "assistant", "content": "".join(out)})
    finally:
        with conv.cv:
            conv.serving += 1
            conv.cv.notify_all()
        results.append(r)


def summary(res, wall):
    rows = []
    for name, sel in (("interactive", lambda r: r["priority"] == "interactive"),
                      ("direct", lambda r: r["cls"] == "direct"),
                      ("background", lambda r: r["priority"] == "background"),
                      ("research", lambda r: r["cls"] == "research")):
        xs = [r for r in res if sel(r) and r.get("ok")]
        if not xs:
            continue
        tt = [r["ttft"] for r in xs if "ttft" in r]
        tot = [r["total"] for r in xs]
        gen = sum(r.get("completion_tokens") or 0 for r in xs)
        rows.append(dict(group=name, n=len(xs), ttft_p50=pct(tt, 0.5), ttft_p95=pct(tt, 0.95),
                         total_p50=pct(tot, 0.5), total_p95=pct(tot, 0.95), gen_tokens=gen, gen_tok_s=gen / wall))
    return rows


def _unfinished(win, results):
    done = {}
    for r in results:
        done[r["cls"]] = done.get(r["cls"], 0) + 1
    want = {}
    for rq in win:
        want[rq["cls"]] = want.get(rq["cls"], 0) + 1
    return {k: v - done.get(k, 0) for k, v in want.items() if v - done.get(k, 0)}


def show(rows, label=""):
    print(f"\n{label}\n| group | n | TTFT from arrival p50 / p95 s | total p50 / p95 s | tokens generated | tok/s over the window |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['group']} | {r['n']} | {r['ttft_p50']:.2f} / {r['ttft_p95']:.2f} | {r['total_p50']:.1f} / "
              f"{r['total_p95']:.1f} | {r['gen_tokens']} | {r['gen_tok_s']:.1f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace")
    ap.add_argument("--url", default="http://127.0.0.1:8099/v1/chat/completions")
    ap.add_argument("--model", default="bonsai")
    ap.add_argument("--window", default="busiest", help="'busiest' or a start time in trace seconds")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--speed", type=float, default=1.0, help="arrival time compression (1 = real time)")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-prompt", type=int, default=7000, help="history cap in tokens (keep below --agent-ctx)")
    ap.add_argument("--drain", type=float, default=600, help="seconds to wait for stragglers after the window")
    ap.add_argument("--request-timeout", type=float, default=1800)
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    a = ap.parse_args()
    if a.compare:
        for p in a.compare:
            d = json.load(open(p))
            show(d["summary"], f"{p} ({d['label']}); unfinished {d.get('unfinished', 0)} {d.get('unfinished_by_class', {})}")
        return
    rs = [json.loads(ln) for ln in open(a.trace) if ln.strip()]
    span = a.minutes * 60
    if a.window == "busiest":
        start = max(range(0, int(max(r["t"] for r in rs)), 30), key=lambda s: sum(1 for r in rs if s <= r["t"] < s + span))
    else:
        start = float(a.window)
    win = [dict(r, t_rel=(r["t"] - start) / a.speed) for r in rs if start <= r["t"] < start + span]
    print(f"window {start:.0f}-{start + span:.0f} s of the trace: {len(win)} requests", file=sys.stderr)
    MAX_PROMPT[0] = a.max_prompt
    calibrate(a.url)
    convs, results, threads = {}, [], []
    t0 = time.time()
    for rq in win:
        d = t0 + rq["t_rel"] - time.time()
        if d > 0:
            time.sleep(d)
        c = convs.setdefault(rq["conversation"], Conv(rq["conversation"]))
        th = threading.Thread(target=one, args=(a.url, c, rq, t0, results, a.model, a.request_timeout), daemon=True)
        th.start()
        threads.append(th)
    end = time.time() + a.drain
    for th in threads:
        th.join(max(0.0, end - time.time()))
    wall = time.time() - t0
    unfinished = sum(1 for th in threads if th.is_alive())
    if unfinished:
        print(f"{unfinished} requests had not finished {a.drain:.0f} s after the window (counted as starved)",
              file=sys.stderr)
    rows = summary(results, wall)
    show(rows, f"replay of {len(win)} requests, wall {wall:.0f} s, failed {sum(1 for r in results if not r['ok'])}, capped {sum(1 for r in results if r.get('capped'))}, "
               f"unfinished {unfinished}")
    if a.out:
        json.dump(dict(label=a.trace + f" @{start:.0f}+{span:.0f}s", wall=wall, summary=rows, unfinished=unfinished,
                       unfinished_by_class=_unfinished(win, results), requests=list(results)),
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
