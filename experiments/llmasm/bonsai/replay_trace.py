#!/usr/bin/env python3
"""Replay a serve.py engine trace (BONSAI_SERVE_TRACE=<file>) into a fresh bonsai_serve, and classify every
place where a cached request and the cold request after it (cache_prompt false = RESET + same prompt) give
different ids: exact repro first, then the pair again in host-picked greedy mode (S) so both paths' top logits
at the first differing token can go through serve_check's near-tie rule (exact / near-tie / genuine).

    python3 replay_trace.py --model 9B-Q2_0.gguf --mtp 9B-MTP.gguf --ctx 32768 --trace serve_trace.txt

Stops at the first STOP (a streaming client's disconnect, sent at a timing-dependent moment).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve_check as sc   # noqa: E402


def parse(path):
    lines = open(path).read().split("\n")
    if "#START" in lines:
        lines = lines[lines.index("#START") + 1:]
    if "#START" in lines:   # an engine restart: replay only up to it
        lines = lines[:lines.index("#START")]
    reqs, cur = [], None
    for ln in lines:
        if not ln:
            continue
        w = ln.split()[0]
        if w in ("RESET", "SEQ") and (cur is None or "gen" in cur):
            cur = {"reset": False, "replies": []}
            reqs.append(cur)
        if w == "RESET":
            cur["reset"] = True
        elif w == "SEQ":
            cur["seq"] = ln
        elif w == "GEN":
            cur["gen"] = ln
        elif w in ("P", "X", "STOP"):
            cur["replies"].append(ln)
        elif w == "QUIT":
            break
    return reqs


def run(e, rq, greedy_s=False):
    """one request; returns ids and, with greedy_s, the candidates each id was picked from"""
    if rq["reset"]:
        e.tx("RESET"); e.rd()
    e.tx(rq["seq"])
    r = e.rd().split()
    assert r[0] == "OK", r
    g = rq["gen"].split()
    if greedy_s:
        g[1] = "S"
    e.tx(" ".join(g))
    ids, cands_of, replies = [], [], list(rq["replies"])
    while True:
        ln = e.rd()
        if ln.startswith("T"):
            ids += [int(x) for x in ln.split()[1:]]
            cands_of += [None] * (len(ln.split()) - 1)
        elif ln.startswith("S"):
            drafts = [int(x) for x in ln.split()[2:]]
            cands = []
            while True:
                k = e.rd()
                if k == "E":
                    break
                cands.append(dict((int(a), float(b)) for a, b in (p.split(":") for p in k.split()[2:])))
            if greedy_s:
                picks = []
                for c in range(len(cands)):
                    t = max(cands[c], key=cands[c].get)
                    picks.append(t)
                    cands_of.append(cands[c])
                    if c + 1 >= len(cands) or t != drafts[c]:
                        break
                ids += picks
                e.tx("P %d %s" % (len(picks), " ".join(map(str, picks))))
            else:
                rep = replies.pop(0)
                if rep.split()[0] == "P":   # W (resend with every candidate) and X (end) are replayed as they are
                    ids += [int(x) for x in rep.split()[2:]]
                    cands_of += [None] * int(rep.split()[1])
                e.tx(rep)
        elif ln.startswith("DONE"):
            return ids, cands_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--nd", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--trace", required=True)
    a = ap.parse_args()
    reqs = parse(a.trace)
    stop = next((i for i, r in enumerate(reqs) if "STOP" in r["replies"] or "gen" not in r), len(reqs))
    reqs = reqs[:stop]
    print(f"INFO trace: {len(reqs)} requests replayed (up to the first STOP)", flush=True)
    e = sc.Eng(a)
    out = [run(e, r)[0] for r in reqs]
    e.tx("QUIT"); e.p.wait(timeout=60)
    pairs = [i for i in range(len(reqs) - 1) if not reqs[i]["reset"] and reqs[i + 1]["reset"]
             and reqs[i]["seq"].split()[3] == reqs[i + 1]["seq"].split()[3] and reqs[i]["gen"].split()[1] == "G"]
    bad = [i for i in pairs if out[i] != out[i + 1]]
    print(f"INFO replay: {len(pairs)} cached-vs-cold pairs, {len(bad)} differ" +
          (": " + ", ".join(f"request {i} ({reqs[i]['seq'].split()[1]} prompt tokens, identical for {sc.same(out[i], out[i + 1])[0]})" for i in bad) if bad else ""), flush=True)
    res = [len(pairs) - len(bad), 0, 0]
    for i in bad:
        e = sc.Eng(a)
        for r in reqs[:i]:
            run(e, r)
        w, cw = run(e, reqs[i], greedy_s=True)
        c, cc = run(e, reqs[i + 1], greedy_s=True)
        e.tx("QUIT"); e.p.wait(timeout=60)
        n, eq = sc.same(w, c)
        if eq:
            print(f"INFO request {i}: in host-picked greedy mode the cached and cold ids are identical ({len(w)}): no split to classify", flush=True)
            res[0] += 1
            continue
        tie = sc.tie_report(f"request {i} (cached vs cold), first difference at generated token {n}", cw[n], cc[n], la="cached", lb="cold")
        res[1 if tie else 2] += 1
    print(f"INFO REPLAY SUMMARY: {res[0]} exact, {res[1]} near-tie splits, {res[2]} genuine disagreements over {len(pairs)} cached-vs-cold pairs", flush=True)
    print(("PASS" if res[2] == 0 else "FAIL") + " replayed cached requests = cold requests (or a near-tie)", flush=True)
    sys.exit(0 if res[2] == 0 else 1)


if __name__ == "__main__":
    main()
