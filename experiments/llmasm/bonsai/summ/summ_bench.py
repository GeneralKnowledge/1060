#!/usr/bin/env python3
"""Summarise a long text end to end: one standard run (the whole text in one conversation) vs a split run
(map: K agents each summarise one contiguous part at the same time; reduce: one agent writes the final summary
from the K part summaries). Works against any OpenAI-style server (the PrismML fork's llama-server or our serve.py),
measured from the client side the same way for every server.

    python3 summ_bench.py run --url http://127.0.0.1:8099 --label fork-single --mode single --out runs.jsonl
    python3 summ_bench.py run --url ... --label ours-split8 --mode split --parts 8 --out runs.jsonl
    python3 summ_bench.py report runs.jsonl      # SUMMARY.md (speed + fact checklist) and SUMMARIES.md (the texts)
    python3 summ_bench.py stub --port 8097       # fake server for a harness check without a GPU

Greedy (temperature 0), thinking off, streamed. Same text, same chunks, same prompts and token caps for every
server. Wall time = first request sent -> last token of the final summary. The fact checklist (FACTS) is a rough
automatic coverage score (keyword groups per plot point); the real quality call is a side-by-side reading of
SUMMARIES.md. Standard library only.
"""
import argparse
import http.server
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT = os.path.join(HERE, "little_merchants.txt")

FINAL_TASK = ("Write a summary of the whole story in 350-500 words of plain prose (no headings, no lists). "
              "Cover the main plot events in the order they happen, name the main characters and say who they are, "
              "and end with one sentence on the moral of the story. Only include what the story says.")
SINGLE_PROMPT = "Here is a complete story.\n\n<story>\n{text}\n</story>\n\n" + FINAL_TASK
MAP_PROMPT = ("Here is part {i} of {k} of a story (the parts are consecutive; you only see this one).\n\n<part>\n{text}\n"
              "</part>\n\nSummarise what happens in this part in 60-100 words (3 to 5 sentences) of plain prose: the main "
              "events in order and who is involved (with names). Only include what this part says.")
REDUCE_PROMPT = ("Below are summaries of the {k} consecutive parts of one story, in order. Together they cover the "
                 "whole story.\n\n{parts}\n\nUsing them, write one connected summary in your own words; do not copy the part "
                 "summaries, and give every part its share so the ending is included. " + FINAL_TASK)
SINGLE_MAX, MAP_MAX, REDUCE_MAX = 900, 200, 900

# Plot points of The Little Merchants; a point counts as covered if every group has at least one match.
FACTS = [
    ("setting: Naples / Resina", [r"naples|neapolitan"]),
    ("Piedro, son of a fisherman", [r"piedro"], [r"fisherman"]),
    ("Francisco, son of a gardener", [r"francisco"], [r"gardener"]),
    ("Piedro's father teaches him to be cunning/sharp", [r"cunning|sharp|cheat|deceiv|trick"]),
    ("Francisco shows the bruised melon", [r"melon"]),
    ("Piedro sells stale fish as fresh", [r"fish"], [r"fresh|stale|yesterday|old"]),
    ("Arthur, the English servant", [r"arthur"]),
    ("Piedro's father beats him in the market", [r"beat|thrash|drubb|punish"]),
    ("Francisco gives starving Piedro fruit / speaks for him", [r"grape|fig|fruit"], [r"help|gave|give|share|speak|vouch|pit|compassion|kind"]),
    ("Francisco refuses (or delays) a partnership", [r"partner"]),
    ("sugar-plums with burnt almonds gratis", [r"sugar.?plum|almond|sweets|comfit"]),
    ("Carlo's carpenter's rule shows the false-bottomed measure", [r"carlo"], [r"false bottom|measure|rule"]),
    ("Piedro's bench is broken (bankrupt)", [r"bench|bankrupt"]),
    ("Francisco returns the rule and befriends Carlo", [r"return|gave back|restor"], [r"rule"]),
    ("Francisco learns arithmetic/drawing from Carlo's father", [r"arithmetic|draw|trigonometr|plans"]),
    ("Rosetta's stolen wood, notched stick found at the baker's", [r"rosetta"], [r"wood|faggot|notch|baker|basket"]),
    ("Mr Lee / Signor Camillo / Herculaneum", [r"camillo|herculaneum|\blee\b"]),
    ("Francisco does not open the forbidden books", [r"book"]),
    ("Piedro steals the diamond cross", [r"diamond|cross"]),
    ("Piedro joins a gang of robbers", [r"robber|gang|thie|bandit"]),
    ("Vesuvius erupts; Francisco notices the signs/warns", [r"vesuvius|eruption|volcan"]),
    ("Francisco saves the villa: gunpowder/fireworks in water", [r"gunpowder|firework|rocket"]),
    ("Piedro confesses; robbery foiled; Francisco wounded", [r"confess|wound|stab|foil|caught|arrest"]),
    ("Piedro goes to prison", [r"prison|jail|gaol"]),
    ("Francisco's father gets a new house/land; rewards shared", [r"house|land|reward|portion"]),
    ("moral: honesty pays", [r"honest"]),
]

# Long-context reading check: 20 short questions about the story, asked after the whole text in one prompt.
QA = [
    ("What was Piedro's father's trade?", [r"fisher"]),
    ("What was Francisco's father's trade?", [r"garden"]),
    ("What did Francisco show the customer about the melon he was selling?", [r"bruis"]),
    ("What was the name of the English servant?", [r"arthur"]),
    ("What did Piedro's board promise free with the sugar-plums?", [r"almond"]),
    ("Who exposed Piedro's sugar-plum measure?", [r"carlo"]),
    ("What tool did he use to expose it?", [r"rule"]),
    ("What was wrong with Piedro's measure?", [r"false bottom|quarter|shallow|less|not as deep|three.quarter"]),
    ("What was the name of Carlo's little sister?", [r"rosetta"]),
    ("How did she recognise her piece of wood?", [r"notch"]),
    ("In whose shop was her wood found?", [r"baker"]),
    ("What was the name of the English gentleman Arthur served?", [r"\blee\b"]),
    ("Which artist taught Francisco to draw ancient ornaments?", [r"camillo"]),
    ("Which buried ancient city did Francisco visit to draw?", [r"herculaneum"]),
    ("What did Piedro steal from the lady whose carriage overturned?", [r"diamond"]),
    ("Who was that lady?", [r"flora"]),
    ("What dangerous things did Francisco carry out of the count's villa, and in what?", [r"gunpowder|firework|rocket"], [r"water|bucket"]),
    ("To whom did Piedro confess?", [r"firework"]),
    ("How long was Piedro's prison sentence?", [r"twelve|12|a year|one year"]),
    ("What saint's image did Piedro wear round his neck?", [r"januarius"]),
]
QA_PROMPT = ("Here is a complete story.\n\n<story>\n{text}\n</story>\n\nAnswer each question from the story in a few "
             "words. Number your answers 1 to {n}, one per line.\n\n{qs}")
QA_MAX = 500


def qa_grade(text):
    ans = {}
    for ln in text.splitlines():
        m = re.match(r"\s*\**\s*(\d{1,2})[.):]\**\s*(.*)", ln)
        if m and 1 <= int(m.group(1)) <= len(QA) and int(m.group(1)) not in ans:
            ans[int(m.group(1))] = m.group(2).lower()
    return [bool(i + 1 in ans and all(any(re.search(p, ans[i + 1]) for p in g) for g in groups))
            for i, (q, *groups) in enumerate(QA)]


def load_text():
    with open(TEXT) as f:
        return f.read()


def chunks(text, k):
    """k contiguous parts, split at paragraph breaks, balanced by characters (the same for every server)."""
    paras = [p for p in text.split("\n\n") if p.strip()]
    total = sum(len(p) for p in paras)
    out, cur, acc = [], [], 0
    for p in paras:
        cur.append(p); acc += len(p)
        if len(out) < k - 1 and acc >= total * (len(out) + 1) / k:
            out.append("\n\n".join(cur)); cur = []
    if cur:
        out.append("\n\n".join(cur))
    return out


def body(content, max_tokens):
    return {"model": "x", "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True}


def stream(url, content, max_tokens, role, timeout=3600):
    r = {"role": role, "ok": False, "t0": time.time()}
    try:
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body(content, max_tokens)).encode(),
                                     headers={"Content-Type": "application/json"})
        first = last = None; text = []; usage = None; timings = None; chunks_n = 0; finish = None
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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
                    finish = ch.get("finish_reason") or finish
                    delta = ch.get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        now = time.time(); first = first or now; last = now; text.append(piece); chunks_n += 1
        n = (usage or {}).get("completion_tokens")
        if n is None and timings:
            n = timings.get("predicted_n")
        r.update(ok=first is not None, first=first, last=last, end=time.time(), ttft=(first - r["t0"]) if first else None,
                 n=n or chunks_n, prompt_tokens=(usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n"),
                 text="".join(text), server_timings=timings, finish=finish)
        if first and last and r["n"] > 1 and last > first:
            r["rate"] = (r["n"] - 1) / (last - first)
    except Exception as e:
        r.update(error=repr(e), end=time.time())
    return r


def cmd_run(a):
    text = load_text()
    t0 = time.time(); calls = []
    if a.mode == "single":
        calls.append(stream(a.url, SINGLE_PROMPT.format(text=text), SINGLE_MAX, "single"))
        final = calls[-1]
    elif a.mode == "qa":
        qs = "\n".join(f"{i + 1}. {q[0]}" for i, q in enumerate(QA))
        calls.append(stream(a.url, QA_PROMPT.format(text=text, n=len(QA), qs=qs), QA_MAX, "qa"))
        final = calls[-1]
    else:
        parts = chunks(text, a.parts)
        res = [None] * len(parts)

        def work(i):
            res[i] = stream(a.url, MAP_PROMPT.format(i=i + 1, k=len(parts), text=parts[i]), MAP_MAX, f"map{i + 1}")
        th = [threading.Thread(target=work, args=(i,)) for i in range(len(parts))]
        for t in th:
            t.start()
        for t in th:
            t.join()
        calls.extend(res)
        joined = "\n\n".join(f"Part {i + 1}:\n{r.get('text', '').strip()}" for i, r in enumerate(res))
        calls.append(stream(a.url, REDUCE_PROMPT.format(k=len(parts), parts=joined), REDUCE_MAX, "reduce"))
        final = calls[-1]
    t1 = time.time()
    ok = all(c.get("ok") for c in calls)
    rec = {"label": a.label, "mode": a.mode, "parts": a.parts if a.mode == "split" else 1, "round": a.round, "ok": ok,
           "wall": t1 - t0, "t0": t0, "calls": calls, "final": final.get("text", ""),
           "final_ttft": final.get("ttft"), "final_cut": final.get("finish") == "length"
           or (final.get("n") or 0) >= (SINGLE_MAX if a.mode == "single" else REDUCE_MAX),
           "maps_cut": sum(c.get("finish") == "length" for c in calls[:-1]) if a.mode == "split" else 0, "final_ttft_from_start": (final["first"] - t0) if final.get("first") else None}
    gen = [c for c in calls if c.get("ok")]
    rec["gen_tokens"] = sum(c["n"] for c in gen)
    rec["prompt_tokens"] = sum(c.get("prompt_tokens") or 0 for c in gen)
    if a.mode == "split" and gen:
        maps = [c for c in calls[:-1] if c.get("ok")]
        rec["map_wall"] = max(c["end"] for c in maps) - t0 if maps else None
        f = min(c["first"] for c in maps) if maps else None
        l = max(c["last"] for c in maps) if maps else None
        rec["map_total_rate"] = (sum(c["n"] - 1 for c in maps) / (l - f)) if maps and l > f else None
        rec["map_ttft_med"] = statistics.median([c["ttft"] for c in maps]) if maps else None
        rec["map_ttft_max"] = max(c["ttft"] for c in maps) if maps else None
        rec["map_rate_med"] = statistics.median([c["rate"] for c in maps if "rate" in c]) if maps else None
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    bad = [c.get("error") for c in calls if not c.get("ok")]
    print(f"{a.label} round {a.round}: wall {rec['wall']:.1f} s, final TTFT {rec['final_ttft'] or 0:.1f} s, "
          f"{rec['prompt_tokens']} prompt + {rec['gen_tokens']} generated tokens, final {len(rec['final'].split())} words"
          + (" (FINAL CUT AT THE TOKEN CAP)" if rec["final_cut"] else "") + (f", {rec['maps_cut']} part summaries cut" if rec["maps_cut"] else "")
          + (f"; {len(bad)} FAILED: {bad[:2]}" if bad else ""))
    return 0 if ok else 1


def facts(text):
    t = text.lower(); hit = []
    for name, *groups in FACTS:
        hit.append(all(any(re.search(p, t) for p in g) for g in groups))
    return hit


def cmd_report(a):
    recs = [json.loads(l) for l in open(a.jsonl) if l.strip()]
    labels = []
    for r in recs:
        if r["label"] not in labels:
            labels.append(r["label"])
    med = lambda v: statistics.median(v) if v else None
    fmt = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"
    out = ["## Speed (median over rounds; wall = start -> last token of the final summary)\n",
           "| config | rounds | wall s | final-answer TTFT s | prompt tok | generated tok | gen tok/s over wall | "
           "map: total tok/s, per-agent tok/s, TTFT med/max s | final words | final cut at cap |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for lab in labels:
        rs = [r for r in recs if r["label"] == lab]
        okr = [r for r in rs if r["ok"]]
        w = med([r["wall"] for r in okr]); fin = okr[0] if okr else rs[0]
        mp = "-"
        if fin["mode"] == "split" and okr:
            mp = (f"{fmt(med([r['map_total_rate'] for r in okr if r.get('map_total_rate')]))}, "
                  f"{fmt(med([r['map_rate_med'] for r in okr if r.get('map_rate_med')]))}, "
                  f"{fmt(med([r['map_ttft_med'] for r in okr if r.get('map_ttft_med')]))}/"
                  f"{fmt(med([r['map_ttft_max'] for r in okr if r.get('map_ttft_max')]))}")
        out.append(f"| {lab} | {len(okr)}/{len(rs)} | {fmt(w)} | {fmt(med([r['final_ttft_from_start'] for r in okr if r.get('final_ttft_from_start')]))} | "
                   f"{fin['prompt_tokens']} | {fin['gen_tokens']} | {fmt(fin['gen_tokens'] / w if w else None)} | {mp} | "
                   f"{len(fin['final'].split())} | {'YES' if fin.get('final_cut') else 'no'}{(', ' + str(fin['maps_cut']) + ' parts cut') if fin.get('maps_cut') else ''} |")
    firsts = {lab: next((r for r in recs if r["label"] == lab and r["ok"]), None) for lab in labels}
    flabs = [l for l in labels if not (firsts[l] and firsts[l]["mode"] == "qa")]
    if flabs:
        out += ["\n## Fact checklist (automatic keyword coverage of 26 plot points; read SUMMARIES.md for the real judgement)\n",
                "| plot point | " + " | ".join(flabs) + " |", "|---|" + "---|" * len(flabs)]
        hits = {lab: facts(firsts[lab]["final"]) if firsts[lab] else [False] * len(FACTS) for lab in flabs}
        for i, (name, *_) in enumerate(FACTS):
            out.append(f"| {name} | " + " | ".join("x" if hits[l][i] else "." for l in flabs) + " |")
        out.append("| **covered** | " + " | ".join(f"**{sum(hits[l])}/{len(FACTS)}**" for l in flabs) + " |")
    qlabs = [l for l in labels if firsts[l] and firsts[l]["mode"] == "qa"]
    if qlabs:
        out += ["\n## Reading questions (20 short answers after the whole story in one prompt)\n",
                "| question | " + " | ".join(qlabs) + " |", "|---|" + "---|" * len(qlabs)]
        qh = {l: qa_grade(firsts[l]["final"]) for l in qlabs}
        for i, (q, *_) in enumerate(QA):
            out.append(f"| {i + 1}. {q} | " + " | ".join("x" if qh[l][i] else "." for l in qlabs) + " |")
        out.append("| **correct** | " + " | ".join(f"**{sum(qh[l])}/{len(QA)}**" for l in qlabs) + " |")
    out.append("\n## Same text across rounds (greedy: rounds should repeat)\n")
    for lab in labels:
        rs = [r for r in recs if r["label"] == lab and r["ok"]]
        if len(rs) > 1:
            out.append(f"- {lab}: final summary identical in {sum(r['final'] == rs[0]['final'] for r in rs)}/{len(rs)} rounds")
    with open(os.path.join(a.dir, "SUMMARY.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    s = ["# Final summaries (round 1 of each config)\n"]
    for lab in labels:
        r = firsts[lab]
        if not r:
            continue
        s.append(f"## {lab}\n\n{r['final'].strip()}\n")
        if r["mode"] == "split":
            s.append("<details><summary>part summaries</summary>\n")
            for c in r["calls"][:-1]:
                s.append(f"**{c['role']}**: {c.get('text', '').strip()}\n")
            s.append("</details>\n")
    with open(os.path.join(a.dir, "SUMMARIES.md"), "w") as f:
        f.write("\n".join(s) + "\n")
    print("\n".join(out))
    return 0


def cmd_stub(a):
    """Fake OpenAI server: streams a canned summary word by word (harness check only)."""
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"{}")

        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            msg = b["messages"][0]["content"]
            m = re.search(r"part (\d+) of (\d+)", msg)
            words = (f"In part {m.group(1)} Piedro and Francisco trade in Naples." if m else
                     "Piedro, a fisherman's son, cheats; Francisco, a gardener's son, is honest in Naples. "
                     "Arthur buys fruit. Vesuvius erupts and Francisco carries the gunpowder out. Piedro goes to prison. "
                     "Honesty is the best policy.").split()
            time.sleep(0.05 + len(msg) / 2e6)
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for w in words:
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': w + ' '}}]})}\n\n".encode())
                self.wfile.flush(); time.sleep(0.01)
            u = {"choices": [], "usage": {"completion_tokens": len(words), "prompt_tokens": len(msg) // 4}}
            self.wfile.write(f"data: {json.dumps(u)}\n\ndata: [DONE]\n\n".encode())
    http.server.ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--url", required=True); r.add_argument("--label", required=True)
    r.add_argument("--mode", choices=["single", "split", "qa"], required=True); r.add_argument("--parts", type=int, default=8)
    r.add_argument("--round", type=int, default=1); r.add_argument("--out", required=True)
    p = sp.add_parser("report"); p.add_argument("jsonl"); p.add_argument("--dir", default=None)
    s = sp.add_parser("stub"); s.add_argument("--port", type=int, default=8097)
    c = sp.add_parser("chunks"); c.add_argument("--parts", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "report":
        a.dir = a.dir or os.path.dirname(os.path.abspath(a.jsonl))
        return cmd_report(a)
    if a.cmd == "chunks":
        for i, ch in enumerate(chunks(load_text(), a.parts)):
            print(f"part {i + 1}: {len(ch)} chars, {len(ch.split())} words, starts: {ch[:60]!r}")
        return 0
    return cmd_stub(a)


if __name__ == "__main__":
    sys.exit(main())
