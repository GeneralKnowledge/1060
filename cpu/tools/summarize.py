#!/usr/bin/env python3
"""summarize.py RUN_DIR -> SUMMARY.md on stdout (CPU track experiment 1)."""
import csv
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])


def read(name):
    p = d / name
    return p.read_text() if p.exists() else ""


def tsv(name):
    t = read(name)
    return list(csv.DictReader(t.splitlines(), delimiter="\t")) if t else []


out = [f"# CPU track, experiment 1: {d.name}", "", "## Hardware", "```", read("hw.txt").strip(), "```", "",
       "Kernel exactness: " + read("kcheck.txt").strip(), "", "## Memory read bandwidth (kbench bw)", "```",
       read("bw.txt").strip(), "```", ""]
sp = tsv("speed.tsv")
if sp:
    out += ["## Speed, pp128 / tg64 (median of rounds, engines interleaved)", "",
            "| engine | weights | prompt tok/s | decode tok/s | rounds | temp start-end C |", "|---|---|---|---|---|---|"]
    wt = {"up_q2": "Q2_0 g64 (stock llama.cpp)", "fork_pq2": "PQ2_0 (Prism fork)", "fork_ptq1": "PTQ1_0 (Prism fork)",
          "ternc_q2t": "Q2T 2.125 bpw (ours)", "ternc_t1": "T1 1.75 bpw (ours)"}
    for e in dict.fromkeys(r["engine"] for r in sp):
        rs = [r for r in sp if r["engine"] == e]
        pp = statistics.median(float(r["pp"]) for r in rs)
        tg = statistics.median(float(r["tg"]) for r in rs)
        temps = f"{min(int(r['temp_start']) for r in rs)}-{max(int(r['temp_end']) for r in rs)}"
        out.append(f"| {e} | {wt.get(e, '')} | {pp:.1f} | {tg:.1f} | {len(rs)} | {temps} |")
    out.append("")
sw = tsv("sweep.tsv")
if sw:
    th = sorted({int(r["threads"]) for r in sw})
    out += ["## Decode (tg32) by threads", "", "| engine | " + " | ".join(f"{t} thr" for t in th) + " |",
            "|---|" + "---|" * len(th)]
    for e in dict.fromkeys(r["engine"] for r in sw):
        v = {int(r["threads"]): r["tg32"] for r in sw if r["engine"] == e}
        out.append(f"| {e} | " + " | ".join(v.get(t, "") for t in th) + " |")
    out.append("")
ld = read("load.tsv")
if ld:
    out += ["## Load + 1 token (warm page cache): wall s, peak RSS MiB", "```", ld.strip(), "```", ""]
ev = read("eval/EVAL.md")
if ev:
    out += ["## Quality (greedy, thinking off) and token identity vs the fork", "", ev.strip(), ""]
mv = read("mv.txt")
if mv:
    out += ["## Kernel throughput (kbench mv)", "```", mv.strip(), "```", ""]
tc = tsv("temps.csv") if False else [l.split(",") for l in read("temps.csv").splitlines() if l.count(",") == 3]
if tc:
    out += ["## CPU temperature by phase (max C / mean MHz)", "", "| phase | max C | mean MHz | samples |", "|---|---|---|---|"]
    for ph in dict.fromkeys(r[1] for r in tc):
        rs = [r for r in tc if r[1] == ph]
        t = [int(r[2]) for r in rs if r[2].isdigit()]
        m = [int(r[3]) for r in rs if r[3].isdigit()]
        out.append(f"| {ph} | {max(t) if t else '?'} | {int(statistics.mean(m)) if m else '?'} | {len(rs)} |")
fails = [l for l in read("log.txt").splitlines() if "FAIL" in l]
out += ["", "Failures: " + ("; ".join(fails) if fails else "none")]
print("\n".join(out))
