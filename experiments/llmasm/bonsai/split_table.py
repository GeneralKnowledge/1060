#!/usr/bin/env python3
"""Per-split table from agent_split_probe / wide_split_probe logs (serve_check.tie_report INFO lines), one column set per
log label: where, picks, top-2 gaps on both paths, largest logit difference over shared top-16, class. Then counts and
maxima per label. Used by run_scale_ab.sh (per-32 vs per-64 agent scales, same requests, same session).

    python3 split_table.py per32=a.log,b.log per64=c.log,d.log
"""
import re
import sys

INFO = re.compile(r"INFO (.+?): (.+?) picks (\d+) \(gap ([-\d.]+) to (\d+)\), (.+?) picks (\d+) \(gap ([-\d.]+) to (\d+)\); "
                  r"largest logit difference over (\d+) shared top-16 candidates ([-\d.na]+)")


def rows(path):
    out, pend = [], None
    for ln in open(path, errors="replace"):
        m = INFO.match(ln.strip())
        if m:
            pend = dict(where=m.group(1), a=m.group(3), ga=float(m.group(4)), b=m.group(7), gb=float(m.group(8)), d=float(m.group(11)))
            continue
        if pend and (ln.startswith("SPLIT width") or ln.startswith("INFO prompt")) and ("near-tie" in ln or "GENUINE" in ln):
            pend["kind"] = "near-tie" if "near-tie" in ln else "genuine"
            out.append(pend)
            pend = None
    return out


def main():
    allr = {}
    for arg in sys.argv[1:]:
        label, files = arg.split("=", 1)
        allr[label] = [(f, r) for f in files.split(",") for r in rows(f)]
    for label, rs in allr.items():
        print(f"### {label}\n")
        print("| log | where | picks (alone / batch) | top-2 gap alone | top-2 gap batch | max logit diff | class |")
        print("|---|---|---|---|---|---|---|")
        for f, r in rs:
            print(f"| {f.split('/')[-1]} | {r['where']} | {r['a']} / {r['b']} | {r['ga']:.3f} | {r['gb']:.3f} | {r['d']:.3f} | {r['kind']} |")
        nt = sum(r["kind"] == "near-tie" for _, r in rs)
        g = [r for _, r in rs if r["kind"] == "genuine"]
        md = max((r["d"] for _, r in rs), default=0)
        mg = max((min(r["ga"], r["gb"]) for r in g), default=0)
        print(f"\n{label}: {len(rs)} splits, {nt} near-tie, {len(g)} genuine; max logit diff {md:.3f}; "
              f"largest smaller-side top-2 gap among genuine {mg:.3f}\n")


if __name__ == "__main__":
    main()
