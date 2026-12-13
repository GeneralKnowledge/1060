#!/usr/bin/env python3
"""Per-split table from agent_split_probe / wide_split_probe logs (serve_check.tie_report INFO lines), one column set per
log label: where, picks, top-2 gaps on both paths, largest logit difference over shared top-16, class. Then counts and
maxima per label, the distribution of top-2 gaps (smaller side) over all splits, and, when a label has logs from several
rounds (name_<sc>_r<N>.log), a paired view: each split position is listed with the rounds it appeared in under each
label, so run-to-run variability within a setting is visible next to the per-32 vs per-64 difference.
Used by run_scale_ab.sh (per-32 vs per-64 agent scales, same requests, alternating in one session).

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


BUCKETS = [(0, 0.01), (0.01, 0.025), (0.025, 0.05), (0.05, 0.1), (0.1, 1e9)]


def tag(f):
    b = f.split("/")[-1]
    m = re.match(r"([a-z]+)_\d+(?:_r(\d+))?\.log", b)
    return (m.group(1), int(m.group(2) or 1)) if m else (b, 1)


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
              f"largest smaller-side top-2 gap among genuine {mg:.3f}")
        hist = ["%s: %d" % (("<%g" % hi) if lo == 0 else ((">=%g" % lo) if hi > 1 else "%g-%g" % (lo, hi)),
                            sum(lo <= min(r["ga"], r["gb"]) < hi for _, r in rs)) for lo, hi in BUCKETS]
        print(f"{label} top-2 gap distribution (smaller side, all splits): " + ", ".join(hist) + "\n")
    rounds = {lab: sorted({tag(f)[1] for f, _ in rs}) for lab, rs in allr.items()}
    if any(len(v) > 1 for v in rounds.values()):
        seen = {}
        for lab, rs in allr.items():
            for f, r in rs:
                src, rd = tag(f)
                e = seen.setdefault((src, r["where"]), {})
                e.setdefault(lab, []).append((rd, r["kind"][0].upper(), min(r["ga"], r["gb"])))
        labs = list(allr)
        print("### Paired view (rounds each split appeared in; N = near-tie, G = genuine; smaller top-2 gap)\n")
        print("| probe | where | " + " | ".join(f"{l} ({len(rounds[l])} rounds)" for l in labs) + " |")
        print("|---|---|" + "---|" * len(labs))
        stable = {l: 0 for l in labs}
        only = {l: 0 for l in labs}
        for (src, w), e in sorted(seen.items()):
            cells = []
            for l in labs:
                v = sorted(e.get(l, []))
                cells.append(", ".join(f"r{rd} {k} {g:.3f}" for rd, k, g in v) or "-")
                if len({rd for rd, _, _ in v}) == len(rounds[l]):
                    stable[l] += 1
                if v and all(not e.get(o) for o in labs if o != l):
                    only[l] += 1
            print(f"| {src} | {w} | " + " | ".join(cells) + " |")
        both = sum(all(e.get(l) for l in labs) for e in seen.values())
        print(f"\npositions: {len(seen)}; split under every label: {both}; " +
              "; ".join(f"{l}: in all its rounds {stable[l]}, only under {l} {only[l]}" for l in labs) + "\n")


if __name__ == "__main__":
    main()
