#!/usr/bin/env python3
"""Per-scenario pass/fail matrix and failure kinds from a bench output folder: python3 report.py OUT_DIR"""
import json
import sys
from collections import Counter
from pathlib import Path

d = Path(sys.argv[1])
rows = json.loads((d / "summary.json").read_text())["rows"]
keys = sorted({f"{r['tag']}/{r['mode']}" for r in rows})
by = {(f"{r['tag']}/{r['mode']}", r["id"]): r for r in rows}
ids = list(dict.fromkeys(r["id"] for r in rows))
print("scenario".ljust(26) + "".join(k[-16:].rjust(17) for k in keys))
for i in ids:
    cat = next(r["cat"] for r in rows if r["id"] == i)
    cells = []
    for k in keys:
        r = by.get((k, i))
        cells.append("-" if not r else ("PASS" if r["success"] else f"fail c{r['calls']} b{r['invalid_args'] + r['unknown_tool']}"))
    print(f"{cat[:9]:9s} {i[:16]:16s}" + "".join(c.rjust(17) for c in cells))
print()
for k in keys:
    rs = [r for r in rows if f"{r['tag']}/{r['mode']}" == k]
    kinds = Counter()
    for r in rs:
        if r["success"]:
            continue
        if r["calls"] == 0 and r["cat"] not in ("no_tool",):
            kinds["never called a tool"] += 1
        elif r["invalid_args"] + r["unknown_tool"] >= 3:
            kinds["stuck on invalid arguments"] += 1
        elif r["cat"] == "no_tool" and r["calls"]:
            kinds["called a tool when none was needed"] += 1
        elif r["incorrect_actions"]:
            kinds["incorrect action (duplicate / forbidden / re-denied)"] += 1
        else:
            kinds["other (wrong or incomplete result)"] += 1
    print(f"{k}: " + "; ".join(f"{n} {w}" for w, n in kinds.most_common()))
