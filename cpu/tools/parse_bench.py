#!/usr/bin/env python3
"""stdin: llama-bench -o csv output or a ternc 'bench:' line -> prints 'PP TG' tok/s (0 when absent)."""
import csv
import re
import sys

s = sys.stdin.read()
pp = tg = 0.0
m = re.search(r"bench: .*?pp\d+ ([\d.]+) tok/s\s+tg\d+ ([\d.]+) tok/s", s)
if m:
    pp, tg = float(m.group(1)), float(m.group(2))
else:
    rows = [r for r in csv.DictReader(l for l in s.splitlines() if l.strip())]
    for r in rows:
        if int(r.get("n_prompt", 0) or 0) > 0 and int(r.get("n_gen", 0) or 0) == 0:
            pp = float(r["avg_ts"])
        if int(r.get("n_gen", 0) or 0) > 0 and int(r.get("n_prompt", 0) or 0) == 0:
            tg = float(r["avg_ts"])
print(f"{pp:.2f} {tg:.2f}")
