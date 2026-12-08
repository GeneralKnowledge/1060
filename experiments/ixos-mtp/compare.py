#!/usr/bin/env python3
"""Reads mtp_check.py's JSON lines: per setting, tok/s and draft acceptance; per prompt, whether each MTP
setting's greedy text equals the plain run's (it should: greedy MTP only changes speed)."""
import json, sys
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(dict)
for r in rows: by[r["label"]][r["prompt"]] = r
base = by.get("plain", {})
print("setting   prompt  tokens  tok/s   drafts  accepted  same text as plain")
for label, prompts in by.items():
    for name, r in prompts.items():
        same = "-" if label == "plain" else ("yes" if base.get(name, {}).get("text") == r["text"] else "NO")
        print(f"{label:9} {name:7} {r['predicted_n']!s:6}  {r['predicted_per_second'] or 0:6.2f}  {r['draft_n']!s:6}  {r['draft_n_accepted']!s:8}  {same}")
for label, prompts in by.items():
    tps = [r["predicted_per_second"] or 0 for r in prompts.values()]
    dn = sum(r["draft_n"] or 0 for r in prompts.values()); da = sum(r["draft_n_accepted"] or 0 for r in prompts.values())
    print(f"SUMMARY {label}: mean {sum(tps) / len(tps):.2f} tok/s, acceptance {da}/{dn}" + (f" = {100 * da / dn:.0f}%" if dn else ""))
