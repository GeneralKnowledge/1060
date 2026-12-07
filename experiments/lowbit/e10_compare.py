#!/usr/bin/env python3
"""E10 summary (Markdown on stdout): our engine's hard-set results for the 27B and 9B next to E9 (PrismML fork).
Usage: e10_compare.py OUT_DIR DIR_WITH_e9_27b.jsonl_AND_e9_9b.jsonl"""
import json
import sys
from pathlib import Path

out, ref = Path(sys.argv[1]), Path(sys.argv[2])


def load(p):
    p = Path(p)
    return {r["id"]: r for r in map(json.loads, p.read_text().splitlines()) if r} if p.exists() else {}


runs = {"27B engine (E10)": load(out / "eval_27b.jsonl"), "9B engine (E10)": load(out / "eval_9b.jsonl"),
        "27B fork (E9)": load(ref / "e9_27b.jsonl"), "9B fork (E9)": load(ref / "e9_9b.jsonl")}
ids = list(runs["9B fork (E9)"]) or list(runs["27B engine (E10)"])
is_code = lambda i: "/" not in i   # maths ids are MATH-500 paths, code ids are names


def stats(r):
    m = [x for i, x in r.items() if not is_code(i)]; c = [x for i, x in r.items() if is_code(i)]
    tps = sorted(x["tps"] for x in r.values() if x.get("tps"))
    return (f"{sum(x['ok'] for x in m)}/{len(m)}", f"{sum(x['ok'] for x in c)}/{len(c)}",
            f"{sum(x['ok'] for x in r.values())}/{len(r)}", sum(x.get("finish") == "length" for x in r.values()),
            f"{tps[len(tps) // 2]:.1f}" if tps else "-", sum(x.get("tokens") or 0 for x in r.values()))


print("# E10: hard set on our no-CUDA engine vs E9 on the PrismML fork\n")
print("| run | maths | code | total | 2048-cap hits | median tok/s | tokens |\n|---|---|---|---|---|---|---|")
for k, r in runs.items():
    if r:
        print(f"| {k} | " + " | ".join(map(str, stats(r))) + " |")
a, b = runs["27B engine (E10)"], runs["9B engine (E10)"]
if a and b:
    both = [i for i in a if i in b]
    print(f"\nHead to head on our engine ({len(both)} items both finished): 27B {sum(a[i]['ok'] for i in both)}, "
          f"9B {sum(b[i]['ok'] for i in both)}; 27B only right: {[i for i in both if a[i]['ok'] and not b[i]['ok']]}; "
          f"9B only right: {[i for i in both if b[i]['ok'] and not a[i]['ok']]}")
for eng, fork in (("27B engine (E10)", "27B fork (E9)"), ("9B engine (E10)", "9B fork (E9)")):
    e, f = runs[eng], runs[fork]
    both = [i for i in e if i in f]
    if both:
        same = sum(e[i]["text"] == f[i]["text"] for i in both)
        agree = sum(e[i]["ok"] == f[i]["ok"] for i in both)
        print(f"\n{eng} vs {fork}: {len(both)} common items, identical text on {same}, same right/wrong on {agree}"
              " (the fork used q8_0 KV for the 27B and MTP drafting for the 9B, so text can split at near-ties)")
print("\n| item | " + " | ".join(k for k in runs if runs[k]) + " |\n|---|" + "---|" * sum(1 for k in runs if runs[k]))
for i in ids:
    cells = []
    for k, r in runs.items():
        if not r:
            continue
        x = r.get(i)
        cells.append("-" if x is None else ("ok" if x["ok"] else ("cap" if x.get("finish") == "length" else "wrong"))
                     + f" ({x.get('tokens')})")
    print(f"| {i.replace('test/', '').replace('.json', '')} | " + " | ".join(cells) + " |")
