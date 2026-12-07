#!/usr/bin/env python3
"""E11 summary (Markdown on stdout): stock Qwen3.5-9B on stock llama.cpp vs Bonsai-2-9B on our engine.
Reads OUT/SPEED.md (table_bench report), OUT/eval_{easy,hard}_{qwen,bonsai}.jsonl (eval_tasks.py rows).
Usage: qwen_vs_bonsai.py OUT_DIR"""
import json
import math
import sys
from pathlib import Path

out = Path(sys.argv[1])
quant = (out / "qwen_quant.txt").read_text().strip() if (out / "qwen_quant.txt").exists() else "?"


def load(p):
    return {r["id"]: r for r in map(json.loads, p.read_text().splitlines()) if r} if p.exists() else {}


def mark(x):
    if x is None:
        return "-"
    return "ok" if x["ok"] else ("cap" if x.get("finish") == "length" else "wrong")


def sign_p(a, b):   # two-sided exact sign test on discordant items
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


print(f"# E11: Qwen3.5-9B {quant} (stock llama.cpp) vs Bonsai-2-9B Q2_0 (our no-CUDA engine)\n")
if (out / "SPEED.md").exists():
    print("## Speed (client-side, same requests; qwen-stock = stock llama-server, ours-plain = no MTP, ours-mtp = daily setup)\n")
    print((out / "SPEED.md").read_text().split("## Same outputs?")[0])
if (out / "llama_bench_qwen.md").exists():
    print("llama-bench, Qwen (no HTTP):\n")
    print((out / "llama_bench_qwen.md").read_text())

print("## Quality (greedy, thinking off, same prompts and caps for both)\n")
print("| set | Qwen | Bonsai | cap hits Q/B | median tok/s Q/B | Qwen right, Bonsai wrong | Bonsai right, Qwen wrong | sign test p |")
print("|---|---|---|---|---|---|---|---|")
detail = []
for part, cap in (("easy", 512), ("hard", 2048)):
    q, b = load(out / f"eval_{part}_qwen.jsonl"), load(out / f"eval_{part}_bonsai.jsonl")
    if not q and not b:
        continue
    ids = list(q) or list(b)
    both = [i for i in ids if i in q and i in b]
    groups = {}
    for i in ids:
        g = "code" if i.startswith("code") or "/" not in i and not i.startswith("gsm8k") else "maths"
        groups.setdefault(g, []).append(i)
    for g, gi in groups.items():
        qs = sum(q[i]["ok"] for i in gi if i in q); bs = sum(b[i]["ok"] for i in gi if i in b)
        qn = sum(1 for i in gi if i in q); bn = sum(1 for i in gi if i in b)
        qo = [i for i in gi if i in both and q[i]["ok"] and not b[i]["ok"]]
        bo = [i for i in gi if i in both and b[i]["ok"] and not q[i]["ok"]]
        cq = sum(q[i].get("finish") == "length" for i in gi if i in q); cb = sum(b[i].get("finish") == "length" for i in gi if i in b)
        tq = sorted(q[i]["tps"] for i in gi if i in q and q[i].get("tps")); tb = sorted(b[i]["tps"] for i in gi if i in b and b[i].get("tps"))
        med = lambda t: f"{t[len(t) // 2]:.1f}" if t else "-"
        short = lambda l: ", ".join(f"{i.replace('test/', '').replace('.json', '')} ({mark(b[i]) if i in qo else mark(q[i])})" for i in l) or "none"
        print(f"| {part} {g} ({cap} cap) | {qs}/{qn} | {bs}/{bn} | {cq}/{cb} | {med(tq)}/{med(tb)} | {len(qo)}: {short(qo)} | "
              f"{len(bo)}: {short(bo)} | {sign_p(len(qo), len(bo)):.2f} |")
    same = sum(q[i]["ok"] == b[i]["ok"] for i in both)
    detail.append(f"\n- {part}: {len(both)} items run on both, same right/wrong on {same}")
    detail.append(f"\n### {part} set, per item (tokens in brackets; cap = hit the {cap}-token cap)\n")
    detail.append("| item | Qwen | Bonsai |\n|---|---|---|")
    for i in ids:
        flag = " **<-**" if i in both and q[i]["ok"] != b[i]["ok"] else ""
        detail.append(f"| {i.replace('test/', '').replace('.json', '')}{flag} | "
                      + " | ".join("-" if r.get(i) is None else f"{mark(r[i])} ({r[i].get('tokens')})" for r in (q, b)) + " |")
print("\nIn the two difference columns, the bracket gives what the losing model did (wrong answer or cap hit).\n")
print("\n".join(detail))
