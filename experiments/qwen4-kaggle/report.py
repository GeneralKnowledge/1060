#!/usr/bin/env python3
"""REPORT.md for the Qwen4-35B-A3B Kaggle run: reads the <tag>.json files bench.py wrote.  usage: report.py DIR"""
import json
import sys
from pathlib import Path

W = Path(sys.argv[1])
runs = [json.loads(p.read_text()) for p in sorted(W.glob("*.json")) if p.name != "hf_tree.json"]
runs = [r for r in runs if "tag" in r]
ver = (W / "llama_version.txt").read_text().splitlines()[0] if (W / "llama_version.txt").exists() else "?"
NAMES = {"iq2": "UD-IQ2_XXS, 1 T4", "q4_k_xl": "UD-Q4_K_XL, 2 T4", "iq4_xs": "UD-IQ4_XS, 2 T4", "q3_k_xl": "UD-Q3_K_XL, 2 T4"}


def name(t):
    base = t[:-4] if t.endswith("_mtp") else t
    return NAMES.get(base, base) + (" + MTP 2" if t.endswith("_mtp") else "")


def med(xs):
    xs = sorted(x for x in xs if x)
    return xs[len(xs) // 2] if xs else None


def f(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


print(f"# Qwen4-35B-A3B on Kaggle 2x T4 (stock llama.cpp CUDA)\n\nllama.cpp: {ver}. Engram table on CPU "
      "(`-ot per_layer_token_embd=CPU`). Greedy, thinking off.\n")
print("## Speed and memory\n")
print("| config | status | load s | VRAM after load MiB (per GPU) | peak VRAM | peak RSS MiB | decode tok/s (median of 3 x 256) | MTP accept | prompt tok/s ~0.5K / 4K / 16K |")
print("|---|---|---|---|---|---|---|---|---|")
for r in runs:
    dec = r.get("decode", [])
    acc = [d["draft_accepted"] / d["draft_n"] for d in dec if d.get("draft_n")]
    pr = " / ".join(f"{f(p.get('prompt_tps'), 0)} ({p.get('prompt_n') or '?'})" if "prompt_tps" in p else "err" for p in r.get("prompt", [])) or "-"
    st = "ok" if r.get("ok") else "FAIL: " + str(r.get("error", "?"))[:80]
    print(f"| {name(r['tag'])} | {st} | {f(r.get('load_s'))} | {r.get('vram_after_load_mib', '-')} | {r.get('vram_peak_mib', '-')} | "
          f"{r.get('rss_peak_mib', '-')} | {f(med([d.get('tps') for d in dec]))} | {f(sum(acc) / len(acc) * 100, 0) + '%' if acc else '-'} | {pr} |")

print("\n## Quality (same sets and grader as the 1060 lab's E-series)\n")
print("| config | GSM8K 50 (512 cap) | code 10 | MATH-500 L4-5 30 (2048 cap) | cap hits easy/hard | median tok/s easy/hard |")
print("|---|---|---|---|---|---|")
for r in runs:
    e, h = r.get("easy", {}), r.get("hard", {})
    if not e and not h:
        continue
    print(f"| {name(r['tag'])} | {e.get('math_correct', '-')}/{e.get('math_n', '-')} | {e.get('code_pass', '-')}/{e.get('code_n', '-')} | "
          f"{h.get('math_correct', '-')}/{h.get('math_n', '-')} | {e.get('cap_hits', '-')}/{h.get('cap_hits', '-')} | "
          f"{f(e.get('median_tps'))}/{f(h.get('median_tps'))} |")
print("\nReference (earlier runs, not this one): Bonsai-2-9B Q2_0 GSM8K 46/50, code 10/10, MATH-500 21/30 (1060); "
      "our no-CUDA engine on one T4: 9B 82.8 tok/s, 27B 26.8 tok/s.\n")

# MTP must not change greedy output
for r in runs:
    if r["tag"].endswith("_mtp"):
        base = next((b for b in runs if b["tag"] == r["tag"][:-4]), None)
        if base and base.get("decode") and r.get("decode"):
            same = sum(a.get("text") == b.get("text") for a, b in zip(base["decode"], r["decode"]))
            print(f"- {name(r['tag'])}: decode texts identical to plain on {same}/{len(r['decode'])} prompts")
        for part in ("easy",):
            pa, pb = W / f"{r['tag'][:-4]}_eval_{part}.jsonl", W / f"{r['tag']}_eval_{part}.jsonl"
            if pa.exists() and pb.exists():
                A = {x["id"]: x for x in map(json.loads, pa.read_text().splitlines())}
                B = {x["id"]: x for x in map(json.loads, pb.read_text().splitlines())}
                both = [i for i in A if i in B]
                print(f"- {name(r['tag'])}: {part} texts identical on {sum(A[i]['text'] == B[i]['text'] for i in both)}/{len(both)}, "
                      f"right/wrong identical on {sum(A[i]['ok'] == B[i]['ok'] for i in both)}/{len(both)}")

print("\n## Sanity prompts\n")
for r in runs:
    for s in r.get("sanity", []):
        print(f"**{name(r['tag'])}** - {s['prompt']}\n\n> " + (s["text"].strip()[:600] or "(empty)").replace("\n", "\n> ") + "\n")

for p in sorted(W.glob("llama_bench_*.md")):
    print(f"\n## {p.stem}\n\n{p.read_text()}")
