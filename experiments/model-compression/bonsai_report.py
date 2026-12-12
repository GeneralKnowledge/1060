#!/usr/bin/env python3
"""Render the Bonsai-9B sensitivity map (bonsai_sens.py output) as markdown.

  python3 bonsai_report.py runs/bonsai9b-sens > results/bonsai-9b/SENSITIVITY.md
"""
import json
import os
import statistics as st
import sys


def load(d, mode):
    p = os.path.join(d, f"sens_{mode}.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def main():
    d = sys.argv[1]
    L = []
    lay, rol, mat, alc = load(d, "layers"), load(d, "roles"), load(d, "matrices"), load(d, "alloc")
    eps = (lay or rol or mat)[0]["eps"]
    L.append("# Bonsai-9B sensitivity map\n")
    L.append(f"Each job adds Gaussian noise with relative Frobenius norm {eps} to the named matrices (Bonsai's stored, "
             "Hadamard-folded ternary weights), reruns the model from that layer, and measures mean KL(reference || "
             "perturbed) and top-1 agreement over 2 x 96 tokens (one English story, one Python file). This is a "
             "ranking tool with a small evaluation set; the noise is format-agnostic and stands in for a "
             "below-ternary representation. It is not a measured format.\n")
    if lay:
        L.append("## Whole layers\n")
        L.append("| layer | kind | depth | KL | top-1 |")
        L.append("|---:|---|---|---:|---:|")
        for r in lay:
            L.append(f"| {r['layer']} | {r['kind']} | {r['depth']} | {r['kl']:.4f} | {r['top1']:.3f} |")
        for k in ("DeltaNet", "attention"):
            v = [r["kl"] for r in lay if r["kind"] == k and r["layer"] > 0]
            if v:
                L.append(f"\n{k} layers (excluding layer 0): median KL {st.median(v):.4f} (n={len(v)})")
        for dd in ("early", "middle", "late"):
            v = [r["kl"] for r in lay if r["depth"] == dd and r["layer"] > 0]
            if v:
                L.append(f"- {dd}: median {st.median(v):.4f}")
        L.append("")
    if rol:
        L.append("## Roles by depth band (all matrices of that role in the band perturbed together)\n")
        L.append("| role | depth | layers | KL | KL per layer | top-1 |")
        L.append("|---|---|---:|---:|---:|---:|")
        for r in rol:
            n = len(r["matrices"])
            L.append(f"| {r['roles'][0]} | {r['depth']} | {n} | {r['kl']:.4f} | {r['kl'] / n:.4f} | {r['top1']:.3f} |")
        L.append("")
    if mat:
        roles = []
        for r in mat:
            if r["roles"][0] not in roles:
                roles.append(r["roles"][0])
        grid = {(r["layer"], r["roles"][0]): r for r in mat}
        layers = sorted({r["layer"] for r in mat})
        L.append("## Every matrix (KL x 1000)\n")
        L.append("| layer | kind | " + " | ".join(roles) + " |")
        L.append("|---:|---|" + "---:|" * len(roles))
        for l in layers:
            kind = next(r["kind"] for r in mat if r["layer"] == l)
            L.append(f"| {l} | {kind} | " + " | ".join(
                f"{1000 * grid[(l, ro)]['kl']:.1f}" if (l, ro) in grid else "" for ro in roles) + " |")
        L.append("")
        tot = sum(r["params"] for r in mat)
        srt = sorted(mat, key=lambda r: r["kl"] / r["params"])
        acc = 0
        L.append("### Cheapest share of the weights to push below ternary (lowest KL per weight first)\n")
        L.append("| share of block weights | summed single-matrix KL | matrices |")
        L.append("|---:|---:|---:|")
        marks = [0.25, 0.5, 0.75, 0.9]
        kl = 0.0
        for i, r in enumerate(srt):
            acc += r["params"]
            kl += r["kl"]
            while marks and acc / tot >= marks[0]:
                L.append(f"| {100 * marks[0]:.0f}% | {kl:.3f} | {i + 1} |")
                marks.pop(0)
        L.append("\nSummed single-matrix KL is only a proxy (TinyStories showed it underestimates the full-model KL "
                 "when errors are large); any allocation must be validated as a complete model.")
    if alc:
        import re
        L.append("\n### Validated: the cheapest share perturbed together as one complete model\n")
        L.append("| share | matrices | weights (B) | summed single KL | measured KL | measured / summed | top-1 |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|")
        for r in alc:
            sh = re.search(r"cheapest (\d+)%", r["job"]).group(1)
            pred = float(re.search(r"single KL ([0-9.]+)", r["job"]).group(1))
            L.append(f"| {sh}% | {len(r['matrices'])} | {r['params'] / 1e9:.2f} | {pred:.3f} | {r['kl']:.3f} | "
                     f"{r['kl'] / pred:.2f} | {r['top1']:.3f} |")
        L.append("")
    print("\n".join(L))


if __name__ == "__main__":
    main()
