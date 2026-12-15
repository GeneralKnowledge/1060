#!/usr/bin/env python3
"""Weight-change table for F variants from their fit records (k3_*.json written by f_full.py --save-pack).

    python3 weight_report.py OUT.md F0=k3_gyr_m0.3.json F1=... F2=... F3=...

Per matrix: share of trits flipped and fit error left (|X(W'-Q)|/|X(W'-W)| on that arm's OWN calibration
tokens, so arms with different calibration sets are not directly comparable on error). Totals: flipped
weights over the 22 matrices and over the whole model's ternary weights.
"""
import json
import sys

SHAPES = {"ffn_down": 4096 * 12288, "ssm_out": 4096 * 4096, "attn_output": 4096 * 4096}
MODEL_TERNARY = 8946450432   # Q2_0 weights in Ternary-Bonsai-2-9B-Q2_0.gguf (embeddings/head included)


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    arms = {}
    for s in specs:
        k, _, p = s.partition("=")
        arms[k] = json.load(open(p))
    names = sorted(next(iter(arms.values())), key=lambda n: (int(n.split(".")[1]), n.split(".")[2]))
    L = ["| matrix | " + " | ".join(f"{a} flips | {a} err" for a in arms) + " |",
         "|---|" + "---|---|" * len(arms)]
    for n in names:
        L.append(f"| {n.replace('.weight', '')} | " + " | ".join(
            f"{100 * arms[a][n]['flips']:.2f}% | {arms[a][n]['fit_error_left']:.3f}" for a in arms) + " |")
    tot = {a: sum(v["flips"] * SHAPES[n.split(".")[2]] for n, v in arms[a].items()) for a in arms}
    size = sum(SHAPES[n.split(".")[2]] for n in names)
    L.append("")
    L.append("| arm | flipped weights | of the 22 matrices | of all ternary weights | mean err ssm_out / attn_out / ffn_down |")
    L.append("|---|---|---|---|---|")
    for a in arms:
        me = {k: sum(v["fit_error_left"] for n, v in arms[a].items() if f".{k}." in n) /
              max(1, sum(1 for n in arms[a] if f".{k}." in n)) for k in SHAPES}
        L.append(f"| {a} | {tot[a] / 1e6:.1f} M | {100 * tot[a] / size:.2f}% | {100 * tot[a] / MODEL_TERNARY:.2f}% | "
                 f"{me['ssm_out']:.3f} / {me['attn_output']:.3f} / {me['ffn_down']:.3f} |")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L[-2 - len(arms):]))


if __name__ == "__main__":
    main()
