#!/usr/bin/env python3
"""Compare an engine's greedy ids with the fp32 reference (ref_fp32.json, made by ref_qwen3.py in the cloud).

    python3 compare_ref.py ref_fp32.json PROMPT_INDEX id,id,...
Prints exact / near-tie (reference top-2 gap < 0.1 at the first split) / genuine. Stdlib only.
"""
import json
import sys

RUNS = json.load(open(sys.argv[1]))["runs"]
R = RUNS[sys.argv[2]] if isinstance(RUNS, dict) else RUNS[int(sys.argv[2])]   # ref_long_fp32.json: keyed "512" / "2000"
ours = [int(x) for x in sys.argv[3].split(",") if x]
ref = R["ids"]
n = min(len(ours), len(ref))
k = next((i for i in range(n) if ours[i] != ref[i]), None)
if k is None:
    print(f"exact ({n} tokens, reference min gap {min(R['gaps'][:n]):.3f})")
else:
    g = R["gaps"][k]
    print(f"{'near-tie' if g < 0.1 else 'genuine'}: split at token {k} of {n} (reference gap {g:.4f}; ours {ours[k]} vs ref {ref[k]})")
