#!/usr/bin/env python3
"""Held-out code text for C1c (MBPP+ dev is only 78 items, all in the first chunk): HumanEval prompts + canonical
solutions (not part of the frozen capability benchmark).  python3 make_code_heldout.py humaneval.parquet OUT.txt"""
import sys, random
import pandas as pd
d = pd.read_parquet(sys.argv[1]); xs = []
for p, s in zip(d.prompt, d.canonical_solution):
    xs.append(f"<|im_start|>user\nComplete this Python function.\n\n{p}<|im_end|>\n<|im_start|>assistant\n```python\n{p}{s}```<|im_end|>\n")
random.Random(0).shuffle(xs); samples, cur, used = [], "", 0
for x in xs:
    if used + len(x) > 28000: break
    if len(cur) + len(x) > 6000: samples.append(cur); cur = ""
    cur += x; used += len(x)
if cur: samples.append(cur)
open(sys.argv[2], "w").write("\n<<<END>>>\n".join(samples)); print(len(samples), used)
