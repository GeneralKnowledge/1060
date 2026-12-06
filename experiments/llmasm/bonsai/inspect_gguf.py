#!/usr/bin/env python3
"""Print a GGUF's metadata (scalars, short arrays) and tensor layout, grouped so one layer of
each kind is shown in full. Seconds, numpy only.

    python3 inspect_gguf.py MODEL.gguf
"""
import collections
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pascal"))
from check_ref import read_gguf  # noqa: E402

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
         13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 24: "I8", 26: "I32",
         28: "F64", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0"}


def main():
    path = sys.argv[1]
    buf, meta, tensors = read_gguf(path)
    print(f"== {path} ({os.path.getsize(path) / 2**30:.2f} GiB)")
    for k, v in sorted(meta.items()):
        if isinstance(v, list):
            v = v if len(v) <= 16 else f"[{len(v)} items] {v[:8]}..."
        elif isinstance(v, str) and len(v) > 200:
            v = v[:200] + "..."
        print(f"  {k} = {v}")
    by_layer = collections.defaultdict(list)
    other = []
    types = collections.Counter()
    for name, (ne, typ, off) in tensors.items():
        types[TYPES.get(typ, f"type{typ}")] += 1
        m = re.match(r"blk\.(\d+)\.(.*)", name)
        if m:
            by_layer[int(m.group(1))].append((m.group(2), ne, typ))
        else:
            other.append((name, ne, typ))
    print("== tensor types:", dict(types))
    print("== non-layer tensors")
    for n, ne, t in sorted(other):
        print(f"  {n:40s} {TYPES.get(t, t)!s:8s} {ne}")
    seen = {}
    for l in sorted(by_layer):
        sig = tuple(sorted(n for n, _, _ in by_layer[l]))
        if sig in seen:
            seen[sig].append(l)
            continue
        seen[sig] = [l]
        print(f"== layer {l} (layout kind {len(seen)})")
        for n, ne, t in sorted(by_layer[l]):
            print(f"  {n:40s} {TYPES.get(t, t)!s:8s} {ne}")
    for i, (sig, ls) in enumerate(seen.items(), 1):
        print(f"== layout kind {i}: layers {ls}")


if __name__ == "__main__":
    main()
