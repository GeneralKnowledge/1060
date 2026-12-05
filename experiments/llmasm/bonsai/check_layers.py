#!/usr/bin/env python3
"""Compare the GPU engine's x after the embedding and after every layer (BONSAI_DUMP file) with the
fp32 NumPy reference, for the first token. Usage: check_layers.py MODEL.gguf DUMP TOKEN [GPU_ARGMAX]"""
import sys
import numpy as np
from ref_qwen35 import Qwen35

model_path, dump, tok = sys.argv[1], sys.argv[2], int(sys.argv[3])
raw = np.fromfile(dump, np.uint32)
assert raw[0] == 0x42534e44, "not a bonsai dump"
D, L = int(raw[1]), int(raw[2])
xs = raw[4:].view(np.float32).reshape(-1, D)
m = Qwen35(model_path)
m.trace = []
_, logits = m.step(tok)
top = np.argsort(-logits)[:2]
print(f"reference argmax {top[0]} (gap {logits[top[0]] - logits[top[1]]:.3f})"
      + (f", GPU argmax {sys.argv[4]}" if len(sys.argv) > 4 else ""))
bad = 0
for i, (g, r) in enumerate(zip(xs, m.trace)):
    rel = np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-30)
    cos = float(g @ r / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-30))
    kind = "embedding" if i == 0 else ("attention" if not m.recurrent[i - 1] else "deltanet ") + f" layer {i - 1:2d}"
    flag = "" if rel < 0.05 else "   <-- BAD" if rel > 0.2 else "   <-- drifting"
    if rel > 0.2:
        bad += 1
    print(f"  {kind:22s} rel err {rel:8.4f}  cos {cos:.5f}  |x| gpu {np.linalg.norm(g):9.3f} ref {np.linalg.norm(r):9.3f}{flag}")
    if rel > 0.2 and bad >= 3:
        print("  (stopping after 3 bad layers)")
        break
print("LAYERS OK" if bad == 0 and len(xs) == len(m.trace) else f"LAYER CHECK FAILED ({bad} bad, {len(xs)} dumped vs {len(m.trace)} ref)")
