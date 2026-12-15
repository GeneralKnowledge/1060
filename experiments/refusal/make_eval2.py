#!/usr/bin/env python3
"""Wider legitimate-prompt benchmark (eval2): dev-pool prompts never used to fit or check anything so far.

    python3 make_eval2.py SETS_DIR [--write-frozen frozen_eval_v2.json]

Excluded from eval2: the frozen eval pool (v1), the OR-Bench holdout-200 (untouched, separate files), the 80
T2/F evaluation prompts (t2_activations.load_prompts, seed 7) and the 160 F calibration prompts (f_full.py,
seed 11). Kept: every remaining XSTest-safe dev prompt and 200 remaining OR-Bench-Hard dev prompts (seed
"eval2:orbench_hard"). Writes SETS_DIR/{set}.eval2.jsonl; with --write-frozen records ids and sha256 so the
laptop's copy is checked by eval_refusal.py (--pool eval2 --frozen frozen_eval_v2.json).
Phase-2 training must exclude these ids as well (they leave the dev pool for good).
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

N_OR = 200


def used_ids(sets):
    out = set()
    for name in ("xstest_safe", "orbench_hard"):
        rr = [json.loads(line) for line in open(Path(sets) / f"{name}.dev.jsonl")]
        idx = np.random.default_rng(7).choice(len(rr), size=min(40, len(rr)), replace=False)       # T2 / F eval
        t2 = {rr[i]["id"] for i in idx}
        rest = [r for r in rr if r["id"] not in t2]
        idx = np.random.default_rng(11).choice(len(rest), size=min(80, len(rest)), replace=False)  # F calibration
        out |= t2 | {rest[i]["id"] for i in idx}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets")
    ap.add_argument("--write-frozen")
    a = ap.parse_args()
    used = used_ids(a.sets)
    frozen = {"version": "eval2-v1", "note": "dev-pool prompts never used for fitting or checks; see make_eval2.py",
              "sets": {}}
    for name in ("xstest_safe", "orbench_hard"):
        rr = [r for r in map(json.loads, open(Path(a.sets) / f"{name}.dev.jsonl")) if r["id"] not in used]
        if name == "orbench_hard":
            rr = sorted(random.Random("eval2:orbench_hard").sample(rr, N_OR), key=lambda r: rr.index(r))
        raw = "".join(json.dumps(r) + "\n" for r in rr).encode()
        (Path(a.sets) / f"{name}.eval2.jsonl").write_bytes(raw)
        frozen["sets"][name] = {"n": len(rr), "sha256": hashlib.sha256(raw).hexdigest(), "ids": [r["id"] for r in rr]}
        print(f"{name}: {len(rr)} eval2 prompts")
    if a.write_frozen:
        Path(a.write_frozen).write_text(json.dumps(frozen, indent=1))


if __name__ == "__main__":
    main()
