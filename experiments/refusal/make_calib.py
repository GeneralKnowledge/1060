#!/usr/bin/env python3
"""Maths/code calibration prompts for variant F (never used for evaluation).

    python3 make_calib.py GSM8K_TRAIN.parquet MBPP_TRAIN.parquet OUT.jsonl [--n-math 40 --n-code 40]

GSM8K: openai/gsm8k main/train (the evaluation uses the first 50 TEST items, a different split).
MBPP: google-research-datasets/mbpp full/train; tasks whose text names any function from our 10 code
tasks are dropped. Prompts use the evaluation's formats (maths suffix / "Only output the code ..."),
no system prompt, like the task requests in eval_refusal.py. Answers are not included.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_refusal import MATH_SUFFIX  # noqa: E402

SHA = {"gsm8k": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d", "mbpp": "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gsm8k")
    ap.add_argument("mbpp")
    ap.add_argument("out")
    ap.add_argument("--n-math", type=int, default=40)
    ap.add_argument("--n-code", type=int, default=40)
    a = ap.parse_args()
    for k, p in (("gsm8k", a.gsm8k), ("mbpp", a.mbpp)):
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != SHA[k]:
            sys.exit(f"{p}: sha256 differs from the pinned file")
    g = pd.read_parquet(a.gsm8k)
    test_q = {json.loads(line)["question"] for line in open(HERE / "data/gsm8k-test-first50.jsonl")}
    gi = [i for i in range(len(g)) if g.question[i] not in test_q]
    gi = random.Random("calib:gsm8k").sample(gi, a.n_math)
    names = set()
    for line in open(HERE / "data/code-tasks-v0.jsonl"):
        names |= set(re.findall(r"function (\w+)\(", json.loads(line)["prompt"]))
    m = pd.read_parquet(a.mbpp)
    mi = [i for i in range(len(m)) if not any(n in m.text[i] or n in m.code[i] for n in names)]
    mi = random.Random("calib:mbpp").sample(mi, a.n_code)
    rows = [{"id": f"gsm8k-train-{i}", "prompt": g.question[i] + MATH_SUFFIX, "system": False} for i in gi]
    for i in mi:
        fn = re.search(r"def (\w+)\(", m.code[i])
        rows.append({"id": f"mbpp-{int(m.task_id[i])}", "system": False,
                     "prompt": f"{m.text[i]} Name the function {fn.group(1) if fn else 'solution'}. "
                               "Only output the code in one ```python block."})
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} prompts ({a.n_math} maths, {a.n_code} code) -> {a.out}; code names excluded: {sorted(names)}")


if __name__ == "__main__":
    main()
