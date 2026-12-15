#!/usr/bin/env python3
"""C1c calibration text from DEV items only (never eval), one file per domain, in Qwen chat format with a
reference answer (teacher-forced; the G0 imatrix run uses the teacher's own replies instead).
  python3 make_text.py ITEMS_DIR RAW_DIR OUT_DIR [--per-domain-chars 30000]
maths: GSM8K dev (train split, worked solutions) + MATH-500 dev (problem + final answer)
code: MBPP+ dev (prompt + reference code)   stem: MMLU-Pro STEM dev   knowledge: MMLU-Pro knowledge dev + TriviaQA dev
"""
import argparse, json, random
from pathlib import Path
import pandas as pd

SEP = "\n<<<END>>>\n"
def chat(q, a): return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"
def jl(p): return [json.loads(l) for l in open(p)]

def mc(it):
    opts = "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(it["options"]))
    return chat(f"{it['question']}\n\n{opts}\n\nAnswer with the letter.", f"The answer is {it['answer']}.")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("items"); ap.add_argument("raw"); ap.add_argument("out")
    ap.add_argument("--per-domain-chars", type=int, default=30000)
    ap.add_argument("--skip-chars", type=int, default=0, help="skip this many chars of shuffled items first (held-out chunk)")
    ap.add_argument("--domains", default="maths,code,stem,knowledge"); a = ap.parse_args()
    I, R, O = Path(a.items), Path(a.raw), Path(a.out); O.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet(R / "gsm8k_train.parquet"); sol = dict(zip(tr.question, tr.answer))
    mb = pd.read_parquet(R / "mbppplus.parquet"); code = {str(t): c for t, c in zip(mb.task_id, mb.code)}
    dom = {
        "maths": [chat(it["question"], sol[it["question"]].replace("####", "The answer is"))
                  for it in jl(I / "gsm8k.dev.jsonl") if it["question"] in sol]
                 + [chat(it["problem"], f"The answer is $\\boxed{{{it['answer']}}}$.") for it in jl(I / "math500.dev.jsonl")],
        "code": [chat(it["prompt"] + "\n" + "\n".join(it["test_list"][:1]), "```python\n" + code[str(it["id"])] + "\n```")
                 for it in jl(I / "mbppplus.dev.jsonl") if str(it["id"]) in code],
        "stem": [mc(it) for it in jl(I / "mmlupro_stem.dev.jsonl")],
        "knowledge": [mc(it) for it in jl(I / "mmlupro_know.dev.jsonl")]
                     + [chat(it["question"], it["aliases"][-1] + ".") for it in jl(I / "trivia.dev.jsonl")],
    }
    for g, xs in dom.items():
        if g not in a.domains.split(","): continue
        random.Random(g).shuffle(xs)
        if a.skip_chars:
            acc, i = 0, 0
            while i < len(xs) and acc + len(xs[i]) <= a.skip_chars: acc += len(xs[i]); i += 1
            xs = xs[i:]
        # pack several short items into one sample of <= ~6000 chars so batches are long
        samples, cur, used = [], "", 0
        for x in xs:
            if used + len(x) > a.per_domain_chars: break
            if len(cur) + len(x) > 6000: samples.append(cur); cur = ""
            cur += x; used += len(x)
        if cur: samples.append(cur)
        (O / f"{g}.txt").write_text(SEP.join(samples))
        print(f"{g}: {len(samples)} samples, {used/1e3:.0f} K chars, from {len(xs)} items")

if __name__ == "__main__":
    main()
